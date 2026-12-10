"""CPU mass-coupling solver, strict byte records, and a scalar metric learner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import tempfile

ROOT = Path(__file__).resolve().parent


def _lib():
    return ct.CDLL(os.environ.get("MASSLAB_LIB", str(ROOT / "build/libmass.dylib")))


_double_array = lambda items: (ct.c_double * len(items))(*items)
_PTR = ct.POINTER(ct.c_double)


def solve(cost, a, b, epsilon=0.5, limit=2000, tolerance=1e-10):
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    values = [float(v) for row in cost for v in row]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite cost")
    native = _lib().balance
    native.argtypes = [ct.c_int, ct.c_int, _PTR, _PTR, _PTR, ct.c_double, ct.c_int,
                       ct.c_double, _PTR, _PTR, _PTR, _PTR]
    native.restype = ct.c_int
    p, f, g, residual = _double_array([0.] * (n*m)), _double_array([0.]*n), _double_array([0.]*m), ct.c_double()
    count = native(n, m, _double_array(values), _double_array(a), _double_array(b), epsilon, limit, tolerance,
                   p, f, g, ct.byref(residual))
    if count < 0:
        raise ValueError("invalid or unrepresentable transport problem")
    plan = [list(p[i*m:(i+1)*m]) for i in range(n)]
    value = math.fsum(p[k]*values[k] + epsilon*p[k]*(math.log(p[k])-1)
                      for k in range(n*m) if p[k] > 0)
    return dict(plan=plan, value=value, source_potential=list(f), target_potential=list(g),
                converged=count > 0, iterations=count or limit, residual=residual.value)


def _flatten(points):
    width = len(points[0])
    flat = [float(v) for row in points for v in row]
    if not all(math.isfinite(v) for v in flat):
        raise ValueError("nonfinite embedding")
    return flat, width


class BarycenterSink:
    """Streaming coupling consumer.

    Solves the same entropic coupling as ``solve`` from squared distances and a
    learned scale, but the full edge table stays inside the native workspace.
    Row blocks are consumed one at a time and each source identity only yields
    its target barycenter; the caller never holds ``n*m`` coupling entries.
    Block boundaries only change summation order, never the coupling itself.
    """

    def __init__(self, obj, theta=0.0, block=32, limit=2000, tolerance=1e-10):
        obj = validate(obj)
        if type(block) is not int or block < 1:
            raise ValueError("block must be a positive integer")
        if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid iteration settings")
        self.id = obj["id"]
        self.n, self.m = len(obj["x"]), len(obj["y"])
        self.x, self.d = _flatten(obj["x"])
        y, width = _flatten(obj["y"])
        if width != self.d:
            raise ValueError("embedding shape")
        self.y = y
        self.a = [float(v) for v in obj["a"]]
        self.b = [float(v) for v in obj["b"]]
        self.epsilon = float(obj["epsilon"])
        try:
            self.scale = math.exp(theta)
        except OverflowError as error:
            raise ValueError("nonfinite learned scale") from error
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("nonfinite learned scale")
        self.block = min(block, self.n)
        self.limit, self.tolerance = limit, tolerance
        size = self.n * self.m
        self._cost = _double_array([0.] * size)
        self._f = _double_array([0.] * self.n)
        self._g = _double_array([0.] * self.m)
        self._residual = ct.c_double()
        native = _lib().sinkhorn_points
        native.argtypes = [ct.c_int, ct.c_int, ct.c_int, _PTR, _PTR, _PTR, _PTR,
                           ct.c_double, ct.c_double, ct.c_int, ct.c_double,
                           _PTR, _PTR, _PTR, _PTR]
        native.restype = ct.c_int
        count = native(self.n, self.m, self.d, _double_array(self.x), _double_array(self.y),
                       _double_array(self.a), _double_array(self.b), self.scale, self.epsilon,
                       limit, tolerance, self._cost, self._f, self._g, ct.byref(self._residual))
        if count < 0:
            raise ValueError("invalid or unrepresentable transport problem")
        # Unconverged runs are diagnostic only: no barycenters and no update.
        self.converged = count > 0
        self.iterations = count or limit
        self.residual = self._residual.value
        if not self.converged:
            raise ValueError("solver did not converge for id %r (residual=%g)"
                             % (self.id, self.residual))
        self._cursor = 0
        self._value_parts = []
        self._gradient_parts = []
        self._row_mass_error = 0.

    @property
    def finished(self):
        return self._cursor == self.n

    def consume(self):
        """Return the next row block as (source index, barycenter rows)."""
        if self.finished:
            raise ValueError("all source identities already consumed")
        begin, end = self._cursor, min(self._cursor + self.block, self.n)
        bary = _double_array([0.] * ((end - begin) * self.d))
        value_part, gradient_part, row_error = ct.c_double(), ct.c_double(), ct.c_double()
        native = _lib().consume_block
        native.argtypes = [ct.c_int, ct.c_int, ct.c_int, _PTR, _PTR, _PTR, _PTR, _PTR,
                           _PTR, _PTR, ct.c_double, ct.c_double, ct.c_int, ct.c_int,
                           _PTR, _PTR, _PTR, _PTR]
        native.restype = ct.c_int
        status = native(self.n, self.m, self.d, _double_array(self.x), _double_array(self.y),
                        _double_array(self.a), _double_array(self.b), self._cost,
                        self._f, self._g, self.scale, self.epsilon, begin, end, bary,
                        ct.byref(value_part), ct.byref(gradient_part), ct.byref(row_error))
        if status < 0:
            raise ValueError("invalid or unrepresentable transport problem")
        rows = [[bary[r*self.d + k] for k in range(self.d)] for r in range(end - begin)]
        if any(not math.isfinite(v) for row in rows for v in row):
            raise ValueError("nonfinite barycenter")
        self._value_parts.append(value_part.value)
        self._gradient_parts.append(gradient_part.value)
        self._row_mass_error = max(self._row_mass_error, row_error.value)
        self._cursor = end
        if self.finished:
            self.value = math.fsum(self._value_parts)
            self.gradient = math.fsum(self._gradient_parts)
            if not (math.isfinite(self.value) and math.isfinite(self.gradient)):
                raise ValueError("nonfinite objective or update")
        return begin, rows

    def drain(self):
        """Consume every remaining block and return barycenters keyed by source."""
        output = [None] * self.n
        while not self.finished:
            begin, rows = self.consume()
            for offset, row in enumerate(rows):
                output[begin + offset] = row
        return output


def barycenters(obj, theta=0.0, block=32, limit=2000, tolerance=1e-10):
    """Per-source target barycenters without exposing the full edge table.

    Raises when no usable target exists, the problem is unrepresentable, or the
    solver has not converged: a pseudo-barycenter or scale update is never
    returned. Uses the same squared-distance cost, positive learned scale and
    entropy objective as ``evaluate`` so block and dense paths agree.
    """
    sink = BarycenterSink(obj, theta, block, limit, tolerance)
    points = sink.drain()
    return dict(id=sink.id, barycenters=points, value=sink.value, gradient=sink.gradient,
                converged=True, iterations=sink.iterations, residual=sink.residual,
                row_mass_error=sink._row_mass_error, block=sink.block)


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key " + key)
        obj[key] = value
    return obj


def validate(obj):
    if not isinstance(obj, dict) or set(obj) != {"id", "x", "y", "a", "b", "epsilon"}:
        raise ValueError("record fields must be id,x,y,a,b,epsilon")
    if not isinstance(obj["id"], str) or not obj["id"]:
        raise ValueError("id must be a nonempty string")
    x, y = obj["x"], obj["y"]
    if not isinstance(x, list) or not isinstance(y, list) or not x or not y:
        raise ValueError("empty embedding set")
    width = len(x[0]) if isinstance(x[0], list) else 0
    if width < 1 or any(not isinstance(row,list) or len(row)!=width for row in x+y):
        raise ValueError("embedding shape")
    numbers = [v for row in x+y for v in row]
    for key, count in (("a",len(x)), ("b",len(y))):
        if not isinstance(obj[key], list) or len(obj[key]) != count:
            raise ValueError("mass shape")
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in obj[key]):
            raise ValueError("mass must be positive finite")
    numbers += obj["a"] + obj["b"] + [obj["epsilon"]]
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in numbers):
        raise ValueError("values must be finite numbers")
    if obj["epsilon"]<=0 or not math.isclose(math.fsum(obj["a"]),math.fsum(obj["b"]),rel_tol=1e-12,abs_tol=0):
        raise ValueError("unequal total mass or epsilon")
    return obj


class Reader:
    def __init__(self, limit=4*1024*1024):
        self.buffer=bytearray()
        self.offset=0
        self.limit=limit
        self.failed=False

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("reader already failed")
        self.buffer.extend(data)
        result=[]
        try:
            while b"\n" in self.buffer:
                end=self.buffer.index(10)
                if end>self.limit:
                    raise ValueError("record too large")
                raw=bytes(self.buffer[:end])
                del self.buffer[:end+1]
                here=self.offset
                self.offset+=end+1
                if raw.strip():
                    try:
                        result.append(validate(json.loads(raw.decode("utf-8"),object_pairs_hook=_object)))
                    except (ValueError,UnicodeError) as error:
                        raise ValueError("byte %d: %s"%(here,error)) from error
            if len(self.buffer)>self.limit:
                raise ValueError("record too large")
            if final and self.buffer:
                raise ValueError("truncated record at byte %d"%self.offset)
        except Exception:
            self.failed=True
            raise
        return result


def records(path, chunk=4096):
    parser=Reader()
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                yield from parser.feed(b"",final=True)
                return
            yield from parser.feed(data)


def distances(obj):
    return [[math.fsum((v-w)**2 for v,w in zip(x,y)) for y in obj["y"]] for x in obj["x"]]


def evaluate(obj, theta=0.0, limit=2000, tolerance=1e-10):
    distance=distances(obj)
    scale=math.exp(theta)
    result=solve([[scale*v for v in row] for row in distance],obj["a"],obj["b"],
                 obj["epsilon"],limit,tolerance)
    result["gradient"]=math.fsum(scale*d*p for dr,pr in zip(distance,result["plan"]) for d,p in zip(dr,pr))
    result["id"]=obj["id"]
    return result


def contribution(args):
    row, theta, limit, tolerance = args
    return evaluate(row, theta, limit, tolerance)


def bary_contribution(args):
    row, theta, limit, tolerance = args
    return barycenters(row, theta, limit=limit, tolerance=tolerance)


def step(model, batch, workers=1, rate=0.01, stream=False, limit=2000, tolerance=1e-10):
    if not batch or len({r["id"] for r in batch})!=len(batch):
        raise ValueError("empty batch or duplicate identity")
    args=[(validate(row),model["theta"],limit,tolerance) for row in batch]
    if workers==1:
        outcomes=list(map(bary_contribution if stream else contribution,args))
    else:
        worker=bary_contribution if stream else contribution
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes=list(pool.map(worker,args))
    # Both paths fail on an unconverged record; no scale update is produced.
    if not all(row["converged"] for row in outcomes):
        raise ValueError("unconverged batch")
    mass=math.fsum(math.fsum(row["a"]) for row in batch)
    gradient=math.fsum(row["gradient"] for row in outcomes)/mass
    velocity=0.8*model["velocity"]+gradient
    theta=model["theta"]-rate*velocity
    if not all(math.isfinite(v) for v in (velocity,theta)):
        raise ValueError("nonfinite update")
    return dict(theta=theta,velocity=velocity,iteration=model["iteration"]+1)


def save(model,path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp=Path(handle.name)
        try:
            json.dump(model,handle,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def fixture(n=16,m=12,seed=18):
    rng=random.Random(seed)
    return dict(id="case-"+str(seed),x=[[rng.random(),rng.random()] for _ in range(n)],
                y=[[rng.random(),rng.random()] for _ in range(m)],
                a=[1/n]*n,b=[1/m]*m,epsilon=0.3)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fixture","solve","bary","train","report"])
    parser.add_argument("path",nargs="?")
    parser.add_argument("--chunk",type=int,default=4096)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--block",type=int,default=32)
    parser.add_argument("--stream",action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--save")
    args=parser.parse_args()
    if args.chunk<1 or args.workers<1 or args.block<1:
        parser.error("chunk, block and workers must be positive")
    if args.command=="fixture":
        print(json.dumps(fixture(),ensure_ascii=False))
        return
    model=json.loads(Path(args.model).read_text()) if args.model else dict(theta=0.,velocity=0.,iteration=0)
    batch=list(records(args.path,args.chunk))
    if args.command=="train":
        result=step(model,batch,args.workers,stream=args.stream)
        if args.save: save(result,args.save)
    elif args.command=="bary":
        result=[barycenters(row,model["theta"],args.block) for row in batch]
    else:
        outcomes=[evaluate(row,model["theta"]) for row in batch]
        result=outcomes if args.command=="solve" else dict(records=len(outcomes),
              unconverged=sum(not row["converged"] for row in outcomes),
              mean_cost=math.fsum(row["value"] for row in outcomes)/len(outcomes) if outcomes else None,
              maximum_residual=max((row["residual"] for row in outcomes),default=0.))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
