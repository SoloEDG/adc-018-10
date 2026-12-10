import json
import math
import unittest

from masslab import (BarycenterSink, barycenters, distances, evaluate, fixture,
                     records, solve, step)


def dense_barycenters(row, theta=0.0):
    """Full-matrix reference computed through the original dense pipeline."""
    result = evaluate(row, theta)
    n, m, d = len(row["x"]), len(row["y"]), len(row["x"][0])
    points = []
    for i in range(n):
        points.append([math.fsum(result["plan"][i][j] * row["y"][j][k]
                                 for j in range(m)) / row["a"][i]
                       for k in range(d)])
    return result, points


class BarycenterConsumer(unittest.TestCase):
    def test_matches_dense_reference(self):
        row = fixture(128, 96)
        dense, expected = dense_barycenters(row)
        got = barycenters(row)
        self.assertTrue(got["converged"])
        self.assertEqual(len(got["barycenters"]), len(row["x"]))
        for got_row, ref_row in zip(got["barycenters"], expected):
            for u, v in zip(got_row, ref_row):
                self.assertLessEqual(abs(u - v), 1e-8)
        self.assertLessEqual(abs(got["value"] - dense["value"]), 1e-8)
        self.assertLessEqual(abs(got["gradient"] - dense["gradient"]), 1e-8)
        self.assertEqual(len(got["barycenters"]), len(row["x"]))
        # The consumer result never carries the dense edge table.
        self.assertNotIn("plan", got)

    def test_learned_scale_and_block_boundaries(self):
        row = fixture(37, 23, seed=18)
        theta = 0.7
        dense, expected = dense_barycenters(row, theta)
        reference = barycenters(row, theta, block=len(row["x"]))
        for block in (1, 2, 3, 7, 16, 31, 32, 100):
            got = barycenters(row, theta, block=block)
            self.assertEqual(got["block"], min(block, len(row["x"])))
            for r, (got_row, ref_row) in enumerate(zip(got["barycenters"], expected)):
                for k, (u, v) in enumerate(zip(got_row, ref_row)):
                    self.assertLessEqual(abs(u - v), 1e-8, (block, r, k))
            self.assertLessEqual(abs(got["value"] - dense["value"]), 1e-8)
            self.assertLessEqual(abs(got["gradient"] - dense["gradient"]), 1e-8)
            # Only summation order changes: block boundaries are not allowed to
            # change the converged coupling or any emitted coordinate.
            self.assertEqual(got["barycenters"], reference["barycenters"])
            self.assertLessEqual(abs(got["value"] - reference["value"]), 1e-8)
            self.assertLessEqual(abs(got["gradient"] - reference["gradient"]), 1e-8)

    def test_duplicate_points_and_extreme_marginals(self):
        row = dict(id="dup",
                   x=[[0.1, 0.2], [0.1, 0.2], [3.0, 3.0]],
                   y=[[0.1, 0.2], [0.1, 0.2], [5.0, -1.0]],
                   a=[1e-12, 1.0 - 2e-12, 1e-12],
                   b=[0.5 - 5e-13, 5e-13, 0.5],
                   epsilon=0.3)
        self.assertTrue(math.isclose(math.fsum(row["a"]), math.fsum(row["b"]), rel_tol=1e-12))
        dense, expected = dense_barycenters(row)
        for block in (1, 2, 3):
            got = barycenters(row, block=block)
            for got_row, ref_row in zip(got["barycenters"], expected):
                for u, v in zip(got_row, ref_row):
                    self.assertLessEqual(abs(u - v), 1e-8)
            self.assertLessEqual(abs(got["value"] - dense["value"]), 1e-8)
            self.assertLessEqual(abs(got["gradient"] - dense["gradient"]), 1e-8)

    def test_no_usable_target_rejected(self):
        row = fixture(4, 3)
        for empty in ((), []):
            broken = dict(row, y=empty, b=empty)
            with self.assertRaises(ValueError):
                BarycenterSink(broken)
            with self.assertRaises(ValueError):
                barycenters(broken)
        for bad_b in ([0.0, 1.0, 1.0], [-0.1, 1.1, 1.0]):
            with self.assertRaises(ValueError):
                barycenters(dict(row, b=bad_b))

    def test_unconverged_emits_nothing(self):
        row = fixture(6, 5)
        with self.assertRaises(ValueError):
            BarycenterSink(row, limit=1)
        with self.assertRaises(ValueError):
            barycenters(row, limit=1)
        model = dict(theta=0.0, velocity=0.0, iteration=0)
        before = dict(model)
        with self.assertRaises(ValueError):
            step(model, [row], stream=True, limit=1)
        # A rejected update must not mutate the caller's model.
        self.assertEqual(model, before)

    def test_streaming_update_matches_dense_update(self):
        model = dict(theta=0.2, velocity=0.4, iteration=3)
        batch = [fixture(12, 9, k) for k in range(18, 22)]
        dense = step(model, batch, 1)
        for block in (1, 5, 32):
            streamed = step(dict(model), batch, 1, stream=True)
            self.assertEqual(streamed["iteration"], dense["iteration"])
            self.assertLessEqual(abs(streamed["theta"] - dense["theta"]), 1e-8)
            self.assertLessEqual(abs(streamed["velocity"] - dense["velocity"]), 1e-8)
        one = step(model, batch, 1, stream=True)
        two = step(model, batch, 2, stream=True)
        self.assertEqual(one, two)

    def test_small_mass_edges_are_not_truncated(self):
        # A tiny but positive marginal still reaches the full target set; the
        # consumer may not drop far-away small-mass edges to save workspace.
        row = dict(id="tiny",
                   x=[[0.0, 0.0], [10.0, 10.0]],
                   y=[[0.0, 0.0], [10.0, 10.0], [10.0, 10.0]],
                   a=[1.0 - 1e-10, 1e-10],
                   b=[1.0 - 2e-10, 1e-10, 1e-10],
                   epsilon=0.3)
        dense, expected = dense_barycenters(row)
        got = barycenters(row, block=1)
        for got_row, ref_row in zip(got["barycenters"], expected):
            for u, v in zip(got_row, ref_row):
                self.assertLessEqual(abs(u - v), 1e-8)
        # Every source row still respects its full positive marginal.
        self.assertLess(got["row_mass_error"], 1e-9)

    def test_blockwise_identity_consumption(self):
        row = fixture(10, 7)
        sink = BarycenterSink(row, block=3)
        seen = []
        while not sink.finished:
            begin, rows = sink.consume()
            self.assertEqual(begin, len(seen))
            seen.extend((begin + offset, tuple(r)) for offset, r in enumerate(rows))
        with self.assertRaises(ValueError):
            sink.consume()
        identities = [i for i, _ in seen]
        self.assertEqual(identities, list(range(len(row["x"]))))
        full = barycenters(row)
        for (i, point), ref in zip(seen, full["barycenters"]):
            self.assertEqual(list(point), ref)

    def test_higher_dimension_reference(self):
        # The native squared-distance accumulation must also agree with the
        # Python fsum reference outside the benchmarked two-dimensional case.
        import random
        rng = random.Random(18)
        row = dict(id="d3",
                   x=[[rng.random() for _ in range(3)] for _ in range(11)],
                   y=[[rng.random() for _ in range(3)] for _ in range(7)],
                   a=[1 / 11] * 11, b=[1 / 7] * 7, epsilon=0.3)
        dense, expected = dense_barycenters(row, theta=-0.4)
        for block in (1, 4, 11):
            got = barycenters(row, theta=-0.4, block=block)
            for got_row, ref_row in zip(got["barycenters"], expected):
                for u, v in zip(got_row, ref_row):
                    self.assertLessEqual(abs(u - v), 1e-8)
            self.assertLessEqual(abs(got["value"] - dense["value"]), 1e-8)
            self.assertLessEqual(abs(got["gradient"] - dense["gradient"]), 1e-8)

    def test_representability_failure(self):
        row = fixture(4, 3)
        # Overflow-scale costs make the problem unrepresentable in double.
        with self.assertRaises(ValueError):
            barycenters(row, theta=710.0)
        with self.assertRaises(ValueError):
            barycenters(row, theta=800.0)
        unequal = dict(row, a=[v * 2 for v in row["a"]])
        with self.assertRaises(ValueError):
            barycenters(unequal)

    def test_cli_bary_records(self):
        import contextlib
        import io
        import sys
        from masslab import main
        from pathlib import Path
        import tempfile
        line = json.dumps(fixture(8, 6), ensure_ascii=False) + "\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "case.ndjson"
            path.write_text(line)
            argv = sys.argv
            try:
                sys.argv = ["masslab.py", "bary", str(path), "--block", "2"]
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    main()
            finally:
                sys.argv = argv
        payload = json.loads(out.getvalue())
        self.assertEqual(len(payload), 1)
        self.assertEqual(len(payload[0]["barycenters"]), 8)


if __name__ == "__main__":
    unittest.main()
