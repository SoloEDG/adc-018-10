import json
import resource
import statistics
import sys
import time

from masslab import barycenters, evaluate, fixture, step

TIME_BUDGET_MS = 19.73
ERROR_LIMIT = 1e-8
ROUNDS = 3


def dense_reference(row):
    """Full squared-distance/matrix reference for the same learned scale."""
    result = evaluate(row)
    n, m, d = len(row["x"]), len(row["y"]), len(row["x"][0])
    bary = [[sum(result["plan"][i][j] * row["y"][j][k] for j in range(m)) / row["a"][i]
             for k in range(d)] for i in range(n)]
    return result, bary


def main():
    # Fixed seed, fixed shape, two dimensions, regularization 0.3 (see fixture).
    row = fixture(128, 96, seed=18)
    assert len(row["x"][0]) == 2 and row["epsilon"] == 0.3

    # Inputs are preloaded; timed work starts after all conversion/workspace prep
    # of the record itself, but the timed solve still includes native workspace
    # allocation and every in-flight consumed barycenter block.
    reference, reference_bary = dense_reference(row)

    timed = []
    last = None
    for _ in range(ROUNDS):
        start = time.perf_counter_ns()
        last = barycenters(row, block=32)
        timed.append(time.perf_counter_ns() - start)
    median_ns = statistics.median(timed)

    coordinate_error = max(abs(u - v)
                           for got_row, ref_row in zip(last["barycenters"], reference_bary)
                           for u, v in zip(got_row, ref_row))
    value_error = abs(last["value"] - reference["value"])
    gradient_error = abs(last["gradient"] - reference["gradient"])

    # Block boundary changes must stay inside the same error envelope.
    boundary_error = 0.0
    for block in (1, 7, 16, 96, 128):
        variant = barycenters(row, block=block)
        boundary_error = max(
            boundary_error,
            max(abs(u - v) for got_row, ref_row in zip(variant["barycenters"], reference_bary)
                for u, v in zip(got_row, ref_row)),
            abs(variant["value"] - reference["value"]),
            abs(variant["gradient"] - reference["gradient"]),
        )

    # The streaming scale update must agree with the full-matrix update.
    model = dict(theta=0.0, velocity=0.0, iteration=0)
    batch = [fixture(12, 9, k) for k in range(18, 22)]
    dense_model = step(dict(model), batch, 1)
    streamed_model = step(dict(model), batch, 1, stream=True)
    update_error = max(abs(streamed_model[key] - dense_model[key]) for key in ("theta", "velocity"))
    streamed_parallel = step(dict(model), batch, 2, stream=True)

    # Includes every conversion, native workspace and in-flight consumed block.
    # ru_maxrss is kilobytes on Linux, bytes on macOS.
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_is_kilobytes = sys.platform.startswith("linux")
    peak_rss_bytes = raw_rss * 1024 if rss_is_kilobytes else raw_rss
    report = dict(
        shape=[128, 96],
        dimensions=2,
        epsilon=0.3,
        seed=18,
        rounds=ROUNDS,
        times_ns=timed,
        median_ns=median_ns,
        median_ms=median_ns / 1e6,
        median_budget_ms=TIME_BUDGET_MS,
        within_budget=median_ns / 1e6 <= TIME_BUDGET_MS,
        converged=last["converged"],
        residual=last["residual"],
        coordinate_error=coordinate_error,
        value_error=value_error,
        gradient_error=gradient_error,
        block_boundary_error=boundary_error,
        update_error=update_error,
        error_limit=ERROR_LIMIT,
        within_error_limit=max(coordinate_error, value_error, gradient_error,
                               boundary_error, update_error) <= ERROR_LIMIT,
        streaming_parallel_exact=streamed_parallel == streamed_model,
        # Reported after all conversions, workspaces and in-flight results.
        peak_rss_raw=raw_rss,
        peak_rss_bytes=peak_rss_bytes,
        rss_unit="kilobytes" if rss_is_kilobytes else "bytes",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
