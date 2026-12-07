"""Compare dispatched weighted products to explicit scale-then-SYRK.

The scale-then-SYRK reference is the previous weighted-product path for shapes
outside the default 32-row, 16-column Warp range. Measurements exclude
compilation and use CUDA graphs; no hardware performance counters are required.
"""
import argparse
import csv
import importlib.metadata
import statistics
from pathlib import Path

import numpy as np
import warp as wp

import cupiqp
from cupiqp.dense.dense_matmul import CublasHandle, DenseSyrk, DenseWeightedSyrk
from cupiqp.dense.dense_matmul_kernels import (
    create_scale_rows_by_sqrt_kernel,
)


class _ObservedHandle(CublasHandle):
    used = False

    def get(self):
        self.used = True
        return super().get()


def _capture(fn, repetitions):
    fn()
    wp.synchronize_device()
    with wp.ScopedCapture(device="cuda") as capture:
        for _ in range(repetitions):
            fn()
    return capture.graph


def _time_us(graph, repetitions):
    start = wp.Event("cuda", enable_timing=True)
    end = wp.Event("cuda", enable_timing=True)
    wp.record_event(start)
    wp.capture_launch(graph)
    wp.record_event(end)
    return wp.get_event_elapsed_time(start, end) * 1000 / repetitions


def _benchmark(batch, rows, cols, dtype):
    rng = np.random.default_rng(42)
    np_dtype = wp.dtype_to_numpy(dtype)
    G = rng.standard_normal((batch, rows, cols)).astype(np_dtype)
    w = np.abs(rng.standard_normal((batch, rows))).astype(np_dtype)
    if rows > 1:
        w[:, ::3] = 0
    g_dev, w_dev = (wp.array(a, device="cuda") for a in (G, w))
    outputs = [wp.zeros((batch, cols, cols), dtype=dtype, device="cuda") for _ in range(2)]
    scaled = wp.empty_like(g_dev)
    cublas = CublasHandle()
    unweighted = DenseSyrk(batch, rows, cols, dtype, cublas)
    dispatch_handle = _ObservedHandle()
    dispatched = DenseWeightedSyrk(batch, rows, cols, dtype, dispatch_handle, "cuda")
    scale_kernel = create_scale_rows_by_sqrt_kernel(dtype)

    def scale_then_syrk():
        wp.launch(scale_kernel, dim=(batch, rows, cols), inputs=[g_dev, w_dev, scaled])
        unweighted(scaled, outputs[0], accumulate=True)

    def dispatch():
        dispatched(g_dev, w_dev, outputs[1], accumulate=True)

    methods = (scale_then_syrk, dispatch)
    reference = np.matmul(
        G.astype(np.float64).swapaxes(1, 2),
        w.astype(np.float64)[:, :, None] * G.astype(np.float64),
    )
    upper = np.triu(np.ones((cols, cols), dtype=bool))
    for fn, output in zip(methods, outputs):
        fn()
        np.testing.assert_allclose(
            output.numpy()[:, upper], reference[:, upper],
            rtol=1e-6 if dtype is wp.float32 else 1e-12,
            atol=(1e-6 if dtype is wp.float32 else 1e-12) * rows,
        )
    repetitions = 64
    graphs = [_capture(fn, repetitions) for fn in methods]
    for graph in graphs:
        for _ in range(3):
            wp.capture_launch(graph)
    wp.synchronize_device()
    samples = [[], []]
    for repeat in range(9):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for index in order:
            samples[index].append(_time_us(graphs[index], repetitions))
    medians = [statistics.median(values) for values in samples]
    device = wp.get_device("cuda")
    return {
        "gpu": device.name, "arch": device.arch, "dtype": dtype.__name__,
        "batch": batch, "rows": rows, "cols": cols,
        "dispatch_backend": "cublas" if dispatch_handle.used else "warp",
        "reference_us": medians[0], "dispatch_us": medians[1],
        "dispatch_speedup": medians[0] / medians[1],
        "reference_samples_us": repr(samples[0]),
        "dispatch_samples_us": repr(samples[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[40, 48, 49])
    parser.add_argument("--cols", nargs="+", type=int, default=[20, 24, 25])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 128, 1024])
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f64")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if any(value <= 0 for value in (*args.rows, *args.cols, *args.batch_sizes)):
        parser.error("rows, cols and batch sizes must be positive")
    wp.init()
    print(f"cupiqp source: {cupiqp.__file__}", flush=True)
    for package in ("cupiqp", "warp-lang", "numpy", "nvmath-python"):
        print(f"{package} {importlib.metadata.version(package)}", flush=True)
    dtype = wp.float32 if args.dtype == "f32" else wp.float64
    cases = [(batch, rows, cols) for rows in args.rows for cols in args.cols for batch in args.batch_sizes]
    if args.reverse:
        cases.reverse()
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for batch, rows, cols in cases:
            result = _benchmark(batch, rows, cols, dtype)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            output.flush()
            print(
                f"B={batch} G=({rows},{cols}) backend={result['dispatch_backend']}"
                f" dispatch_speedup={result['dispatch_speedup']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
