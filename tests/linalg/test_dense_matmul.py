"""DenseGemv / DenseSyrk / DenseWeightedSyrk against numpy, on both the Warp
and the cuBLAS path."""
import numpy as np
import pytest
import warp as wp

from cupiqp.dense.dense_matmul import (
    WARP_MATMUL_MAX_COLS,
    WARP_MATMUL_MAX_ROWS,
    CublasHandle,
    DenseGemv,
    DenseSyrk,
    DenseWeightedSyrk,
    _use_warp_scaled_syrk,
)
from tests.helpers import DTYPES, broadcast, to_wp
from tests.tolerances import MATMUL_TOL

# (rows, cols): small enough for the Warp kernels, and large enough for cuBLAS.
SHAPES = {
    "warp": (WARP_MATMUL_MAX_ROWS // 2, WARP_MATMUL_MAX_COLS // 2),
    "cublas": (WARP_MATMUL_MAX_ROWS + 8, WARP_MATMUL_MAX_COLS + 4),
    "zero_rows": (0, WARP_MATMUL_MAX_COLS + 4),
}
WEIGHTED_SHAPES = {**SHAPES, "extended": (48, 24), "fallback": (49, 25)}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("transpose", [False, True])
def test_gemv(dtype, shape, B, transpose):
    rows, cols = SHAPES[shape]
    np_dtype = wp.dtype_to_numpy(dtype)
    rng = np.random.default_rng(0)
    M = rng.standard_normal((B, rows, cols)).astype(np_dtype)
    k_in, k_out = (rows, cols) if transpose else (cols, rows)
    x = rng.standard_normal((B, k_in)).astype(np_dtype)
    alpha = -0.5
    gemv = DenseGemv(B, rows, cols, dtype, CublasHandle())
    z = wp.full((B, k_out), 7.0, dtype=dtype, device="cuda")     # overwritten
    gemv(to_wp(M, dtype), to_wp(x, dtype), z, transpose=transpose, alpha=alpha)
    op = np.swapaxes(M, 1, 2) if transpose else M
    t = MATMUL_TOL[dtype]
    np.testing.assert_allclose(z.numpy(), alpha * np.einsum("bij,bj->bi", op, x),
                               rtol=t["rtol"], atol=t["atol"] * max(1, k_in))


@pytest.mark.parametrize("shape", ["warp", "cublas"])
@pytest.mark.parametrize("B", [1, 16])
def test_gemv_row_strided_vectors(shape, B):
    """x and z may be column slices of wider arrays, as in the KKT solver."""
    rows, cols = SHAPES[shape]
    rng = np.random.default_rng(1)
    M = rng.standard_normal((B, rows, cols))
    x_wide = to_wp(rng.standard_normal((B, cols + 5)), wp.float64)
    z_wide = wp.zeros((B, rows + 4), dtype=wp.float64, device="cuda")
    x, z = x_wide[:, 2:2 + cols], z_wide[:, 1:1 + rows]
    DenseGemv(B, rows, cols, wp.float64, CublasHandle())(to_wp(M, wp.float64), x, z)
    expected = np.einsum("bij,bj->bi", M, x_wide.numpy()[:, 2:2 + cols])
    out = z_wide.numpy()
    np.testing.assert_allclose(out[:, 1:1 + rows], expected, rtol=1e-12, atol=1e-11)
    assert not out[:, 0].any() and not out[:, 1 + rows:].any()       # outside the slice untouched


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("accumulate", [False, True])
def test_syrk_upper_triangle(dtype, shape, B, accumulate):
    rows, cols = SHAPES[shape]
    np_dtype = wp.dtype_to_numpy(dtype)
    rng = np.random.default_rng(2)
    A = rng.standard_normal((B, rows, cols)).astype(np_dtype)
    C0 = rng.standard_normal((B, cols, cols)).astype(np_dtype)
    C = to_wp(C0, dtype)
    DenseSyrk(B, rows, cols, dtype, CublasHandle())(to_wp(A, dtype), C, accumulate=accumulate)
    expected = np.einsum("bki,bkj->bij", A, A) + (C0 if accumulate else 0.0)
    upper = np.triu(np.ones((cols, cols), dtype=bool))
    t = MATMUL_TOL[dtype]
    np.testing.assert_allclose(C.numpy()[:, upper], expected[:, upper],
                               rtol=t["rtol"], atol=t["atol"] * max(1, rows))



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", sorted(WEIGHTED_SHAPES))
@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("accumulate", [False, True])
def test_weighted_syrk_upper_triangle(dtype, shape, B, accumulate):
    rows, cols = WEIGHTED_SHAPES[shape]
    np_dtype = wp.dtype_to_numpy(dtype)
    rng = np.random.default_rng(3)
    G = rng.standard_normal((B, rows, cols)).astype(np_dtype)
    w = np.abs(rng.standard_normal((B, rows))).astype(np_dtype)
    w[:, ::3] = 0.0                     # zero weights: rows that must add nothing
    C0 = rng.standard_normal((B, cols, cols)).astype(np_dtype)
    C = to_wp(C0, dtype)
    syrk = DenseWeightedSyrk(B, rows, cols, dtype, CublasHandle(), "cuda")
    syrk(to_wp(G, dtype), to_wp(w, dtype), C, accumulate=accumulate)
    expected = np.einsum("bki,bk,bkj->bij", G, w, G) + (C0 if accumulate else 0.0)
    upper = np.triu(np.ones((cols, cols), dtype=bool))
    t = MATMUL_TOL[dtype]
    np.testing.assert_allclose(C.numpy()[:, upper], expected[:, upper],
                               rtol=t["rtol"], atol=t["atol"] * max(1, rows))


@pytest.mark.parametrize("arch,dtype,rows,cols,expected", [
    (120, wp.float64, 40, 20, True),
    (120, wp.float64, 48, 24, True),
    (120, wp.float64, 49, 24, False),
    (120, wp.float64, 48, 25, False),
    (120, wp.float64, 40, 16, False),
    (120, wp.float32, 40, 20, False),
    (90, wp.float64, 40, 20, False),
    (100, wp.float64, 40, 20, False),
    (121, wp.float64, 40, 20, False),
    (120, wp.float64, 39, 20, False),
    (120, wp.float64, 40, 17, True),
])
def test_weighted_syrk_dispatch_scope(arch, dtype, rows, cols, expected):
    assert _use_warp_scaled_syrk(
        rows, cols, dtype, arch, "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
    ) is expected


@pytest.mark.parametrize("device_name", [
    "NVIDIA GeForce RTX 5090",
    "NVIDIA GeForce RTX 5070 Ti",
    "NVIDIA GeForce RTX 5070 Laptop GPU",
])
def test_weighted_syrk_other_gpu_models_keep_existing_dispatch(device_name):
    assert not _use_warp_scaled_syrk(40, 20, wp.float64, 120, device_name)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows,cols", [(40, 20), (48, 24)])
@pytest.mark.parametrize("accumulate", [False, True])
def test_weighted_syrk_scaled_rank_deficient(dtype, rows, cols, accumulate):
    B = 8
    rng = np.random.default_rng(71)
    np_dtype = wp.dtype_to_numpy(dtype)
    G = rng.standard_normal((B, rows, cols)).astype(np_dtype)
    G[:, :, -1] = G[:, :, 0]
    w = np.logspace(-6, 6, rows).astype(np_dtype)[None, :].repeat(B, axis=0)
    w[:, ::3] = 0
    w[0] = 0
    C0 = rng.standard_normal((B, cols, cols)).astype(np_dtype)
    C = to_wp(C0 if accumulate else np.full_like(C0, np.nan), dtype)
    syrk = DenseWeightedSyrk(B, rows, cols, dtype, CublasHandle(), "cuda")
    syrk(to_wp(G, dtype), to_wp(w, dtype), C, accumulate=accumulate)
    g_ref, w_ref = G.astype(np.float64), w.astype(np.float64)
    product = np.matmul(g_ref.swapaxes(1, 2), w_ref[:, :, None] * g_ref)
    magnitude = np.matmul(np.abs(g_ref).swapaxes(1, 2), w_ref[:, :, None] * np.abs(g_ref))
    expected = product + (C0 if accumulate else 0)
    bound = np.finfo(np_dtype).eps * (4 * rows + 8) * (
        magnitude + (np.abs(C0) if accumulate else 0)
    )
    upper = np.triu(np.ones((cols, cols), dtype=bool))
    actual = C.numpy()[:, upper]
    assert np.isfinite(actual).all()
    assert np.all(np.abs(actual - expected[:, upper]) <= bound[:, upper])


@pytest.mark.parametrize("cols", [17, 25])
def test_weighted_syrk_constructor_routes_fp64(cols):
    device = wp.get_device("cuda")
    handle = CublasHandle()
    DenseWeightedSyrk(1, 40, cols, wp.float64, handle, device)
    # Outside the legacy small range, only the scaled Warp path avoids cuBLAS.
    target = device.arch == 120 and device.name == "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
    assert (handle._handle is None) == (target and cols == 17)


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("rows", [1, 40])
def test_weighted_syrk_preserves_mixed_exponent_cross_term(rows, accumulate):
    G = np.zeros((1, rows, 17))
    G[0, 0, :2] = [2.0**-100, 2.0**1000]
    cross = 2.0**-100
    initial = np.zeros((1, 17, 17))
    initial[0, 0, 1] = cross if accumulate else np.nan
    C = to_wp(initial)
    product = DenseWeightedSyrk(1, rows, 17, wp.float64, CublasHandle(), "cuda")
    product(to_wp(G), to_wp(np.full((1, rows), 2.0**-1000)), C, accumulate=accumulate)
    assert C.numpy()[0, 0, 1] == (2 * cross if accumulate else cross)


def test_weighted_syrk_graph_reads_updated_weights():
    B, rows, cols = 8, 48, 24
    rng = np.random.default_rng(11)
    G = rng.standard_normal((rows, cols))
    weights = np.abs(rng.standard_normal((B, rows)))
    g, w = broadcast(to_wp(G), B), to_wp(weights)
    C = wp.empty((B, cols, cols), dtype=wp.float64, device="cuda")
    syrk = DenseWeightedSyrk(B, rows, cols, wp.float64, CublasHandle(), "cuda")
    syrk(g, w, C)
    with wp.ScopedCapture(device="cuda") as capture:
        syrk(g, w, C)
    upper = np.triu(np.ones((cols, cols), dtype=bool))
    for scale in (0.0, 1.0, 1e3):
        current_weights = weights * scale
        wp.copy(w, to_wp(current_weights))
        wp.capture_launch(capture.graph)
        expected = np.matmul(G.T, current_weights[:, :, None] * G)
        t = MATMUL_TOL[wp.float64]
        np.testing.assert_allclose(C.numpy()[:, upper], expected[:, upper],
                                   rtol=t["rtol"], atol=t["atol"] * rows)
