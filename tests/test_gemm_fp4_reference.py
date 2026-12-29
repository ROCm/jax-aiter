# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_fp4_bf16 against float32: the output and both gradients.

The other FP4 GEMM tests check shapes and finiteness, compare the low-level
``gemm_fp4`` with its own dequantized operands, or compare two FP4 paths with
each other, so an error that leaves finite numbers can pass them. Here each of
the three products is compared with the float32 product of the BF16 inputs.
MXFP4's rounding leaves a relative error of about 0.16 on normal data; a weight
shuffled twice, a Hadamard transform on one operand alone, or an operand split
in its shuffled layout, about 1.4.
"""

import contextlib
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax_aiter.gemm_fp4.quantizer import _fused_quant_available

pytestmark = pytest.mark.skipif(
    not _fused_quant_available(),
    reason="CastMxfp4DualJA / GemmFp4FwdJA FFI not available (run 'make ja_mods')",
)

# The gemm_fp4 SUBMODULE (the package re-exports a function of the same name).
g = importlib.import_module("jax_aiter.gemm_fp4.gemm_fp4")
from jax_aiter.gemm_fp4 import gemm_fp4_bf16  # noqa: E402

TOLERANCE = 0.2


def _inputs(m, k, n):
    ka, kb, kg = jax.random.split(jax.random.PRNGKey(0), 3)
    a = jax.random.normal(ka, (m, k), dtype=jnp.bfloat16)
    b = (jax.random.normal(kb, (n, k)) * k ** -0.5).astype(jnp.bfloat16)
    grad_out = jax.random.normal(kg, (m, n), dtype=jnp.bfloat16)
    return a, b, grad_out


def _forward_backward(fn, out_shardings=None):
    def run(a, b, grad_out):
        out, pullback = jax.vjp(fn, a, b)
        return (out, *pullback(grad_out))
    return jax.jit(run, out_shardings=out_shardings)


def _errors(a, b, grad_out, out_shardings=None):
    """Relative errors of the output, dA and dB against float32."""
    want = _forward_backward(lambda x, w: x @ w.T)(
        *(t.astype(jnp.float32) for t in (a, b, grad_out)))
    got = _forward_backward(gemm_fp4_bf16, out_shardings)(a, b, grad_out)
    return [float(np.linalg.norm(np.asarray(x, np.float32) - np.asarray(y))
                  / np.linalg.norm(np.asarray(y))) for x, y in zip(got, want)]


@contextlib.contextmanager
def _hadamard_passes(monkeypatch, passes):
    """JA_FP4_HADAMARD_PASSES=passes (None: unset), as the module reads it at import."""
    if passes is None:
        monkeypatch.delenv("JA_FP4_HADAMARD_PASSES", raising=False)
    else:
        monkeypatch.setenv("JA_FP4_HADAMARD_PASSES", passes)
    before = g._HADAMARD_PASSES
    g._set_hadamard_passes(g._parse_hadamard_passes())
    jax.clear_caches()
    try:
        yield
    finally:
        g._set_hadamard_passes(before)
        jax.clear_caches()


def test_one_device_matches_float32():
    """With the default settings, where nothing partitions the weight's cast."""
    errors = _errors(*_inputs(1024, 1024, 1024))
    assert max(errors) < TOLERANCE, errors


@pytest.mark.parametrize(
    "passes", [None, "none", "grad", "backward", "fprop", "dgrad", "wgrad", "all"])
def test_every_hadamard_setting_matches_float32(monkeypatch, passes):
    """The transform cancels in a product only when both operands carry it."""
    with _hadamard_passes(monkeypatch, passes):
        errors = _errors(*_inputs(1024, 1024, 1024))
    assert max(errors) < TOLERANCE, errors


@pytest.mark.parametrize("m, k, n", [(320, 1024, 1024), (1024, 320, 1024), (1024, 1024, 320)],
                         ids=["m", "k", "n"])
def test_a_contraction_that_is_no_multiple_of_256_is_refused(m, k, n):
    """Each of M, K and N is the contraction of one of the three GEMMs."""
    with pytest.raises(ValueError, match="must be a multiple of 256"):
        _errors(*_inputs(m, k, n))


@pytest.mark.multigpu
@pytest.mark.parametrize("weight", [P(), P("data", None), P(None, "data")],
                         ids=["replicated", "split_n", "split_k"])
@pytest.mark.parametrize("activation", [P("data", None), P(None, "data")],
                         ids=["tokens", "hidden"])
def test_sharded_matches_float32(activation, weight):
    """The gradient split on its tokens, as in data parallelism and FSDP, and the
    activation on its tokens or, where Shardy places it so, on its hidden dim; the
    results sharded like the gradient, the activation and the weight."""
    if jax.device_count() < 4:
        pytest.skip("needs 4 devices")
    mesh = Mesh(np.asarray(jax.devices()[:4]), ("data",))
    shardings = [NamedSharding(mesh, spec) for spec in (P("data", None), activation, weight)]
    a, b, grad_out = _inputs(4096, 4096, 4096)
    errors = _errors(jax.device_put(a, shardings[1]), jax.device_put(b, shardings[2]),
                     jax.device_put(grad_out, shardings[0]), tuple(shardings))
    assert max(errors) < TOLERANCE, errors
