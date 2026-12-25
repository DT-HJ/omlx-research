# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA main attention over packed affine K/V rows.

The reference is the dense kernel on ``mx.dequantize`` of the same K/V, so the
packed kernel must match it bit for bit, on the SIMD-group (native extension)
kernel and on the tensor-unit (NAX) kernel.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.attention import fast
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (fast.is_native_available() and fast.has_symbol("sparse_gqa_attention_affine")),
    reason="native packed Qwen4 GQA not built",
)
nax_only = pytest.mark.skipif(
    not qsa_nax.nax_available(), reason="tensor-unit (NAX) GPU required"
)
TENSOR_UNITS = [False, pytest.param(True, marks=nax_only)]


def _view_of_larger_buffer(array, extra=300):
    shape = (*array.shape[:2], array.shape[2] + extra, array.shape[3])
    buffer = mx.zeros(shape, array.dtype)
    buffer[:, :, : array.shape[2]] = array
    mx.eval(buffer)
    return buffer[:, :, : array.shape[2]]


def _cache_kv(tokens, bits, dtype):
    keys = (mx.random.normal((1, 2, tokens, 256)) * 3).astype(dtype)
    values = (mx.random.normal((1, 2, tokens, 256)) * 3).astype(dtype)
    packed = [
        tuple(
            _view_of_larger_buffer(part)
            for part in mx.quantize(x, group_size=64, bits=bits)
        )
        for x in (keys, values)
    ]
    dense = [
        mx.dequantize(*part, group_size=64, bits=bits, dtype=dtype) for part in packed
    ]
    return packed, dense


def _selected_blocks(q_offset, query_tokens, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for position in range(q_offset, q_offset + query_tokens):
        complete = (position + 1) // 4
        if complete <= 512:
            rows.append(np.arange(512))
        else:
            rows.append(np.sort(rng.choice(complete, size=512, replace=False)))
    return mx.array(np.stack(rows)[None, None].astype(np.uint32))


@pytest.mark.parametrize(
    ("bits", "dtype", "key_tile", "dimension_tile", "query_heads"),
    [
        (4, mx.bfloat16, 64, 64, 16),
        (8, mx.bfloat16, 64, 64, 16),
        (4, mx.float16, 64, 64, 16),
        (8, mx.float16, 64, 64, 16),
        (4, mx.bfloat16, 128, 32, 24),
        (8, mx.float16, 256, 32, 24),
        (4, mx.bfloat16, 128, 64, 16),
    ],
)
def test_packed_kernel_equals_dense_kernel_on_dequantized_kv(
    bits, dtype, key_tile, dimension_tile, query_heads
):
    mx.random.seed(17)
    tokens, query_tokens = 4100, 37
    q_offset = tokens - query_tokens
    queries = mx.random.normal((1, query_heads, query_tokens, 256)).astype(dtype)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, bits, dtype)
    blocks = _selected_blocks(q_offset, query_tokens)

    args = (blocks, 256**-0.5, q_offset)
    tiles = {"key_tile": key_tile, "dimension_tile": dimension_tile}
    dense = fast.sparse_gqa_attention(queries, dense_k, dense_v, *args, **tiles)
    packed = fast.sparse_gqa_attention_affine(
        queries, packed_k, packed_v, *args, bits, **tiles
    )
    mx.eval(dense, packed)

    assert bool(mx.all(mx.isfinite(packed)))
    assert float(mx.max(mx.abs(packed.astype(mx.float32)))) > 0.1
    assert bool(mx.array_equal(packed, dense))


@pytest.mark.parametrize("bits", [4, 8])
def test_packed_kernel_masks_future_rows_in_first_chunk(bits):
    mx.random.seed(23)
    tokens, query_tokens = 2304, 41
    queries = mx.random.normal((1, 16, query_tokens, 256)).astype(mx.bfloat16)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, bits, mx.bfloat16)
    blocks = _selected_blocks(0, query_tokens)

    dense = fast.sparse_gqa_attention(
        queries, dense_k, dense_v, blocks, 256**-0.5, 0, key_tile=64, dimension_tile=64
    )
    packed = fast.sparse_gqa_attention_affine(
        queries,
        packed_k,
        packed_v,
        blocks,
        256**-0.5,
        0,
        bits,
        key_tile=64,
        dimension_tile=64,
    )
    mx.eval(dense, packed)
    assert bool(mx.array_equal(packed, dense))


@nax_only
@pytest.mark.parametrize(
    ("bits", "query_heads", "first_chunk"),
    [
        (4, 16, False),
        (8, 24, False),
        (4, 16, True),
        (8, 16, True),
    ],
)
def test_nax_packed_kernel_equals_nax_dense_kernel(bits, query_heads, first_chunk):
    mx.random.seed(31)
    tokens, query_tokens = (2304, 41) if first_chunk else (4103, 57)
    q_offset = 0 if first_chunk else tokens - query_tokens
    queries = mx.random.normal((1, query_heads, query_tokens, 256)).astype(mx.bfloat16)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, bits, mx.bfloat16)
    blocks = _selected_blocks(q_offset, query_tokens)[:, 0]

    dense = qsa_nax.sparse_gqa_attention(
        queries, dense_k, dense_v, blocks, q_offset=q_offset
    )
    packed = qsa_nax.sparse_gqa_attention_affine(
        queries, packed_k, packed_v, blocks, q_offset=q_offset, bits=bits
    )
    mx.eval(dense, packed)

    assert bool(mx.all(mx.isfinite(packed)))
    assert float(mx.max(mx.abs(packed.astype(mx.float32)))) > 0.1
    assert bool(mx.array_equal(packed, dense))


def _use_kernel_family(monkeypatch, tensor_units):
    if not tensor_units:
        monkeypatch.setattr(qsa_nax, "nax_available", lambda: False)
    monkeypatch.setattr(qsa_fast, "_NATIVE_QSA_AFFINE_DISABLED", False)
    monkeypatch.setattr(qsa_fast, "dense_kv_max_tokens", lambda bits: 0)
    calls = {"nax": 0, "simd": 0}
    for key, owner in (("nax", qsa_nax), ("simd", fast)):
        kernel = owner.sparse_gqa_attention_affine

        def counting(*args, _key=key, _kernel=kernel, **kwargs):
            calls[_key] += 1
            return _kernel(*args, **kwargs)

        monkeypatch.setattr(owner, "sparse_gqa_attention_affine", counting)
    return calls


def _gathered(queries, packed_k, packed_v, index_queries, pooled, bits, chunk):
    tokens = packed_k[0].shape[2]
    return qsa_fast.contiguous_causal_gathered_qsa(
        queries,
        packed_k,
        packed_v,
        index_queries,
        # Only their shapes are read: the completed blocks come pooled.
        mx.zeros((1, tokens, 128), dtype=mx.bfloat16),
        mx.broadcast_to(mx.arange(tokens, dtype=mx.int32), (1, tokens)),
        num_query_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        compress_ratio=4,
        token_budget=2048,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, positions: x,
        pooled_index_keys=pooled,
        query_chunk=chunk,
        kv_group_size=64,
        kv_bits=bits,
    )


def _gathered_inputs(bits):
    mx.random.seed(29)
    tokens, query_tokens = 6000, 200
    queries = mx.random.normal((1, 16, query_tokens, 256)).astype(mx.bfloat16)
    packed, _ = _cache_kv(tokens, bits, mx.bfloat16)
    index_queries = mx.random.normal((1, query_tokens, 4, 128)).astype(mx.bfloat16)
    pooled = mx.random.normal((1, tokens // 4, 128)).astype(mx.bfloat16)
    mx.eval(queries, index_queries, pooled)
    return queries, packed, index_queries, pooled


def _count_dense_copies(monkeypatch):
    calls = []
    dense_copy = qsa_fast._dequantize_qsa_kv

    def counting(*args):
        calls.append(1)
        return dense_copy(*args)

    monkeypatch.setattr(qsa_fast, "_dequantize_qsa_kv", counting)
    return calls


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("tensor_units", TENSOR_UNITS)
def test_gathered_prefill_reads_packed_rows_above_threshold(
    monkeypatch, bits, tensor_units
):
    queries, (packed_k, packed_v), index_queries, pooled = _gathered_inputs(bits)
    history = packed_k[0].shape[2]
    calls = _use_kernel_family(monkeypatch, tensor_units)
    copies = _count_dense_copies(monkeypatch)

    outputs = []
    for limit, expected_copies in ((history, 1), (history - 1, 0)):
        monkeypatch.setattr(
            qsa_fast, "dense_kv_max_tokens", lambda _, limit=limit: limit
        )
        copies.clear()
        calls.update(nax=0, simd=0)
        output = _gathered(queries, packed_k, packed_v, index_queries, pooled, bits, 64)
        mx.eval(output)
        outputs.append(output)
        assert len(copies) == expected_copies
        if expected_copies == 0:
            assert calls == (
                {"nax": 3, "simd": 0} if tensor_units else {"nax": 0, "simd": 3}
            )
        else:
            assert calls == {"nax": 0, "simd": 0}

    assert bool(mx.array_equal(*outputs))


@pytest.mark.parametrize("tensor_units", TENSOR_UNITS)
def test_gathered_prefill_falls_back_to_dense_kv_when_the_kernel_fails(
    monkeypatch, tensor_units
):
    queries, (packed_k, packed_v), index_queries, pooled = _gathered_inputs(4)
    _use_kernel_family(monkeypatch, tensor_units)
    monkeypatch.setattr(qsa_fast, "_NATIVE_QSA_AFFINE_PROVEN", False)
    monkeypatch.setattr(qsa_fast, "_NAX_QSA_AFFINE_PROVEN", False)
    expected = _gathered(queries, packed_k, packed_v, index_queries, pooled, 4, 64)
    mx.eval(expected)

    def broken(*args, **kwargs):
        raise RuntimeError("kernel unavailable")

    owner = qsa_nax if tensor_units else fast
    monkeypatch.setattr(owner, "sparse_gqa_attention_affine", broken)
    copies = _count_dense_copies(monkeypatch)
    output = _gathered(queries, packed_k, packed_v, index_queries, pooled, 4, 64)
    mx.eval(output)

    assert len(copies) == 1
    assert qsa_fast._NATIVE_QSA_AFFINE_DISABLED
    assert not qsa_fast.affine_sparse_gqa_available()
    assert bool(mx.array_equal(output, expected))
