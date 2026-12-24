# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP head K/V cache formats: bf16 (default), affine8, affine4.

Runs the embedded draft head alone with the served model's attention shapes
(16 query heads, 2 K/V heads, head_dim 256, 2048-token QSA budget), so priming
and decode take the same kernel paths as a real request.
"""

import functools
import importlib

import mlx.core as mx
import pytest

from omlx.model_settings import ModelSettings
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.mlx_lm_mtp import prompt_priming

HIDDEN, HC, VOCAB = 32, 2, 64
BYTES_PER_TOKEN = {"bf16": 2048, "affine8": 1088, "affine4": 576}


@functools.cache
def _qwen4():
    # Applied on first use: applying it at collection time would change which
    # wrapper other test modules end up with around mlx-vlm model resolution.
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    return (
        importlib.import_module("mlx_vlm.models.qwen4_exp.language"),
        importlib.import_module("mlx_vlm.models.qwen4_exp"),
    )


def _build(scheme):
    language, qwen4_exp = _qwen4()
    text = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=8192,
        hc_count=HC,
        hc_lowrank=8,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    vision = qwen4_exp.VisionConfig(
        model_type="qwen4_exp",
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=4,
        patch_size=14,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    config = qwen4_exp.ModelConfig(
        text_config=text,
        vision_config=vision,
        model_type="qwen4_exp",
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=58,
        vision_end_token_id=59,
        vocab_size=VOCAB,
    )
    mx.random.seed(7)
    language.configure_mtp_head_kv_runtime(scheme=scheme)
    try:
        model = language.LanguageModel(text, config)
        model.mtp = language.Qwen4ExpMTPModule(text)
    finally:
        language.configure_mtp_head_kv_runtime(scheme="bf16")
    model.set_dtype(mx.bfloat16)
    # Random weights give a near-uniform softmax that averages K/V errors away
    # (and zeroed history barely moves the output). Sharpen it.
    attention = model.mtp.layers[0].self_attn
    for proj, gain in (
        (attention.q_proj, 6),
        (attention.k_proj, 6),
        (attention.o_proj, 8),
    ):
        proj.weight = proj.weight * gain
    mx.eval(model.parameters())
    return model


def _inputs(length):
    mx.random.seed(11)
    hidden = mx.random.normal((1, length, HC * HIDDEN)).astype(mx.bfloat16)
    tokens = mx.random.randint(0, VOCAB, (1, length)).astype(mx.uint32)
    mx.eval(hidden, tokens)
    return hidden, tokens


def _feed(model, cache, inputs, sizes, start=0):
    hidden, tokens = inputs
    logits = None
    for size in sizes:
        logits = model.mtp_forward(
            hidden[:, start : start + size],
            tokens[:, start : start + size],
            cache,
            logits_keep=1,
        )
        mx.eval(logits, [entry.state for entry in cache])
        start += size
    return logits[:, -1].astype(mx.float32)


def _kv(cache):
    language = _qwen4()[0]
    entry = cache[0]
    out = []
    for stored in (entry.keys, entry.values):
        if isinstance(entry, language.QSAQuantizedKVCache):
            stored = mx.dequantize(
                *stored, group_size=entry.group_size, bits=entry.bits
            )
        out.append(stored[..., : entry.offset, :].astype(mx.float32))
    return out


def _gap(a, b):
    return float(mx.max(mx.abs(a - b)).item()) / float(mx.max(mx.abs(a)).item())


def test_setting_defaults_to_bf16_and_rejects_unknown_formats():
    language = _qwen4()[0]
    assert ModelSettings().mtp_head_kv_scheme == "bf16"
    assert ModelSettings(mtp_head_kv_scheme="AFFINE4").mtp_head_kv_scheme == "affine4"
    with pytest.raises(ValueError):
        ModelSettings(mtp_head_kv_scheme="int4")
    with pytest.raises(ValueError):
        language.configure_mtp_head_kv_runtime(scheme="int4")


@pytest.mark.parametrize("scheme", ["bf16", "affine8", "affine4"])
def test_head_cache_keeps_the_format_chosen_at_construction(scheme):
    language = _qwen4()[0]
    model = _build(scheme)
    cache = model.make_mtp_cache()
    if scheme == "bf16":
        assert type(cache[0]) is language.QSAKVCache
    else:
        assert type(cache[0]) is language.QSAQuantizedKVCache
        assert cache[0].bits == int(scheme.removeprefix("affine"))

    _feed(model, cache, _inputs(64), [64])
    parts = []
    for stored in (cache[0].keys, cache[0].values):
        parts.extend(stored if isinstance(stored, (tuple, list)) else [stored])
    capacity = parts[0].shape[2]
    assert sum(part.nbytes for part in parts) / capacity == BYTES_PER_TOKEN[scheme]


@pytest.mark.parametrize("scheme", ["affine8", "affine4"])
def test_chunked_priming_matches_one_shot(scheme):
    model = _build(scheme)
    inputs = _inputs(3000)
    whole = model.make_mtp_cache()
    chunked = model.make_mtp_cache()

    expected = _feed(model, whole, inputs, [3000])
    actual = _feed(model, chunked, inputs, [1500, 700, 800])

    for a, b in zip(_kv(whole), _kv(chunked)):
        assert _gap(a, b) < 0.02
    assert _gap(expected, actual) < 0.02


@pytest.mark.parametrize("scheme", ["affine8", "affine4"])
def test_snapshot_and_rollback_continue_like_the_live_cache(scheme):
    model = _build(scheme)
    inputs = _inputs(3003)
    live = model.make_mtp_cache()
    _feed(model, live, inputs, [2560])

    snapshot = prompt_priming._cache_at_offset(live, 2560)
    assert snapshot is not None and snapshot[0].offset == 2560
    assert type(snapshot[0]) is type(live[0])

    tail = [440, 1, 1, 1]
    expected = _feed(model, live, inputs, tail, start=2560)
    resumed = _feed(model, snapshot, inputs, tail, start=2560)
    assert _gap(expected, resumed) < 1e-3
    for a, b in zip(_kv(live), _kv(snapshot)):
        assert _gap(a, b) < 1e-3

    assert live[0].trim(3) == 3
    again = _feed(model, live, inputs, [1, 1, 1], start=3000)
    assert _gap(expected, again) < 1e-3


def _round_trip(x, bits):
    packed = mx.quantize(x, group_size=64, bits=bits)
    return mx.dequantize(*packed, group_size=64, bits=bits).astype(x.dtype)


def _bf16_copy(entry):
    cache = _qwen4()[0].QSAKVCache()
    for name in ("keys", "values"):
        stored = mx.dequantize(
            *getattr(entry, name), group_size=entry.group_size, bits=entry.bits
        )
        setattr(cache, name, mx.contiguous(stored[..., : entry.offset, :]))
    cache.offset = entry.offset
    cache._geometric_capacity_managed = False
    entry._copy_indexer_row(cache, 0)
    append = cache.update_and_fetch
    cache.update_and_fetch = lambda keys, values: append(
        _round_trip(keys, entry.bits), _round_trip(values, entry.bits)
    )
    return cache


@pytest.mark.parametrize("scheme", ["affine8", "affine4"])
def test_quantized_head_matches_bf16_on_the_same_values(scheme):
    model = _build(scheme)
    inputs = _inputs(3040)
    cache = model.make_mtp_cache()
    _feed(model, cache, inputs, [2999])

    for size, start in ((1, 2999), (40, 3000)):
        oracle = [_bf16_copy(cache[0])]
        expected = _feed(model, oracle, inputs, [size], start=start)
        actual = _feed(model, cache, inputs, [size], start=start)
        assert _gap(expected, actual) < 0.01


@pytest.mark.parametrize("scheme", ["affine8", "affine4"])
def test_quantized_head_batch_merge_extract_and_fallback_flag(scheme):
    language = _qwen4()[0]
    model = _build(scheme)
    c0 = model.make_mtp_cache()
    c1 = model.make_mtp_cache()
    assert not getattr(type(c0[0]), "_omlx_mtp_batched_head_cache", False)

    inputs = _inputs(128)
    _feed(model, c0, inputs, [64], start=0)
    _feed(model, c1, inputs, [96], start=16)

    merged = language.BatchQSAQuantizedKVCache.merge([c0[0], c1[0]])
    assert isinstance(merged, language.BatchQSAQuantizedKVCache)
    ext0 = merged.extract(0)
    ext1 = merged.extract(1)
    assert type(ext0) is language.QSAQuantizedKVCache
    assert ext0.offset == 64 and ext1.offset == 96
    assert ext0.bits == c0[0].bits and ext1.bits == c1[0].bits
    for a, b in zip(_kv(c0), _kv([ext0])):
        assert _gap(a, b) < 1e-5
    for a, b in zip(_kv(c1), _kv([ext1])):
        assert _gap(a, b) < 1e-5
