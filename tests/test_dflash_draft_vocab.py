# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash2 draft vocabulary subsetting and dynamic context rows."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
from mlx_vlm.speculative.drafters.dspark.config import DSparkConfig
from mlx_vlm.speculative.drafters.dspark.dspark import DSparkDraftModel
from mlx_vlm.speculative.drafters.qwen3_dflash.config import (
    DFlashConfig as V1DFlashConfig,
)
from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

from omlx.model_profiles import MODEL_SPECIFIC_PROFILE_FIELDS
from omlx.model_settings import ModelSettings
from omlx.patches.qwen35_packed_linear import _pack
from omlx.speculative import dflash as dd
from omlx.speculative.dflash import draft_vocab as dv

VOCAB = 96
HIDDEN = 32
TARGET_LAYERS = 6
TARGET_LAYER_IDS = [1, 3, 5]
WINDOW = 12
BLOCK = 4


def _make_sampler(temp: float = 0.8, top_p: float = 0.9, top_k: int = 0, min_p: float = 0.0):
    def _sample(lp):
        return mx.random.categorical(lp * (1.0 / temp))

    _sample.temp = temp
    _sample.top_p = top_p
    _sample.top_k = top_k
    _sample.min_p = min_p
    return _sample


def _tiny_dflash2_params(**overrides):
    params = {
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "num_target_layers": TARGET_LAYERS,
        "sliding_window": WINDOW,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "tie_word_embeddings": False,
        "dflash_config": {
            "block_size": BLOCK,
            "conv_group_size": 8,
            "conv_kernel_size": 2,
            "mask_token_id": VOCAB - 1,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": TARGET_LAYER_IDS,
        },
    }
    params.update(overrides)
    return params


def _tiny_target(*, quantized: bool = False, tied: bool = False, seed: int = 11):
    mx.random.seed(seed)
    embed = nn.Embedding(VOCAB, HIDDEN)
    embed.weight = mx.random.normal((VOCAB, HIDDEN)) * 0.2
    if tied:
        lm_head = None
    elif quantized:
        lin = nn.Linear(HIDDEN, VOCAB, bias=False)
        lin.weight = mx.random.normal((VOCAB, HIDDEN)) * 0.2
        lm_head = nn.QuantizedLinear.from_linear(lin, group_size=32, bits=4)
    else:
        lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        lm_head.weight = mx.random.normal((VOCAB, HIDDEN)) * 0.2
    language = SimpleNamespace(
        model_type="qwen4_moe_text",
        config={
            "text_config": {
                "hidden_size": HIDDEN,
                "num_hidden_layers": TARGET_LAYERS,
                "vocab_size": VOCAB,
            }
        },
        model=SimpleNamespace(layers=[object()] * TARGET_LAYERS, embed_tokens=embed),
        lm_head=lm_head,
        rollback_speculative_cache=lambda *args, **kwargs: None,
    )
    mx.eval(embed.parameters())
    if lm_head is not None:
        mx.eval(lm_head.parameters())
    return SimpleNamespace(language_model=language)


def _init_weights(module: nn.Module, seed: int = 0) -> None:
    mx.random.seed(seed)
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(module.parameters())
    }
    module.load_weights(list(params.items()), strict=False)
    mx.eval(module.parameters())


def _build_dflash2_drafter(
    *,
    base_ids=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
    quantized: bool = False,
    tied: bool = False,
    fused: bool = False,
    post_softcap: float | None = None,
    final_softcap: float | None = None,
    output_multiplier: float = 1.0,
    valid_vocab_size: int | None = None,
    with_subset: bool = True,
    seed: int = 0,
):
    dflash_cfg = {
        "block_size": BLOCK,
        "conv_group_size": 8,
        "conv_kernel_size": 2,
        "mask_token_id": VOCAB - 1,
        "selector_rank": 32 if fused else 8,
        "selector_top_k": 16 if fused else 4,
        "target_layer_ids": TARGET_LAYER_IDS,
    }
    params = _tiny_dflash2_params(
        dflash_config=dflash_cfg,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_softcap,
    )
    model = DFlash2DraftModel(DFlash2Config.from_dict(params))
    _init_weights(model, seed=seed)
    target = _tiny_target(quantized=quantized, tied=tied, seed=seed + 1)
    model.bind(target)
    head = (
        dv.DraftVocabHead.from_model(
            model, base_ids, valid_vocab_size=valid_vocab_size
        )
        if with_subset
        else None
    )
    return dd.DFlashDrafter(
        model,
        block_size=BLOCK,
        source_path="tiny",
        post_softcap=post_softcap,
        valid_vocab_size=valid_vocab_size,
        draft_vocab_head=head,
    )


def _captured(n: int, seed: int = 5):
    mx.random.seed(seed)
    return [mx.random.normal((1, n, HIDDEN)) for _ in TARGET_LAYER_IDS]


class _MaskHead(nn.Module):
    """Oracle wrapper masking non-subset full-vocab rows to -inf."""

    def __init__(self, inner, allowed_ids: list[int]):
        super().__init__()
        self.inner = inner
        mask = [-float("inf")] * VOCAB
        for tid in allowed_ids:
            mask[tid] = 0.0
        self._mask = mx.array(mask, dtype=mx.float32)

    def __call__(self, x):
        return self.inner(x) + self._mask


# ---------------------------------------------------------------------------
# File parsing, env toggle & fallback tests
# ---------------------------------------------------------------------------


def test_parse_bundled_qwen4_mtp_vocab():
    assert dv.DEFAULT_QWEN4_VOCAB_PATH.is_file()
    base_ids = dv.parse_draft_vocab_file(dv.DEFAULT_QWEN4_VOCAB_PATH, max_vocab=248320)
    assert len(base_ids) == 40282
    assert base_ids[0] == 0
    assert base_ids[-1] == 248076
    assert len(set(base_ids)) == 40282
    assert all(base_ids[i] < base_ids[i + 1] for i in range(len(base_ids) - 1))

    clipped = dv.parse_draft_vocab_file(dv.DEFAULT_QWEN4_VOCAB_PATH, max_vocab=100)
    assert clipped == tuple(range(100))


def test_resolve_draft_vocab_path_opt_in_and_fallbacks(tmp_path, monkeypatch):
    monkeypatch.delenv(dv.ENV_DRAFT_VOCAB, raising=False)
    # Default off
    assert dv.resolve_draft_vocab_path(None, model_type="qwen4_moe_text") is None
    assert dv.resolve_draft_vocab_path("0", model_type="qwen4_moe_text") is None
    # Auto opt-in only on Qwen4
    assert dv.resolve_draft_vocab_path("1", model_type="qwen4_moe_text") == dv.DEFAULT_QWEN4_VOCAB_PATH
    assert dv.resolve_draft_vocab_path("auto", model_type="qwen4_moe") == dv.DEFAULT_QWEN4_VOCAB_PATH
    assert dv.resolve_draft_vocab_path("1", model_type="qwen3_5_moe") is None
    assert dv.resolve_draft_vocab_path("1", model_type="llama") is None

    # Env var overrides setting
    custom = tmp_path / "custom.txt"
    custom.write_text("0 2 4\n")
    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, str(custom))
    assert dv.resolve_draft_vocab_path(None, model_type="qwen3_5_moe") == custom

    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, "0")
    assert dv.resolve_draft_vocab_path("1", model_type="qwen4_moe_text") is None

    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, str(tmp_path / "missing.txt"))
    assert dv.resolve_draft_vocab_path(None, model_type="qwen4_moe_text") is None


def test_model_settings_and_profile_classification():
    assert "dflash_draft_vocab" in MODEL_SPECIFIC_PROFILE_FIELDS
    assert ModelSettings().dflash_draft_vocab is None
    assert ModelSettings(dflash_draft_vocab=True).dflash_draft_vocab == "1"
    assert ModelSettings(dflash_draft_vocab=False).dflash_draft_vocab == "0"
    assert ModelSettings(dflash_draft_vocab="  /tmp/v.txt ").dflash_draft_vocab == "/tmp/v.txt"


def test_load_dflash_drafter_fallback_on_empty_or_non_qwen4(tmp_path, monkeypatch):
    params = _tiny_dflash2_params(architectures=["DFlash2DraftModel"])
    model = DFlash2DraftModel(DFlash2Config.from_dict(params))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(nn.utils.tree_flatten(model.parameters())),
    )
    (tmp_path / "config.json").write_text(json.dumps(params))

    # Non-Qwen4 with env=1 falls back to full lm_head.
    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, "1")
    target_non_qwen4 = _tiny_target()
    target_non_qwen4.language_model.model_type = "qwen3_5_moe"
    drafter = dd.load_dflash_drafter(str(tmp_path), target_non_qwen4)
    assert drafter.draft_vocab_head is None

    # Empty custom vocab file falls back to full lm_head.
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("# comment only\n")
    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, str(empty_file))
    target_qwen4 = _tiny_target()
    drafter_empty = dd.load_dflash_drafter(str(tmp_path), target_qwen4)
    assert drafter_empty.draft_vocab_head is None

    # Valid custom vocab file enables DraftVocabHead.
    valid_file = tmp_path / "vocab.txt"
    valid_file.write_text("0 1 2 3 4 5\n")
    monkeypatch.setenv(dv.ENV_DRAFT_VOCAB, str(valid_file))
    drafter_ok = dd.load_dflash_drafter(
        str(tmp_path), target_qwen4, draft_vocab=None
    )
    # Env var took precedence over None setting -> enabled.
    assert drafter_ok.draft_vocab_head is not None
    assert drafter_ok.draft_vocab_head.base_ids == (0, 1, 2, 3, 4, 5)


# ---------------------------------------------------------------------------
# LM head dense / quantized / packed / tied equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quantized", "tied", "output_mult", "softcap"),
    [
        (False, False, 1.0, None),
        (False, False, 0.5, 15.0),
        (True, False, 1.0, None),
        (True, False, 0.75, 12.0),
        (False, True, 1.0, None),
    ],
)
def test_draft_vocab_head_logits_match_full_head(
    quantized, tied, output_mult, softcap
):
    base_ids = (0, 2, 5, 9, 12, 18, 25)
    drafter = _build_dflash2_drafter(
        base_ids=base_ids,
        quantized=quantized,
        tied=tied,
        output_multiplier=output_mult,
        final_softcap=softcap,
        valid_vocab_size=80,
    )
    head = drafter.draft_vocab_head
    assert head is not None
    hidden = mx.random.normal((2, 3, HIDDEN)) * 0.5
    dyn_ids = (30, 41, 79)
    sub_logits, vocab_ids = head.logits(hidden, dyn_ids)
    full_logits = drafter.model._logits(hidden)
    expected = full_logits[:, :, vocab_ids]
    mx.eval(sub_logits, expected)
    assert vocab_ids.tolist() == list(base_ids) + list(dyn_ids)
    assert mx.allclose(sub_logits, expected, atol=1e-4, rtol=1e-4).item()
    # Second call with identical dyn_ids hits the cache cleanly.
    sub_logits2, vocab_ids2 = head.logits(hidden, dyn_ids)
    assert vocab_ids2 is vocab_ids
    assert mx.array_equal(sub_logits, sub_logits2).item()


def test_draft_vocab_head_supports_packed_linear():
    mx.random.seed(3)
    in_dim, out_dim = 256, 128
    lin = nn.Linear(in_dim, out_dim, bias=False)
    lin.weight = mx.random.normal((out_dim, in_dim), dtype=mx.bfloat16) * 0.1
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    mx.eval(qlin.parameters())

    # Pack into M5 PackedLinear format (tile size 32).
    packed = _pack([qlin])[0]
    mx.eval(packed.packed_weight, packed.packed_scales, packed.packed_biases)

    mock_model = SimpleNamespace(
        lm_head=packed,
        config=SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None),
    )
    head = dv.DraftVocabHead.from_model(mock_model, [0, 3, 7, 15, 31])
    assert head is not None
    x = mx.random.normal((1, 3, in_dim), dtype=mx.bfloat16)
    sub_logits, vocab_ids = head.logits(x, (40, 55))
    ref_logits = mx.quantized_matmul(
        x, qlin.weight, qlin.scales, qlin.biases, transpose=True, group_size=64, bits=4
    )[:, :, vocab_ids]
    mx.eval(sub_logits, ref_logits)
    assert mx.allclose(sub_logits, ref_logits, atol=1e-2, rtol=1e-2).item()


# ---------------------------------------------------------------------------
# Dynamic context rows & batched heterogeneous union
# ---------------------------------------------------------------------------


def test_dynamic_context_vocab_tail_dedup_clip_and_union():
    base_set = frozenset({0, 1, 2})
    tracker = dv.DynamicContextVocab(
        base_set, effective_vocab=2000, prompt_tail_limit=768, max_dynamic=1024
    )
    # Prompt has 900 tokens: first 132 are <768 tail and must be ignored.
    prompt = [100 + i for i in range(900)]
    tracker.seed_prompt(prompt)
    tracked = set(tracker.newest_first())
    assert 100 not in tracked  # outside latest 768
    assert 231 not in tracked  # index 131 is outside latest 768
    assert 232 in tracked  # index 132 = 900 - 768
    assert 999 in tracked

    # Base tokens, negatives, and >= effective_vocab tokens are filtered out.
    tracker.add_tokens([-5, 0, 1, 2, 2000, 2500, 1500])
    assert 1500 in set(tracker.newest_first())
    assert not ({-5, 0, 1, 2, 2000, 2500} & set(tracker.newest_first()))

    # Overflow past 1024 evicts oldest entries while keeping newest anchors.
    tracker.add_tokens(range(1000, 1600))
    assert len(tracker) == 1024
    assert 1599 in set(tracker.newest_first())
    assert 232 not in set(tracker.newest_first())

    # Heterogeneous c=4 cohort union keeps newest tokens from every row within 1024.
    rows = []
    for r in range(4):
        t = dv.DynamicContextVocab(base_set, effective_vocab=10000, max_dynamic=1024)
        t.add_tokens(range(1000 * (r + 1), 1000 * (r + 1) + 400))
        rows.append(t)
    union = dv.union_dynamic_vocab(rows, max_dynamic=1024)
    assert len(union) == 1024
    assert len(set(union)) == 1024
    # Every row's newest token is present in the bounded union.
    for r in range(4):
        assert (1000 * (r + 1) + 399) in union


# ---------------------------------------------------------------------------
# Exact token-ID remapping across all selection modes
# ---------------------------------------------------------------------------


def _assert_greedy_matches_masked_oracle(
    *, fused: bool, post_softcap: float | None = None
):
    base_ids = tuple(range(0, 24))
    extra = [30, 45, 70]
    subset = list(base_ids) + extra

    sub_drafter = _build_dflash2_drafter(
        base_ids=base_ids, fused=fused, post_softcap=post_softcap, seed=7
    )
    oracle = _build_dflash2_drafter(
        fused=fused, post_softcap=post_softcap, with_subset=False, seed=7
    )
    oracle.model.lm_head = _MaskHead(oracle.model.lm_head, subset)

    raw = _captured(6, seed=9)
    sub_drafter.seed_request("r0", raw, position=0)
    sub_drafter.bind_uid("r0", 0, prompt_tokens=[1, 30, 45])
    oracle.seed(0, raw)

    state_sub = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    state_ora = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    anchor = mx.array([70], dtype=mx.uint32)
    step_cap = _captured(1, seed=13)
    sub_drafter.draft([(None, state_sub, step_cap, anchor, None)])
    oracle.draft([(None, state_ora, step_cap, anchor, None)])

    assert state_sub.drafts.tolist() == state_ora.drafts.tolist()
    assert all(t in subset for t in state_sub.drafts.tolist())


def test_exact_remapping_dflash2_selector_greedy_and_post_softcap():
    _assert_greedy_matches_masked_oracle(fused=False, post_softcap=None)
    _assert_greedy_matches_masked_oracle(fused=True, post_softcap=None)
    _assert_greedy_matches_masked_oracle(fused=False, post_softcap=10.0)
    _assert_greedy_matches_masked_oracle(fused=True, post_softcap=10.0)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("post_softcap", [None, 8.0])
def test_exact_remapping_dflash2_selector_sampled(fused, post_softcap):
    base_ids = tuple(range(0, 24))
    extra = [35, 60]
    subset = list(base_ids) + extra
    sub_drafter = _build_dflash2_drafter(
        base_ids=base_ids, fused=fused, post_softcap=post_softcap, seed=15
    )
    oracle = _build_dflash2_drafter(
        fused=fused, post_softcap=post_softcap, with_subset=False, seed=15
    )
    oracle.model.lm_head = _MaskHead(oracle.model.lm_head, subset)

    sampler = _make_sampler(temp=0.7, top_p=0.95)
    gen_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.7),
        samplers=[sampler],
        tokens=[[2, 35]],
        uids=[0],
    )
    raw = _captured(5, seed=19)
    sub_drafter.seed(0, raw)
    oracle.seed(0, raw)

    state_sub = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    state_ora = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    anchor = mx.array([60], dtype=mx.uint32)
    step_cap = _captured(1, seed=21)

    mx.random.seed(1234)
    sub_drafter.draft([(gen_batch, state_sub, step_cap, anchor, None)])
    mx.random.seed(1234)
    oracle.draft([(gen_batch, state_ora, step_cap, anchor, None)])

    assert state_sub.drafts.tolist() == state_ora.drafts.tolist()
    assert all(t in subset for t in state_sub.drafts.tolist())
    # SparseDraftQ or dense q rows must expose full-vocab width (VOCAB).
    q = state_sub.draft_accept_lps
    if hasattr(q, "vocab"):
        assert q.vocab == VOCAB
        assert q[0].shape == (VOCAB,)
    else:
        assert len(q) == BLOCK - 1
        assert all(row.shape == (VOCAB,) for row in q)


def test_exact_remapping_v1_greedy_and_sampled():
    cfg = V1DFlashConfig.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": TARGET_LAYERS,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            "dflash_config": {
                "block_size": BLOCK,
                "mask_token_id": VOCAB - 1,
                "target_layer_ids": TARGET_LAYER_IDS,
            },
        }
    )
    base_ids = tuple(range(0, 16))
    subset = list(base_ids) + [42, 77]

    m_sub = DFlashDraftModel(cfg)
    _init_weights(m_sub, seed=31)
    m_sub.bind(_tiny_target(seed=32))
    d_sub = dd.DFlashDrafter(
        m_sub,
        block_size=BLOCK,
        source_path="v1",
        draft_vocab_head=dv.DraftVocabHead.from_model(m_sub, base_ids),
    )

    m_ora = DFlashDraftModel(cfg)
    _init_weights(m_ora, seed=31)
    m_ora.bind(_tiny_target(seed=32))
    m_ora.lm_head = _MaskHead(m_ora.lm_head, subset)
    d_ora = dd.DFlashDrafter(m_ora, block_size=BLOCK, source_path="v1")

    raw = _captured(5, seed=33)
    d_sub.seed(0, raw)
    d_ora.seed(0, raw)
    step = _captured(1, seed=34)
    anchor = mx.array([42, 77], dtype=mx.uint32)

    s_sub = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    s_ora = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, draft_sampler=None)
    d_sub.draft([(None, s_sub, step, anchor, None)])
    d_ora.draft([(None, s_ora, step, anchor, None)])
    assert s_sub.drafts.tolist() == s_ora.drafts.tolist()

    # Sampled DFlash v1
    sampler = _make_sampler(temp=0.8, top_p=0.9)
    gen_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.8),
        samplers=[sampler],
        tokens=[[42]],
        uids=[0],
    )
    mx.random.seed(999)
    d_sub.draft([(gen_batch, s_sub, step, anchor, None)])
    mx.random.seed(999)
    d_ora.draft([(gen_batch, s_ora, step, anchor, None)])
    assert s_sub.drafts.tolist() == s_ora.drafts.tolist()
    assert len(s_sub.draft_accept_lps) == BLOCK - 1
    assert all(row.shape == (VOCAB,) for row in s_sub.draft_accept_lps)


def test_exact_remapping_markov_greedy_and_sampled():
    cfg = DSparkConfig.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": TARGET_LAYERS,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            "block_size": BLOCK - 1,
            "dflash_config": {
                "markov_rank": 8,
                "mask_token_id": VOCAB - 1,
                "projector_type": "dspark",
                "target_layer_ids": TARGET_LAYER_IDS,
            },
        }
    )
    base_ids = tuple(range(0, 16))
    subset = list(base_ids) + [40, 88]

    m_sub = DSparkDraftModel(cfg)
    _init_weights(m_sub, seed=41)
    m_sub.bind(_tiny_target(seed=42))
    d_sub = dd.DFlashDrafter(
        m_sub,
        block_size=BLOCK,
        source_path="dspark",
        draft_vocab_head=dv.DraftVocabHead.from_model(m_sub, base_ids),
    )

    m_ora = DSparkDraftModel(cfg)
    _init_weights(m_ora, seed=41)
    m_ora.bind(_tiny_target(seed=42))
    m_ora.lm_head = _MaskHead(m_ora.lm_head, subset)
    d_ora = dd.DFlashDrafter(m_ora, block_size=BLOCK, source_path="dspark")

    raw = _captured(5, seed=43)
    d_sub.seed(0, raw)
    d_ora.seed(0, raw)
    step = _captured(1, seed=44)
    anchor = mx.array([40, 88], dtype=mx.uint32)

    s_sub = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, depth=3, draft_sampler=None)
    s_ora = SimpleNamespace(uid=0, drafts=None, draft_lps=None, draft_accept_lps=None, depth=3, draft_sampler=None)
    d_sub.draft([(None, s_sub, step, anchor, None)])
    d_ora.draft([(None, s_ora, step, anchor, None)])
    assert s_sub.drafts.tolist() == s_ora.drafts.tolist()

    # Sampled Markov
    sampler = _make_sampler(temp=0.9, top_p=0.95)
    gen_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(temperature=0.9),
        samplers=[sampler],
        tokens=[[40]],
        uids=[0],
    )
    mx.random.seed(555)
    d_sub.draft([(gen_batch, s_sub, step, anchor, None)])
    mx.random.seed(555)
    d_ora.draft([(gen_batch, s_ora, step, anchor, None)])
    assert s_sub.drafts.tolist() == s_ora.drafts.tolist()
    assert len(s_sub.draft_accept_lps) == BLOCK - 1
    assert all(row.shape == (VOCAB,) for row in s_sub.draft_accept_lps)


def test_batched_heterogeneous_cohort_and_predraft_adopt():
    base_ids = tuple(range(0, 16))
    drafter = _build_dflash2_drafter(base_ids=base_ids, fused=True, seed=51)
    oracle = _build_dflash2_drafter(fused=True, with_subset=False, seed=51)

    # Four concurrent rows with distinct non-base prompt tokens.
    prompts = [
        [20, 21, 22],
        [30, 31],
        [40, 41],
        [50, 51, 52],
    ]
    union_subset = list(base_ids) + [t for p in prompts for t in p] + [61, 62, 63, 64]
    oracle.model.lm_head = _MaskHead(oracle.model.lm_head, union_subset)

    raw = _captured(4, seed=52)
    jobs = []
    oracle_jobs = []
    states_sub = []
    states_ora = []
    for uid, pt in enumerate(prompts):
        drafter.seed_request(f"req-{uid}", raw, position=0)
        drafter.bind_uid(f"req-{uid}", uid, prompt_tokens=pt)
        oracle.seed(uid, raw)
        st_s = SimpleNamespace(uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None)
        st_o = SimpleNamespace(uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None)
        states_sub.append(st_s)
        states_ora.append(st_o)
        anchor = mx.array([61 + uid], dtype=mx.uint32)
        step = _captured(1, seed=60 + uid)
        jobs.append((None, st_s, step, anchor, None))
        oracle_jobs.append((None, st_o, step, anchor, None))

    drafter.draft(jobs)
    oracle.draft(oracle_jobs)
    for st_s, st_o in zip(states_sub, states_ora):
        assert st_s.drafts.tolist() == st_o.drafts.tolist()
        assert all(t in union_subset for t in st_s.drafts.tolist())

    # Predraft + adopt batch with heterogeneous rows.
    items = [
        (
            SimpleNamespace(
                tokens=[prompts[uid] + [61 + uid]],
                uids=[uid],
                samplers=[None],
                fallback_sampler=None,
            ),
            states_sub[uid],
            _captured(BLOCK, seed=70 + uid),
            mx.array([2], dtype=mx.int32),
            mx.array([20 + uid], dtype=mx.int32),
        )
        for uid in range(4)
    ]
    assert drafter.predraft_batch(items)
    drafter.adopt_predraft_batch(states_sub, [2, 2, 2, 2])
    for st in states_sub:
        assert st.drafts.shape == (BLOCK - 1,)
        assert all(t in union_subset for t in st.drafts.tolist())
