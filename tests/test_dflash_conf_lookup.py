# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash2 per-step confidence truncation and adaptive suffix lookup."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.model_profiles import MODEL_SPECIFIC_PROFILE_FIELDS
from omlx.model_settings import ModelSettings
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import fused_batch
from omlx.speculative.dflash import DFlashDrafter, selection
from omlx.speculative.dflash.depth import (
    confidence_prefix_length,
    extract_draft_confidences,
    resolve_conf_mode,
    resolve_min_conf,
)
from omlx.speculative.dflash.suffix_lookup import (
    AdaptiveLookupGate,
    SuffixIndex,
    SuffixLookupManager,
    resolve_suffix_lookup_enabled,
)
from tests.test_dflash_batched import (
    BLOCK,
    HIDDEN,
    TARGET_LAYER_IDS,
    VOCAB,
    _captured,
    _tiny_drafter,
    _tiny_target,
)


def test_settings_and_env_opt_in(monkeypatch):
    # Defaults keep both features off.
    assert resolve_min_conf() == 0.0
    assert resolve_conf_mode() == "per_step"
    assert resolve_suffix_lookup_enabled() is False

    monkeypatch.setenv("OMLX_DFLASH_MIN_CONF", "0.55")
    monkeypatch.setenv("OMLX_DFLASH_CONF_MODE", "cumulative")
    monkeypatch.setenv("OMLX_DFLASH_SUFFIX_LOOKUP", "1")
    assert resolve_min_conf() == pytest.approx(0.55)
    assert resolve_conf_mode() == "cumulative"
    assert resolve_suffix_lookup_enabled() is True

    settings = ModelSettings(
        dflash_enabled=True,
        dflash_min_conf=0.5,
        dflash_conf_mode="per_step",
        dflash_suffix_lookup=True,
    )
    assert settings.dflash_min_conf == 0.5
    assert settings.dflash_conf_mode == "per_step"
    assert settings.dflash_suffix_lookup is True
    for field_name in ("dflash_min_conf", "dflash_conf_mode", "dflash_suffix_lookup"):
        assert field_name in MODEL_SPECIFIC_PROFILE_FIELDS

    with pytest.raises(ValueError, match="dflash_min_conf"):
        ModelSettings(dflash_min_conf=1.5)
    with pytest.raises(ValueError, match="dflash_conf_mode"):
        ModelSettings(dflash_conf_mode="invalid")


def test_confidence_prefix_length_modes():
    probs = [0.9, 0.7, 0.4, 0.8]
    # per_step (--spec-min-p): stops at 0.4 < 0.5 -> keeps 2.
    assert confidence_prefix_length(probs, min_conf=0.5, mode="per_step") == 2
    # cumulative (--draft-conf): 0.9 >= 0.5, 0.9*0.7=0.63 >= 0.5, 0.63*0.4=0.252 < 0.5 -> keeps 2.
    assert confidence_prefix_length(probs, min_conf=0.5, mode="cumulative") == 2
    # cumulative with tighter floor: 0.9 >= 0.7, 0.9*0.7=0.63 < 0.7 -> keeps 1.
    assert confidence_prefix_length(probs, min_conf=0.7, mode="cumulative") == 1
    # min_drafts=1 prevents truncating below 1 for batched cohorts.
    assert (
        confidence_prefix_length([0.2, 0.1], min_conf=0.5, mode="per_step", min_drafts=1)
        == 1
    )
    assert confidence_prefix_length([0.2, 0.1], min_conf=0.5, mode="per_step") == 0
    # Disabled when min_conf == 0.0.
    assert confidence_prefix_length(probs, min_conf=0.0) == 4
    # Non-finite values stop cleanly.
    assert confidence_prefix_length([0.9, float("nan"), 0.9], min_conf=0.5) == 1


def test_select_greedy_with_conf_matches_candidate_selector_and_probs():
    drafter = _tiny_drafter(seed=3)
    selector = drafter.model.candidate_selector
    mx.random.seed(12)
    hidden = mx.random.normal((2, BLOCK - 1, HIDDEN))
    logits = mx.random.normal((2, BLOCK - 1, VOCAB)) * 2.0
    anchors = mx.array([4, 17], dtype=mx.int32)

    expected = selector.select(hidden, logits, anchors, selection.greedy_proposals)
    got = selection.select_greedy_with_conf(selector, hidden, logits, anchors)
    got_tokens = mx.concatenate([t for t, _, _ in got], axis=0)
    assert got_tokens.tolist() == expected.tolist()
    for _, lps, conf in got:
        assert lps == []
        vals = conf.reshape(-1).tolist()
        assert len(vals) == BLOCK - 1
        assert all(0.0 < p <= 1.0 for p in vals)

    # Peaked logits yield high confidence; flat logits yield ~1/VOCAB.
    peaked = mx.full((1, 2, VOCAB), -10.0)
    peaked[:, 0, 5] = 10.0
    peaked[:, 1, :] = 0.0
    selector.hidden_projection.weight = mx.zeros_like(selector.hidden_projection.weight)
    res = selection.select_greedy_with_conf(selector, hidden[:1, :2], peaked, anchors[:1])
    confs = res[0][2].reshape(-1).tolist()
    assert confs[0] > 0.99
    assert confs[1] < 0.1


def test_drafter_confidence_truncation_and_predraft_parity():
    drafter_full = _tiny_drafter(seed=0)
    drafter_conf = _tiny_drafter(seed=0)
    drafter_conf.min_conf = 0.6
    drafter_conf.conf_mode = "per_step"

    # Zero selector edges and bias model logits so pos 0 is confident, pos 1..2 are flat.
    for d in (drafter_full, drafter_conf):
        d.model.candidate_selector.hidden_projection.weight = mx.zeros_like(
            d.model.candidate_selector.hidden_projection.weight
        )

        def fake_logits(h, _vocab=VOCAB):
            b, p, _ = h.shape
            arr = mx.zeros((b, p, _vocab), dtype=mx.float32)
            # Position 0 strongly prefers token 7; later positions are nearly uniform.
            boost = ((mx.arange(_vocab) == 7).astype(mx.float32) * 8.0)[None, None, :]
            first = boost
            rest = mx.zeros((b, max(0, p - 1), _vocab), dtype=mx.float32)
            return mx.concatenate([first, rest], axis=1)[:, :p, :]

        d.model._logits = fake_logits

    cap = _captured(4, seed=21)
    anchor = mx.array([3], dtype=mx.uint32)
    s_full = SimpleNamespace(uid=0)
    s_conf = SimpleNamespace(uid=0)
    drafter_full.draft([(None, s_full, cap, anchor, None)])
    drafter_conf.draft([(None, s_conf, cap, anchor, None)])
    assert len(s_full.drafts.tolist()) == BLOCK - 1
    assert s_conf.drafts.tolist() == [7]

    # Predraft + adopt_predraft yields the identical truncated block.
    drafter_pre = _tiny_drafter(seed=0)
    drafter_pre.min_conf = 0.6
    drafter_pre.conf_mode = "per_step"
    drafter_pre.model.candidate_selector.hidden_projection.weight = mx.zeros_like(
        drafter_pre.model.candidate_selector.hidden_projection.weight
    )
    drafter_pre.model._logits = drafter_conf.model._logits
    drafter_pre.seed(0, _captured(2, seed=1))
    s_pre = SimpleNamespace(uid=0)
    full_verify = _captured(BLOCK, seed=22)
    assert drafter_pre.predraft(None, s_pre, full_verify, mx.array([2]), anchor)
    drafter_pre.adopt_predraft(s_pre, 2)
    assert s_pre.drafts.tolist() == [7]


def test_causal_dflash2_respects_adaptive_false():
    drafter = _tiny_drafter(seed=0)
    drafter.model.config.is_causal = True
    drafter.adaptive = False
    gen_batch = SimpleNamespace(
        model=SimpleNamespace(),
        samplers=[None],
        fallback_sampler=None,
        prompt_cache=[],
    )
    assert drafter.depth_controller_factory(gen_batch) is None
    drafter.adaptive = True
    assert drafter.depth_controller_factory(gen_batch) is not None


def test_extract_draft_confidences_sparse_and_dense():
    tokens = mx.array([[3, 5]], dtype=mx.int32)
    sparse = bg.SparseDraftQ(
        ids=mx.array([[3, 4], [1, 5]], dtype=mx.int32),
        logq=mx.log(mx.array([[0.8, 0.2], [0.4, 0.6]], dtype=mx.float32)),
        vocab=16,
    )
    confs = extract_draft_confidences(tokens, sparse)
    assert confs is not None
    assert confs.tolist() == pytest.approx([0.8, 0.6], rel=1e-4)

    dense = [
        mx.log(mx.array([0.1, 0.1, 0.1, 0.7] + [0.0] * 12, dtype=mx.float32)),
        mx.log(mx.array([0.1] * 5 + [0.5] + [0.0] * 10, dtype=mx.float32)),
    ]
    confs_dense = extract_draft_confidences(tokens, dense)
    assert confs_dense is not None
    assert confs_dense.tolist() == pytest.approx([0.7, 0.5], rel=1e-4)


def test_suffix_index_matching_and_large_token_collision_safety():
    idx = SuffixIndex(min_match=3, max_match=16)
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    idx.extend(prompt, [10, 11, 12])
    tokens, match_len = idx.match(5)
    assert match_len == 3
    assert tokens == [13, 14, 15, 16, 17]

    # Token ids > 2^20 share 20-bit trigram keys with small ids; exact backward check rejects false matches.
    big = (1 << 20) + 10
    idx2 = SuffixIndex(min_match=3, max_match=16)
    idx2.extend([big, 11, 12, 99, 100], [10, 11, 12])
    tokens2, match_len2 = idx2.match(4)
    assert (tokens2, match_len2) == ([], 0)


def test_adaptive_lookup_gate_triggers_on_code_and_auto_disables_on_prose():
    gate = AdaptiveLookupGate(margin=0.03)
    # Seed baseline DFlash2 cycles (accepting ~2.0 of 3 drafts in 20ms).
    for _ in range(5):
        gate.observe(
            was_lookup=False,
            drafted=3,
            accepted=2,
            match_len=0,
            round_ms=20.0,
            draft_ms=1.5,
        )

    # Strong code/JSON match (len=12, 6 available tokens) triggers lookup.
    k_code = gate.choose(dflash_drafts=3, lookup_avail=6, match_len=12)
    assert k_code > 0

    # Simulate prose with false 3-token matches that fail acceptance (0 accepted).
    for _ in range(3):
        gate.observe(
            was_lookup=True,
            drafted=3,
            accepted=0,
            match_len=3,
            round_ms=22.0,
        )
    # Auto-disabled into quiet cooldown AND bucket-0 acceptance rate dropped.
    assert gate.quiet_activations == 1
    assert gate.lookup_rate(3) < 0.4
    assert gate.choose(dflash_drafts=3, lookup_avail=4, match_len=3) == 0

    # After cooldown elapses on prose, short prose matches STILL stay disabled by cost gate.
    for _ in range(gate.QUIET_CYCLES):
        gate.observe(
            was_lookup=False,
            drafted=3,
            accepted=2,
            match_len=0,
            round_ms=20.0,
            draft_ms=1.5,
        )
    assert gate.choose(dflash_drafts=3, lookup_avail=3, match_len=3) == 0
    # Yet a genuinely long code-edit repeat (bucket 2/3) immediately re-engages!
    assert gate.choose(dflash_drafts=3, lookup_avail=6, match_len=16) > 0


def test_drafter_suffix_lookup_skips_neural_draft_and_keeps_ring_synced():
    drafter = _tiny_drafter(seed=5)
    drafter.suffix_lookup_enabled = True
    drafter.suffix_lookup = SuffixLookupManager(min_match=3, max_match=32, max_drafts=5)
    # Seed a baseline so gate knows DFlash2 takes ~20ms for 2 accepted.
    for _ in range(3):
        drafter.suffix_lookup.gate.observe(
            was_lookup=False, drafted=3, accepted=2, match_len=0, round_ms=20.0, draft_ms=1.5
        )

    # Short 4-token match stays with DFlash2 when DFlash2 baseline is strong (bucket 0 prior=0.55).
    prompt = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    gen_batch = SimpleNamespace(
        tokens=[list(prompt)],
        samplers=[None],
        fallback_sampler=None,
        model=SimpleNamespace(),
    )
    state = SimpleNamespace(uid=0, depth=3)

    called = {"count": 0}
    orig_draft_batched = drafter._draft_batched

    def spy_draft_batched(*args, **kwargs):
        called["count"] += 1
        return orig_draft_batched(*args, **kwargs)

    drafter._draft_batched = spy_draft_batched

    # A 6-token match (bucket 1, prior=0.78) picks optimal k=2 lookup and skips neural draft!
    drafter.draft(
        [(gen_batch, state, _captured(6, seed=1), mx.array([20, 21, 22, 23, 24, 25]), None)]
    )
    assert called["count"] == 0
    assert state.copy_drafts is True
    assert state.drafts.tolist() == [26, 27]
    # Verify context ring still received all 6 captured rows as pending.
    assert drafter._rows[0].pending_len == 6

    # A 12-token match (bucket 2, prior=0.90) picks k=3; a 24-token match (bucket 3, prior=0.96) extends to max_drafts=5!
    prompt2 = list(range(100, 125))
    gen_batch2 = SimpleNamespace(
        tokens=[list(prompt2)],
        samplers=[lambda lp: mx.argmax(lp, axis=-1)],
        fallback_sampler=None,
        model=SimpleNamespace(),
    )
    state2 = SimpleNamespace(uid=1, depth=3)
    drafter.draft(
        [(gen_batch2, state2, _captured(12, seed=2), mx.array(list(range(100, 112))), None)]
    )
    assert called["count"] == 0
    assert state2.copy_drafts is True
    assert state2.drafts.tolist() == [112, 113, 114]

    prompt3 = list(range(200, 240))
    gen_batch3 = SimpleNamespace(
        tokens=[list(prompt3)],
        samplers=[lambda lp: mx.argmax(lp, axis=-1)],
        fallback_sampler=None,
        model=SimpleNamespace(),
    )
    state3 = SimpleNamespace(uid=2, depth=3)
    drafter.draft(
        [(gen_batch3, state3, _captured(24, seed=3), mx.array(list(range(200, 224))), None)]
    )
    assert called["count"] == 0
    assert state3.copy_drafts is True
    assert state3.drafts.tolist() == [224, 225, 226, 227, 228]


class _DeterministicTableTarget(nn.Module):
    """Deterministic target language model supporting batched verify & rollback."""

    def __init__(self, vocab: int, hidden: int, layers: list[int], script_fn):
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.layers = layers
        self.script_fn = script_fn
        self._omlx_mtp_batch_rollback = True
        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_chain = True
        self._omlx_mtp_depth = BLOCK - 1
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.model = SimpleNamespace(layers=[object()] * (max(layers) + 1), embed_tokens=self.embed_tokens)
        self.config = {"hidden_size": hidden, "vocab_size": vocab}
        mx.eval(self.embed_tokens.parameters(), self.lm_head.parameters())

    def __call__(self, inputs, cache=None, **kwargs):
        batch, length = inputs.shape
        capture_ids = kwargs.get("capture_layer_ids")
        # Each cache is a SimpleNamespace(history: list[list[int]], rollback_snap=None)
        if cache is None:
            cache = [SimpleNamespace(history=[[] for _ in range(batch)], rollback_snap=None)]
        toks_list = inputs.tolist()
        for b in range(batch):
            cache[0].rollback_snap = (
                [list(h) for h in cache[0].history] if b == 0 else cache[0].rollback_snap
            )
        # Snapshot before appending full verify window
        snap = [list(h) for h in cache[0].history]
        logits_rows = []
        for b in range(batch):
            row_logits = []
            for p in range(length):
                cache[0].history[b].append(int(toks_list[b][p]))
                next_tok = self.script_fn(cache[0].history[b])
                vec = mx.full((self.vocab,), -20.0, dtype=mx.float32)
                vec = vec.at[next_tok].add(40.0)
                row_logits.append(vec)
            logits_rows.append(mx.stack(row_logits, axis=0))
        logits = mx.stack(logits_rows, axis=0)
        captured = None
        if capture_ids is not None:
            captured = [
                mx.ones((batch, length, self.hidden), dtype=mx.float32) * float(idx + 1)
                for idx in range(len(capture_ids))
            ] + [mx.zeros((batch, length, self.hidden), dtype=mx.float32)]
        gdn_states = (snap, toks_list)
        return SimpleNamespace(
            logits=logits,
            hidden_states=captured if captured is not None else mx.zeros((batch, length, self.hidden)),
            gdn_states=gdn_states,
        )

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        snap, toks_list = gdn_states
        acc_list = [accepted] * len(snap) if isinstance(accepted, int) else list(accepted)
        caches[0].history = [
            list(snap[b]) + [int(toks_list[b][j]) for j in range(acc_list[b] + 1)]
            for b in range(len(snap))
        ]


class _FakeCache:
    def __init__(self, history):
        self.history = [list(row) for row in history]
        self.rollback_snap = None

    def extract(self, idx):
        return _FakeCache([list(self.history[idx])])

    @classmethod
    def merge(cls, caches):
        return cls([row for cache in caches for row in cache.history])


class _FakeBatch:
    class Response:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def __init__(self, model, prompts, max_tokens=24):
        self.model = model
        self.uids = list(range(len(prompts)))
        self.tokens = [list(p) for p in prompts]
        self._num_tokens = [0] * len(prompts)
        self.max_tokens = [max_tokens] * len(prompts)
        self.samplers = [lambda lp: mx.argmax(lp, axis=-1) for _ in prompts]
        self.fallback_sampler = None
        self.logits_processors = [[] for _ in prompts]
        self.stop_sequences = [[] for _ in prompts]
        self.prompt_cache = [_FakeCache([list(p) for p in prompts])]
        self._matchers = [SimpleNamespace(advance=lambda _t: False) for _ in prompts]
        self._token_context = [None for _ in prompts]
        self._next_tokens = None
        self._next_logprobs = None

    def extract_cache(self, idx):
        return [_FakeCache([list(self.prompt_cache[0].history[idx])])]

    def filter(self, keep):
        self.uids = [self.uids[i] for i in keep]
        self.tokens = [self.tokens[i] for i in keep]
        self._num_tokens = [self._num_tokens[i] for i in keep]
        self.max_tokens = [self.max_tokens[i] for i in keep]
        self.samplers = [self.samplers[i] for i in keep]
        self.logits_processors = [self.logits_processors[i] for i in keep]
        self.stop_sequences = [self.stop_sequences[i] for i in keep]
        self._matchers = [self._matchers[i] for i in keep]
        self._token_context = [self._token_context[i] for i in keep]
        self.prompt_cache[0].history = [self.prompt_cache[0].history[i] for i in keep]


def _run_singleton_decode(prompt, max_tokens, script_fn, *, min_conf=None, conf_mode=None, suffix_lookup=None):
    target = _DeterministicTableTarget(VOCAB, HIDDEN, TARGET_LAYER_IDS, script_fn)
    drafter = _tiny_drafter(seed=9)
    drafter.min_conf = resolve_min_conf(min_conf)
    drafter.conf_mode = resolve_conf_mode(conf_mode)
    if suffix_lookup:
        drafter.suffix_lookup_enabled = True
        drafter.suffix_lookup = SuffixLookupManager(min_match=3, max_match=32, max_drafts=5)
    target._omlx_drafter = drafter

    gen = _FakeBatch(target, [prompt], max_tokens=max_tokens)
    # Seed initial main_tok like BatchGenerator.__init__
    first_tok = script_fn(prompt)
    gen._next_tokens = mx.array([first_tok], dtype=mx.uint32)
    lp0 = mx.full((VOCAB,), -20.0, dtype=mx.float32)
    gen._next_logprobs = [lp0.at[first_tok].add(40.0)]

    bg._post_init_mtp(gen)
    state = gen._omlx_mtp_state
    emitted = []
    last_history = None
    while len(emitted) < max_tokens:
        if not state.queue:
            bg._run_verify_cycle_chain(gen, state)
        tok, lp, _src = state.queue.popleft()
        last_history = list(gen.prompt_cache[0].history[0])
        resps = bg._emit_response(gen, tok, lp, state.stats)
        emitted.append(resps[0].token)
    assert last_history == list(prompt) + emitted[:-1]
    assert gen.prompt_cache[0].history == []
    return emitted, state.stats


def test_greedy_parity_singleton_conf_and_suffix_lookup():
    # Prompt contains repeated code-like pattern [10..25] followed by trigger [10, 11, 12]
    prompt = [5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 10, 11, 12]

    def script_fn(history):
        # Predict continuation if suffix matches earlier occurrence, else deterministic hash
        if len(history) >= 3:
            tail = history[-3:]
            for i in range(len(history) - 4, -1, -1):
                if i >= 2 and history[i - 2 : i + 1] == tail:
                    return history[i + 1]
        return (sum(history[-4:]) * 7 + len(history)) % (VOCAB - 2)

    expected = list(prompt)
    for _ in range(20):
        expected.append(script_fn(expected))
    expected_out = expected[len(prompt) :]

    out_base, _ = _run_singleton_decode(prompt, 20, script_fn)
    out_conf_step, _ = _run_singleton_decode(
        prompt, 20, script_fn, min_conf=0.5, conf_mode="per_step"
    )
    out_conf_cum, _ = _run_singleton_decode(
        prompt, 20, script_fn, min_conf=0.7, conf_mode="cumulative"
    )
    out_lookup, stats_lookup = _run_singleton_decode(
        prompt, 20, script_fn, min_conf=0.5, suffix_lookup=True
    )

    assert out_base == expected_out
    assert out_conf_step == expected_out
    assert out_conf_cum == expected_out
    assert out_lookup == expected_out
    assert stats_lookup.copy_cycles >= 1
    assert stats_lookup.copy_accepted >= 1


def test_greedy_parity_batched_c4_conf_and_lookup(monkeypatch):
    def script_fn(history):
        if len(history) >= 3:
            tail = history[-3:]
            for i in range(len(history) - 4, -1, -1):
                if i >= 2 and history[i - 2 : i + 1] == tail:
                    return history[i + 1]
        return (sum(history[-3:]) * 11 + len(history)) % (VOCAB - 2)

    prompts = [
        [1, 2, 10, 11, 12, 13, 14, 15, 10, 11, 12],
        [4, 5, 6, 7, 8, 9, 10],
        [20, 21, 22, 23, 24, 25, 20, 21, 22],
        [30, 31, 32, 33, 34],
    ]
    max_tokens = 12
    expected = []
    for p in prompts:
        seq = list(p)
        for _ in range(max_tokens):
            seq.append(script_fn(seq))
        expected.append(seq[len(p) :])

    monkeypatch.setattr(fused_batch, "_supports_batch_rollback", lambda _c: True)

    for fixed_depth in (False, True):
        target = _DeterministicTableTarget(VOCAB, HIDDEN, TARGET_LAYER_IDS, script_fn)
        target._omlx_mtp_depth_fixed = fixed_depth
        drafter = _tiny_drafter(seed=11)
        drafter.min_conf = 0.5
        drafter.conf_mode = "per_step"
        drafter.suffix_lookup_enabled = True
        drafter.suffix_lookup = SuffixLookupManager(min_match=3, max_match=32, max_drafts=4)
        target._omlx_drafter = drafter

        batch = _FakeBatch(target, prompts, max_tokens=max_tokens)
        batch_state = bg._MtpBatchState()
        init_caches = {}
        for idx, p in enumerate(prompts):
            row = bg._make_row_batch(batch, idx)
            t0 = script_fn(p)
            row._next_tokens = mx.array([t0], dtype=mx.uint32)
            lp0 = mx.full((VOCAB,), -20.0, dtype=mx.float32).at[t0].add(40.0)
            row._next_logprobs = [lp0]
            drafter.seed(batch.uids[idx], _captured(3, seed=idx + 1))
            bg._post_init_mtp(row)
            batch_state.states[batch.uids[idx]] = row._omlx_mtp_state
            init_caches[idx] = row.prompt_cache
        bg._replace_cache_rows(batch, init_caches)
        batch._omlx_mtp_batch_state = batch_state

        emitted = {uid: [] for uid in range(len(prompts))}
        while batch.uids:
            ready_uids = [u for u in batch.uids if batch_state.states[u].queue]
            if ready_uids:
                per_row = {}
                for u in batch.uids:
                    st = batch_state.states[u]
                    per_row[u] = list(st.queue)
                    st.queue.clear()
                for resp in bg._emit_ragged_responses(batch, batch_state, per_row):
                    emitted[resp.uid].append(resp.token)
                continue
            for resp in bg._mtp_batch_next(batch, batch_state):
                emitted[resp.uid].append(resp.token)

        for idx in range(len(prompts)):
            assert emitted[idx] == expected[idx]


def test_dflash_v1_no_selector_confidence_truncation():
    """DFlash v1 (without CandidateSelector) also supports min_conf truncation."""
    from mlx_vlm.speculative.drafters.qwen3_dflash.config import (
        DFlashConfig as V1DFlashConfig,
    )
    from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

    cfg = V1DFlashConfig.from_dict(
        {
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "dflash_config": {
                "mask_token_id": VOCAB - 1,
                "target_layer_ids": TARGET_LAYER_IDS,
                "num_target_layers": 6,
            },
        }
    )
    mx.random.seed(7)
    model = DFlashDraftModel(cfg)
    model.bind(_tiny_target())
    drafter = DFlashDrafter(model, block_size=BLOCK, source_path="v1", min_conf=0.5)
    assert drafter.kind == "dflash"

    def fake_logits(h, _vocab=VOCAB):
        b, p, _ = h.shape
        pos0 = ((mx.arange(_vocab) == 11).astype(mx.float32) * 8.0)[None, None, :]
        pos1 = ((mx.arange(_vocab) == 13).astype(mx.float32) * 8.0)[None, None, :]
        rest = mx.zeros((b, max(0, p - 2), _vocab), dtype=mx.float32)
        return mx.concatenate([pos0, pos1, rest], axis=1)[:, :p, :]

    model._logits = fake_logits
    state = SimpleNamespace(uid=0)
    drafter.draft([(None, state, _captured(3, seed=4), mx.array([5], dtype=mx.uint32), None)])
    assert state.drafts.tolist() == [11, 13]


def test_looped_qwen4_exp_rollback_with_truncated_and_lookup_blocks(tmp_path):
    """72L-style Looped Qwen4-Exp (T=1/2/3) rolls back cleanly on truncated & lookup drafts."""
    from tests.test_mlx_vlm_qwen4_exp_compat import _attach_test_loop, _loop_language_model

    language = _loop_language_model(head_dim=64)
    _attach_test_loop(language, tmp_path, omega=0.0)
    drafter = _tiny_drafter(seed=2)
    drafter.min_conf = 0.5
    drafter.suffix_lookup_enabled = True
    drafter.suffix_lookup = SuffixLookupManager(min_match=3, max_match=32, max_drafts=5)
    language._omlx_drafter = drafter

    for passes in (1, 2, 3):
        # Reference plain token-by-token forward for 6 tokens at loop_passes=T.
        prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        ref_caches = language.make_cache()
        ref_out = language(prompt, cache=ref_caches, loop_passes=passes)
        mx.eval(ref_out.logits)
        toks_ref = [int(mx.argmax(ref_out.logits[0, -1]).item())]
        for _ in range(5):
            step = language(
                mx.array([[toks_ref[-1]]], dtype=mx.int32),
                cache=ref_caches,
                loop_passes=passes,
            )
            mx.eval(step.logits)
            toks_ref.append(int(mx.argmax(step.logits[0, -1]).item()))

        # Speculative forward with truncated block (k=2 -> 3 rows) + partial accept + rollback,
        # followed by lookup block (k=5 -> 6 rows) + rollback for T=1/2/3.
        spec_caches = language.make_cache()
        p_out = language(prompt, cache=spec_caches, loop_passes=passes)
        mx.eval(p_out.logits)
        t0 = int(mx.argmax(p_out.logits[0, -1]).item())
        assert t0 == toks_ref[0]

        # Cycle 1: 2 drafts (truncated DFlash block), where draft[0] matches and draft[1] mismatches.
        verify1 = mx.array([[t0, toks_ref[1], (toks_ref[2] + 1) % 32]], dtype=mx.int32)
        v1_out = language(
            verify1,
            cache=spec_caches,
            return_hidden=True,
            capture_layer_ids=[0, 1],
            loop_passes=passes,
        )
        mx.eval(v1_out.logits)
        assert int(mx.argmax(v1_out.logits[0, 0]).item()) == toks_ref[1]
        assert int(mx.argmax(v1_out.logits[0, 1]).item()) == toks_ref[2]
        language.rollback_speculative_cache(spec_caches, v1_out.gdn_states, 1, 3)

        # Cycle 2: 5-token lookup block starting at toks_ref[2], accepting 3 drafts.
        verify2 = mx.array(
            [[toks_ref[2], toks_ref[3], toks_ref[4], toks_ref[5], 0, 0]],
            dtype=mx.int32,
        )
        v2_out = language(
            verify2,
            cache=spec_caches,
            return_hidden=True,
            capture_layer_ids=[0, 1],
            loop_passes=passes,
        )
        mx.eval(v2_out.logits)
        assert int(mx.argmax(v2_out.logits[0, 0]).item()) == toks_ref[3]
        assert int(mx.argmax(v2_out.logits[0, 1]).item()) == toks_ref[4]
        assert int(mx.argmax(v2_out.logits[0, 2]).item()) == toks_ref[5]
        language.rollback_speculative_cache(spec_caches, v2_out.gdn_states, 3, 6)

        # Verify cache state after rollback: spec_caches now holds prompt + toks_ref[0..5],
        # matching ref_caches after feeding toks_ref[5].
        next_ref = language(
            mx.array([[toks_ref[5]]], dtype=mx.int32),
            cache=ref_caches,
            loop_passes=passes,
        )
        mx.eval(next_ref.logits)
        tok6_ref = int(mx.argmax(next_ref.logits[0, -1]).item())
        assert int(mx.argmax(v2_out.logits[0, 3]).item()) == tok6_ref

        next_spec = language(
            mx.array([[tok6_ref]], dtype=mx.int32),
            cache=spec_caches,
            loop_passes=passes,
        )
        next_ref2 = language(
            mx.array([[tok6_ref]], dtype=mx.int32),
            cache=ref_caches,
            loop_passes=passes,
        )
        mx.eval(next_spec.logits, next_ref2.logits)
        assert int(mx.argmax(next_spec.logits[0, -1]).item()) == int(
            mx.argmax(next_ref2.logits[0, -1]).item()
        )
