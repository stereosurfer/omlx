# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Route B (soft close + n-gram loop detect) & Route C (thinking-only presence penalty)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from omlx.adapter.output_parser import OutputParserFactory
from omlx.api.thinking import (
    ThinkingBudgetProcessor,
    ThinkingPresencePenaltyProcessor,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler
from omlx.speculative.processing_sampler import supports_vlm_mtp_processing

THINK_START = 41
THINK_END = 42
LEAD = 99
SOFT_IDS = [501, 502, 503]


def _make_logits(vocab_size: int = 600):
    return mx.zeros((1, vocab_size))


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
class TestRouteBSoftCloseAndLoopDetection:
    def test_soft_close_injects_prompt_then_respects_natural_end(self):
        # budget=100, soft_grace=10 -> soft trigger at thinking_tokens=90
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[THINK_END],
            budget=100,
            think_start_token_ids=[THINK_START],
            leading_token_ids=[LEAD],
            soft_prompt_token_ids=SOFT_IDS,
            soft_grace_tokens=10,
        )
        assert proc.inert_for(89)
        assert not proc.inert_for(90)

        toks = [1, 2, 3]
        # Prime prompt
        out = proc(toks, _make_logits())
        assert float(mx.max(out).item()) == 0.0
        # Advance up to soft trigger (tokens 2..89 generated in <think>)
        for step in range(88):
            toks.append(10 + (step % 20))
            out = proc(toks, _make_logits())
            assert float(mx.max(out).item()) == 0.0

        # Next call (90th thinking token) must force SOFT_IDS[0]
        toks.append(15)
        out = proc(toks, _make_logits())
        assert int(mx.argmax(out, axis=-1).item()) == SOFT_IDS[0]

        for expected in SOFT_IDS[1:]:
            toks.append(SOFT_IDS[SOFT_IDS.index(expected) - 1])
            out = proc(toks, _make_logits())
            assert int(mx.argmax(out, axis=-1).item()) == expected

        # After accepting last soft token, unmasked wrap-up starts inside <think>
        toks.append(SOFT_IDS[-1])
        out = proc(toks, _make_logits())
        assert float(mx.max(out).item()) == 0.0
        assert proc._in_thinking and proc._soft_injected

        # Natural </think> finishes cleanly
        toks.append(THINK_END)
        out = proc(toks, _make_logits())
        assert float(mx.max(out).item()) == 0.0
        assert proc._done and not proc._in_thinking

    def test_soft_close_falls_back_to_hard_close_at_budget(self):
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[THINK_END],
            budget=30,
            think_start_token_ids=[THINK_START],
            soft_prompt_token_ids=SOFT_IDS,
            soft_grace_tokens=5,
        )
        toks = [1, 2]
        proc(toks, _make_logits())
        forced_tokens = []
        for step in range(40):
            tok = int(mx.argmax(proc(toks, _make_logits()), axis=-1).item())
            if step == 0 or toks[-1] not in (0,):
                pass
            if proc._forcing or proc._forcing_soft:
                forced_tokens.append(tok)
                toks.append(tok)
            else:
                toks.append(20 + (step % 7))
            if proc._done:
                break
        assert proc._done
        assert THINK_END in toks
        assert all(sid in toks for sid in SOFT_IDS)
        # Hard close forced by budget <= 30 + close len
        assert proc._thinking_tokens <= 30

    def test_loop_detection_triggers_soft_close_early_and_ignores_whitespace(self):
        # 6-token phrase repeated 3 times with high budget
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[THINK_END],
            budget=5000,
            think_start_token_ids=[THINK_START],
            soft_prompt_token_ids=SOFT_IDS,
            soft_grace_tokens=64,
            loop_ngram_size=6,
            loop_max_repeats=3,
        )
        toks = [1, 2]
        proc(toks, _make_logits())  # step 1 (token count = 1)

        # Low-diversity whitespace repeat must NOT trigger loop
        for _ in range(25):
            toks.append(99)
            out = proc(toks, _make_logits())
            assert float(mx.max(out).item()) == 0.0
        assert not proc._loop_triggered

        # Distinct 6-token phrase repeated 3 times
        phrase = [101, 102, 103, 104, 105, 106]
        for _ in range(3):
            for tid in phrase:
                toks.append(tid)
                out = proc(toks, _make_logits())
        # Triggered once the 3rd repeat finishes -> next call injects soft prompt
        out = proc(toks, _make_logits())
        assert proc._loop_triggered
        assert int(mx.argmax(out, axis=-1).item()) == SOFT_IDS[0]

    def test_none_logits_in_advance_processors_is_safe(self):
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[THINK_END],
            budget=500,
            soft_prompt_token_ids=SOFT_IDS,
            loop_ngram_size=4,
            loop_max_repeats=3,
        )
        toks = [1, 2]
        assert proc(toks, None) is None
        for i in range(6):
            toks.append(50 + i)
            assert proc(toks, None) is None
        assert proc._thinking_tokens == 7

    def test_snapshot_restore_rewinds_soft_and_loop_state(self):
        proc = ThinkingBudgetProcessor(
            think_end_token_ids=[THINK_END],
            budget=100,
            soft_prompt_token_ids=SOFT_IDS,
            soft_grace_tokens=10,
            loop_ngram_size=4,
            loop_max_repeats=3,
        )
        assert supports_vlm_mtp_processing(proc)
        toks = [1]
        proc(toks, _make_logits())
        for i in range(4):
            toks.append(10 + i)
            proc(toks, _make_logits())
        snap = proc.snapshot_state()
        saved_count = proc._thinking_tokens
        saved_win = list(proc._loop_window)

        for i in range(6):
            toks.append(30 + i)
            proc(toks, _make_logits())
        assert proc._thinking_tokens > saved_count

        proc.restore_state(snap)
        assert proc._thinking_tokens == saved_count
        assert proc._loop_window == saved_win


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
class TestRouteCThinkingPresencePenalty:
    def test_penalizes_only_inside_think_and_respects_exclusions(self):
        proc = ThinkingPresencePenaltyProcessor(
            penalty=0.75,
            think_end_token_ids=[THINK_END],
            think_start_token_id=THINK_START,
            excluded_token_ids=[LEAD],
            start_in_thinking=True,
            leading_only=True,
        )
        assert supports_vlm_mtp_processing(proc)
        assert not proc.inert_for(4)

        toks = [1, 2]
        out = proc(toks, _make_logits(120))
        # No generated tokens yet -> logits untouched
        assert mx.all(out == 0).item()

        # Generate tokens 55 and LEAD (excluded newline) inside <think>
        toks.extend([55, LEAD])
        out = proc(toks, _make_logits(120))
        assert abs(float(out[0, 55].item()) + 0.75) < 1e-5
        assert float(out[0, LEAD].item()) == 0.0
        assert float(out[0, THINK_END].item()) == 0.0
        assert float(out[0, 77].item()) == 0.0

        # Emit </think> -> immediately becomes inert and leaves code logits untouched
        toks.append(THINK_END)
        out = proc(toks, _make_logits(120))
        assert proc._done and not proc._in_thinking
        assert proc.inert_for(64)
        assert mx.all(out == 0).item()

        # Re-emitting <think> text in code does NOT re-enable when leading_only=True
        toks.extend([THINK_START, 55])
        out = proc(toks, _make_logits(120))
        assert mx.all(out == 0).item()

    def test_snapshot_restore_rewinds_seen_set(self):
        proc = ThinkingPresencePenaltyProcessor(
            penalty=0.5,
            think_end_token_ids=[THINK_END],
            start_in_thinking=True,
        )
        toks = [1]
        proc(toks, _make_logits(100))
        toks.append(10)
        proc(toks, _make_logits(100))
        snap = proc.snapshot_state()

        toks.append(20)
        out = proc(toks, _make_logits(100))
        assert abs(float(out[0, 20].item()) + 0.5) < 1e-5

        proc.restore_state(snap)
        out2 = proc([1, 10], _make_logits(100))
        assert float(out2[0, 20].item()) == 0.0
        assert abs(float(out2[0, 10].item()) + 0.5) < 1e-5


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
def test_scheduler_wires_route_bc_processors_with_vlm_mtp_support():
    sched = Scheduler.__new__(Scheduler)
    sched._model_suppress_tokens = []
    sched._xtc_special_tokens = []
    sched._generation_config_eos = None
    tok = MagicMock()
    tok.name_or_path = "Qwen/Qwen4-35B-A3B"
    tok.think_start_id = THINK_START
    tok.think_end_id = THINK_END
    tok.eos_token_id = 2
    tok.eos_token_ids = [2]
    tok.eot_token = None
    tok.encode = MagicMock(
        side_effect=lambda s, **kw: [10, 11, 12] if "wrap up" in s else [99]
    )
    sched.tokenizer = tok
    sched._output_parser_factory = OutputParserFactory(
        kind="qwen",
        create_session=MagicMock(),
        thinking_start_text="<think>",
        thinking_end_text="</think>",
    )

    req = Request(
        request_id="r1",
        prompt="hi",
        sampling_params=SamplingParams(
            max_tokens=1024,
            thinking_budget=500,
            thinking_soft_close=True,
            thinking_soft_grace_tokens=64,
            thinking_loop_ngram_size=16,
            thinking_presence_penalty=0.6,
        ),
    )
    req.needs_think_prefix = True
    _, procs = sched._build_sampler_and_processors(req.sampling_params, req)
    assert len(procs) == 2
    assert isinstance(procs[0], ThinkingPresencePenaltyProcessor)
    assert isinstance(procs[1], ThinkingBudgetProcessor)
    assert all(supports_vlm_mtp_processing(p) for p in procs)
    assert procs[1]._soft_prompt_ids == [10, 11, 12]
    assert procs[1]._loop_ngram_size == 16


@pytest.mark.skipif(not HAS_MLX, reason="mlx not available")
def test_sampling_params_thinking_controls_default_off():
    sp = SamplingParams(max_tokens=1024)
    assert sp.thinking_budget is None
    assert sp.thinking_soft_close is False
    assert sp.thinking_soft_prompt is None
    assert sp.thinking_soft_grace_tokens is None
    assert sp.thinking_loop_ngram_size == 0
    assert sp.thinking_presence_penalty == 0.0

    sched = Scheduler.__new__(Scheduler)
    sched._model_suppress_tokens = []
    sched._xtc_special_tokens = []
    sched._generation_config_eos = None
    tok = MagicMock()
    tok.name_or_path = "Qwen/Qwen4-35B-A3B"
    tok.think_start_id = THINK_START
    tok.think_end_id = THINK_END
    tok.eos_token_id = 2
    tok.eos_token_ids = [2]
    tok.eot_token = None
    sched.tokenizer = tok
    sched._output_parser_factory = OutputParserFactory(
        kind="qwen",
        create_session=MagicMock(),
        thinking_start_text="<think>",
        thinking_end_text="</think>",
    )

    req = Request(request_id="r_default_off", prompt="hi", sampling_params=sp)
    req.needs_think_prefix = True
    _, procs = sched._build_sampler_and_processors(req.sampling_params, req)
    assert procs == []


def test_server_thinking_control_kwargs_resolution(monkeypatch):
    from types import SimpleNamespace

    from omlx import server
    from omlx.api.anthropic_models import MessagesRequest
    from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
    from omlx.api.responses_models import ResponsesRequest
    from omlx.model_profiles import UNIVERSAL_PROFILE_FIELDS
    from omlx.model_settings import ModelSettings

    for key in (
        "thinking_soft_close",
        "thinking_soft_prompt",
        "thinking_soft_grace_tokens",
        "thinking_loop_ngram_size",
        "thinking_loop_max_repeats",
        "thinking_presence_penalty",
    ):
        assert key in UNIVERSAL_PROFILE_FIELDS

    for req_obj in (
        ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}]),
        CompletionRequest(model="m", prompt="hi"),
        MessagesRequest(
            model="m",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
        ),
        ResponsesRequest(model="m", input="hi"),
    ):
        assert getattr(req_obj, "thinking_soft_close") is None

    monkeypatch.setattr(server, "get_model_settings_for_request", lambda _m: None)
    assert server._thinking_control_kwargs(SimpleNamespace(), "m") == {}

    ms = ModelSettings(
        thinking_soft_close=True,
        thinking_soft_grace_tokens=384,
        thinking_presence_penalty=0.15,
    )
    monkeypatch.setattr(server, "get_model_settings_for_request", lambda _m: ms)
    resolved = server._thinking_control_kwargs(SimpleNamespace(), "m")
    assert resolved == {
        "thinking_soft_close": True,
        "thinking_soft_grace_tokens": 384,
        "thinking_presence_penalty": 0.15,
    }

    req_override = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        thinking_soft_close=False,
        thinking_soft_grace_tokens=128,
        thinking_loop_ngram_size=24,
        thinking_loop_max_repeats=4,
        thinking_presence_penalty=0.0,
    )
    resolved_override = server._thinking_control_kwargs(req_override, "m")
    assert resolved_override == {
        "thinking_soft_grace_tokens": 128,
        "thinking_loop_ngram_size": 24,
        "thinking_loop_max_repeats": 4,
    }


def test_exposed_profile_forwards_thinking_controls_and_loop_passes(tmp_path):
    from omlx.model_settings import ModelSettings, ModelSettingsManager

    mgr = ModelSettingsManager(tmp_path)
    model_id = "Qwen4-35B-A3B-Uncensored-oQ4e-loop72"
    mgr.set_settings(model_id, ModelSettings())
    mgr.save_profile(
        model_id,
        "q4-fast",
        "Q4 Fast",
        "Test profile",
        {
            "thinking_soft_close": True,
            "thinking_soft_grace_tokens": 384,
            "thinking_presence_penalty": 0.15,
            "loop_passes": 1,
            "loop_non_thinking_passes": 1,
        },
        expose_as_model=True,
        api_name="q4-fast",
    )

    resolved = mgr.get_settings_for_request(f"{model_id}:q4-fast")
    assert resolved.thinking_soft_close is True
    assert resolved.thinking_soft_grace_tokens == 384
    assert resolved.thinking_presence_penalty == 0.15
    assert resolved.loop_passes == 1
    assert resolved.loop_non_thinking_passes == 1


def test_grammar_reasoning_parser_recognizes_qwen4_model_types():
    from types import SimpleNamespace

    from omlx import server

    assert server._grammar_reasoning_parser(SimpleNamespace(model_type="qwen4_moe"), None) == "qwen4"
    assert server._grammar_reasoning_parser(SimpleNamespace(model_type="qwen4_exp"), None) == "qwen4"
