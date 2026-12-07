# SPDX-License-Identifier: Apache-2.0
"""DFlash2 draft-vocabulary subsetting and dynamic per-request context rows.

Inspired by Basalt's ``draft_vocab`` design (MIT): instead of multiplying the
drafter's hidden states against the full 248,320-row ``lm_head``, score the
static base subset (40,282 high-frequency tokens from ``qwen4-mtp.txt``) plus
up to 1,024 per-request/cohort dynamic context tokens (the latest 768 prompt
tokens plus conversation and anchor tokens missing from the base list).
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

ENV_DRAFT_VOCAB = "OMLX_DFLASH_DRAFT_VOCAB"
DEFAULT_QWEN4_VOCAB_PATH = Path(__file__).resolve().parent / "data" / "qwen4-mtp.txt"
DEFAULT_PROMPT_TAIL_TOKENS = 768
DEFAULT_MAX_DYNAMIC_TOKENS = 1024

_QWEN4_MODEL_TYPES = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}
)
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on", "auto"})


def is_qwen4_model_type(model_type: str | None) -> bool:
    """Return True for Qwen4-MoE / Qwen4-Exp target model types."""
    norm = str(model_type or "").strip().lower().replace("-", "_")
    return norm in _QWEN4_MODEL_TYPES or norm.startswith("qwen4")


def resolve_draft_vocab_path(
    setting: str | bool | None = None,
    *,
    model_type: str | None = None,
) -> Path | None:
    """Resolve the draft-vocabulary path from env override or ModelSettings.

    Default is off (returns ``None``) until explicitly opted in via
    ``OMLX_DFLASH_DRAFT_VOCAB`` (``1``/``0``/path) or ``dflash_draft_vocab``.
    Non-Qwen4 targets fall back to ``None`` for auto/boolean opt-in; an
    explicit file path must exist and be a regular file.
    """
    raw_env = os.environ.get(ENV_DRAFT_VOCAB)
    raw: str | bool | None = (
        raw_env.strip() if raw_env is not None and raw_env.strip() != "" else setting
    )
    if raw is None or raw is False:
        return None
    if raw is True:
        low = "1"
    else:
        text = str(raw).strip()
        if not text:
            return None
        low = text.lower()
        if low in _FALSE_STRINGS:
            return None
        if low not in _TRUE_STRINGS:
            path = Path(text).expanduser()
            if not path.is_file():
                logger.warning(
                    "DFlash draft_vocab file not found (%s); falling back to full lm_head",
                    path,
                )
                return None
            return path
    if not is_qwen4_model_type(model_type):
        logger.debug(
            "DFlash draft_vocab auto-opt-in skipped for non-Qwen4 model_type=%r",
            model_type,
        )
        return None
    if not DEFAULT_QWEN4_VOCAB_PATH.is_file():
        logger.warning(
            "Bundled DFlash draft_vocab missing (%s); falling back to full lm_head",
            DEFAULT_QWEN4_VOCAB_PATH,
        )
        return None
    return DEFAULT_QWEN4_VOCAB_PATH


def parse_draft_vocab_file(
    path: Path,
    *,
    max_vocab: int | None = None,
    base_tier_only: bool = True,
) -> tuple[int, ...]:
    """Parse token IDs from a Basalt-format draft-vocab text file.

    Basalt's ``qwen4-mtp.txt`` stores two sorted tiers separated by the first
    non-increasing ID (base tier first, then added tier). With
    ``base_tier_only=True``, parsing stops at that tier boundary.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Failed to read DFlash draft_vocab %s: %s", path, exc)
        return ()

    base_ids: list[int] = []
    seen: set[int] = set()
    prev = -1
    stop = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for tok in stripped.split():
            try:
                tid = int(tok)
            except ValueError:
                continue
            if base_tier_only and tid <= prev and base_ids:
                stop = True
                break
            prev = tid
            if tid < 0 or (max_vocab is not None and tid >= max_vocab):
                continue
            if tid not in seen:
                seen.add(tid)
                base_ids.append(tid)
        if stop:
            break
    return tuple(base_ids)


class DynamicContextVocab:
    """Bounded LRU of non-base context and anchor token IDs for one request."""

    def __init__(
        self,
        base_set: frozenset[int],
        *,
        effective_vocab: int,
        prompt_tail_limit: int = DEFAULT_PROMPT_TAIL_TOKENS,
        max_dynamic: int = DEFAULT_MAX_DYNAMIC_TOKENS,
    ) -> None:
        self.base_set = base_set
        self.effective_vocab = int(effective_vocab)
        self.prompt_tail_limit = int(prompt_tail_limit)
        self.max_dynamic = int(max_dynamic)
        self._tokens: OrderedDict[int, None] = OrderedDict()
        self.seen_len = 0

    def _add_one(self, token_id: int) -> None:
        tid = int(token_id)
        if tid < 0 or tid >= self.effective_vocab or tid in self.base_set:
            return
        if tid in self._tokens:
            self._tokens.move_to_end(tid)
            return
        self._tokens[tid] = None
        if len(self._tokens) > self.max_dynamic:
            self._tokens.popitem(last=False)

    def seed_prompt(self, prompt_tokens: Sequence[int] | None) -> None:
        """Seed from the latest ``prompt_tail_limit`` prompt tokens."""
        if not prompt_tokens:
            return
        tail = (
            prompt_tokens[-self.prompt_tail_limit :]
            if len(prompt_tokens) > self.prompt_tail_limit
            else prompt_tokens
        )
        for tid in tail:
            self._add_one(tid)
        self.seen_len = max(self.seen_len, len(prompt_tokens))

    def update_from_history(self, tokens: Sequence[int] | None) -> None:
        """Incrementally record prompt tail or newly emitted tokens."""
        if not tokens:
            return
        if self.seen_len == 0:
            self.seed_prompt(tokens)
            return
        if len(tokens) > self.seen_len:
            for tid in tokens[self.seen_len :]:
                self._add_one(tid)
            self.seen_len = len(tokens)

    def add_tokens(self, tokens: Iterable[int] | None) -> None:
        """Add committed or anchor tokens (maintaining recency order)."""
        if tokens is None:
            return
        for tid in tokens:
            self._add_one(tid)

    def newest_first(self) -> tuple[int, ...]:
        """Return tracked dynamic token IDs from newest to oldest."""
        return tuple(reversed(self._tokens.keys()))

    def __len__(self) -> int:
        return len(self._tokens)


def union_dynamic_vocab(
    trackers: Sequence[DynamicContextVocab | None],
    *,
    max_dynamic: int = DEFAULT_MAX_DYNAMIC_TOKENS,
) -> tuple[int, ...]:
    """Build a bounded, sorted, deduplicated union across batch rows.

    Takes tokens round-robin from the newest end of each row so every active
    request keeps its anchors and most recent conversation/prompt tokens even
    when a multi-row cohort exceeds ``max_dynamic``.
    """
    active = [t.newest_first() for t in trackers if t is not None and len(t) > 0]
    if not active:
        return ()
    if len(active) == 1:
        return tuple(sorted(active[0][:max_dynamic]))

    selected: set[int] = set()
    max_len = max(len(seq) for seq in active)
    for pos in range(max_len):
        for seq in active:
            if pos < len(seq):
                selected.add(seq[pos])
                if len(selected) >= max_dynamic:
                    return tuple(sorted(selected))
    return tuple(sorted(selected))


@dataclass(frozen=True)
class _HeadAdapter:
    """Normalized descriptor for slicing and running a target ``lm_head``."""

    kind: str  # "dense" | "quantized"
    full_vocab: int
    source: Any
    bias: mx.array | None
    group_size: int = 0
    bits: int = 0
    mode: str = "affine"
    weight: mx.array | None = None
    scales: mx.array | None = None
    biases: mx.array | None = None
    quantized_rows_fn: Any = None


def _inspect_lm_head(head: Any) -> _HeadAdapter | None:
    """Return a subsettable adapter for ``head``, or ``None`` if unsupported."""
    if head is None:
        return None
    # Bound ``embed_tokens.as_linear`` when word embeddings are tied.
    if callable(head) and getattr(head, "__name__", None) == "as_linear":
        owner = getattr(head, "__self__", None)
        if owner is None:
            return None
        head = owner

    # M5 PackedLinear (``omlx.patches.qwen35_packed_linear.PackedLinear``).
    if callable(getattr(head, "quantized_rows", None)):
        vocab = int(getattr(head, "output_dims", 0) or 0)
        bits = int(getattr(head, "bits", 0) or 0)
        group_size = int(getattr(head, "group_size", 0) or 0)
        mode = getattr(head, "mode", "affine")
        if vocab <= 0 or bits <= 0 or group_size <= 0 or mode not in ("affine", "mxfp4"):
            return None
        bias = head.get("bias") if hasattr(head, "get") else getattr(head, "bias", None)
        return _HeadAdapter(
            kind="quantized",
            full_vocab=vocab,
            source=head,
            bias=bias,
            group_size=group_size,
            bits=bits,
            mode=mode,
            quantized_rows_fn=head.quantized_rows,
        )

    # Standard MLX QuantizedLinear / QuantizedEmbedding.
    if isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding)) or (
        hasattr(head, "weight")
        and hasattr(head, "scales")
        and hasattr(head, "bits")
        and hasattr(head, "group_size")
        and not hasattr(head, "rotations")
    ):
        mode = getattr(head, "mode", "affine")
        if mode not in ("affine", "mxfp4"):
            return None
        weight = head["weight"] if isinstance(head, nn.Module) else head.weight
        scales = head["scales"] if isinstance(head, nn.Module) else head.scales
        biases = (
            head.get("biases")
            if hasattr(head, "get")
            else getattr(head, "biases", None)
        )
        bias = head.get("bias") if hasattr(head, "get") else getattr(head, "bias", None)
        if not isinstance(weight, mx.array) or not isinstance(scales, mx.array):
            return None
        return _HeadAdapter(
            kind="quantized",
            full_vocab=int(weight.shape[0]),
            source=head,
            bias=bias,
            group_size=int(head.group_size),
            bits=int(head.bits),
            mode=mode,
            weight=weight,
            scales=scales,
            biases=biases,
        )

    # Dense nn.Linear or nn.Embedding.
    if isinstance(head, (nn.Linear, nn.Embedding)):
        weight = head["weight"]
        bias = head.get("bias") if hasattr(head, "get") else None
        if not isinstance(weight, mx.array):
            return None
        return _HeadAdapter(
            kind="dense",
            full_vocab=int(weight.shape[0]),
            source=head,
            bias=bias,
            weight=weight,
        )

    return None


def _slice_adapter_rows(adapter: _HeadAdapter, ids: mx.array):
    """Gather weight (and quantization metadata / bias) for ``ids``."""
    bias = adapter.bias[ids] if adapter.bias is not None else None
    if adapter.kind == "dense":
        assert adapter.weight is not None
        return (adapter.weight[ids], bias)
    if adapter.quantized_rows_fn is not None:
        w, s, b = adapter.quantized_rows_fn(ids)
        return (w, s, b, bias)
    assert adapter.weight is not None and adapter.scales is not None
    w = adapter.weight[ids]
    s = adapter.scales[ids]
    b = adapter.biases[ids] if adapter.biases is not None else None
    return (w, s, b, bias)


def _eval_tuple(values: tuple) -> tuple:
    arrays = tuple(
        mx.contiguous(v) if isinstance(v, mx.array) else v for v in values
    )
    to_eval = [v for v in arrays if isinstance(v, mx.array)]
    if to_eval:
        mx.eval(*to_eval)
    return arrays


def _matmul_rows(adapter: _HeadAdapter, hidden: mx.array, rows: tuple) -> mx.array:
    if adapter.kind == "dense":
        weight, bias = rows
        out = hidden @ weight.T
        if bias is not None:
            out = out + bias
        return out
    w, s, b, bias = rows
    out = mx.quantized_matmul(
        hidden,
        w,
        scales=s,
        biases=b,
        transpose=True,
        group_size=adapter.group_size,
        bits=adapter.bits,
        mode=adapter.mode,
    )
    if bias is not None:
        out = out + bias
    return out


class DraftVocabHead:
    """Subsetted ``lm_head`` scoring static base rows + dynamic context rows."""

    def __init__(
        self,
        adapter: _HeadAdapter,
        base_ids: Sequence[int],
        *,
        effective_vocab: int,
        max_dynamic: int = DEFAULT_MAX_DYNAMIC_TOKENS,
        prompt_tail_limit: int = DEFAULT_PROMPT_TAIL_TOKENS,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float | None = None,
        apply_output_multiplier: bool = True,
        apply_softcap: bool = True,
    ) -> None:
        self._adapter = adapter
        self.full_vocab = adapter.full_vocab
        self.effective_vocab = int(effective_vocab)
        self.max_dynamic = int(max_dynamic)
        self.prompt_tail_limit = int(prompt_tail_limit)
        self.output_multiplier = float(output_multiplier)
        self.final_logit_softcapping = (
            float(final_logit_softcapping)
            if final_logit_softcapping is not None
            else None
        )
        self.apply_output_multiplier = bool(apply_output_multiplier)
        self.apply_softcap = bool(apply_softcap)

        self.base_ids = tuple(int(t) for t in base_ids)
        self.base_set = frozenset(self.base_ids)
        self.base_ids_arr = mx.array(self.base_ids, dtype=mx.int32)
        self._base_rows = _eval_tuple(_slice_adapter_rows(adapter, self.base_ids_arr))

        # Single-entry cache for the most recent dynamic token tuple so steady
        # decode steps skip weight slicing and index tensor allocation.
        self._cached_dyn_key: tuple[int, ...] | None = None
        self._cached_dyn_rows: tuple | None = None
        self._cached_vocab_ids: mx.array | None = None

    @classmethod
    def from_model(
        cls,
        model: Any,
        base_ids: Sequence[int],
        *,
        valid_vocab_size: int | None = None,
        max_dynamic: int = DEFAULT_MAX_DYNAMIC_TOKENS,
        prompt_tail_limit: int = DEFAULT_PROMPT_TAIL_TOKENS,
    ) -> DraftVocabHead | None:
        """Build a ``DraftVocabHead`` for ``model``, or ``None`` if incompatible."""
        adapter = _inspect_lm_head(getattr(model, "lm_head", None))
        if adapter is None:
            return None
        effective_vocab = adapter.full_vocab
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < effective_vocab:
            effective_vocab = int(valid_vocab_size)

        seen: set[int] = set()
        filtered: list[int] = []
        for tid in base_ids:
            itid = int(tid)
            if 0 <= itid < effective_vocab and itid not in seen:
                seen.add(itid)
                filtered.append(itid)
        if not filtered or len(filtered) >= effective_vocab:
            return None

        config = getattr(model, "config", None)
        mro_names = {c.__name__ for c in type(model).__mro__}
        apply_mult = hasattr(model, "candidate_selector") or (
            "DFlash2DraftModel" in mro_names
        )
        apply_softcap = not (
            "LagunaDFlashDraftModel" in mro_names
            or "MuseGlimmerAssistantDraftModel" in mro_names
        )
        output_mult = float(getattr(config, "output_multiplier", 1.0) or 1.0)
        softcap = getattr(config, "final_logit_softcapping", None)
        return cls(
            adapter,
            filtered,
            effective_vocab=effective_vocab,
            max_dynamic=max_dynamic,
            prompt_tail_limit=prompt_tail_limit,
            output_multiplier=output_mult,
            final_logit_softcapping=softcap,
            apply_output_multiplier=apply_mult,
            apply_softcap=apply_softcap,
        )

    @classmethod
    def from_path(
        cls,
        model: Any,
        path: Path,
        *,
        valid_vocab_size: int | None = None,
        max_dynamic: int = DEFAULT_MAX_DYNAMIC_TOKENS,
        prompt_tail_limit: int = DEFAULT_PROMPT_TAIL_TOKENS,
    ) -> DraftVocabHead | None:
        """Load ``path`` and build a ``DraftVocabHead`` for ``model``, or ``None``."""
        adapter = _inspect_lm_head(getattr(model, "lm_head", None))
        if adapter is None:
            return None
        effective_vocab = adapter.full_vocab
        if valid_vocab_size is not None and 0 < int(valid_vocab_size) < effective_vocab:
            effective_vocab = int(valid_vocab_size)
        base_ids = parse_draft_vocab_file(path, max_vocab=effective_vocab)
        if not base_ids:
            logger.warning(
                "DFlash draft_vocab %s yielded no valid ids; falling back to full lm_head",
                path,
            )
            return None
        return cls.from_model(
            model,
            base_ids,
            valid_vocab_size=valid_vocab_size,
            max_dynamic=max_dynamic,
            prompt_tail_limit=prompt_tail_limit,
        )

    def new_tracker(self) -> DynamicContextVocab:
        return DynamicContextVocab(
            self.base_set,
            effective_vocab=self.effective_vocab,
            prompt_tail_limit=self.prompt_tail_limit,
            max_dynamic=self.max_dynamic,
        )

    def union_rows(
        self, trackers: Sequence[DynamicContextVocab | None]
    ) -> tuple[int, ...]:
        return union_dynamic_vocab(trackers, max_dynamic=self.max_dynamic)

    def _get_dynamic(self, dyn_tuple: tuple[int, ...]) -> tuple[tuple, mx.array]:
        if self._cached_dyn_key == dyn_tuple and self._cached_dyn_rows is not None:
            assert self._cached_vocab_ids is not None
            return self._cached_dyn_rows, self._cached_vocab_ids
        dyn_arr = mx.array(dyn_tuple, dtype=mx.int32)
        dyn_rows = _slice_adapter_rows(self._adapter, dyn_arr)
        vocab_ids = mx.concatenate([self.base_ids_arr, dyn_arr], axis=0)
        self._cached_dyn_key = dyn_tuple
        self._cached_dyn_rows = dyn_rows
        self._cached_vocab_ids = vocab_ids
        return dyn_rows, vocab_ids

    def logits(
        self,
        hidden: mx.array,
        dyn_ids: tuple[int, ...] = (),
        *,
        post_softcap: float | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute ``(sub_logits, vocab_ids)`` for ``hidden``."""
        base_out = _matmul_rows(self._adapter, hidden, self._base_rows)
        if not dyn_ids:
            out = base_out
            vocab_ids = self.base_ids_arr
        else:
            dyn_rows, vocab_ids = self._get_dynamic(dyn_ids)
            dyn_out = _matmul_rows(self._adapter, hidden, dyn_rows)
            out = mx.concatenate([base_out, dyn_out], axis=-1)

        if self.apply_output_multiplier and self.output_multiplier != 1.0:
            out = out * self.output_multiplier
        if (
            not post_softcap
            and self.apply_softcap
            and self.final_logit_softcapping is not None
        ):
            cap = self.final_logit_softcapping
            out = mx.tanh(out / cap) * cap
        return out, vocab_ids


def scatter_dense_logprobs(
    sub_lp: mx.array, vocab_ids: mx.array, full_vocab: int
) -> mx.array:
    """Scatter 1D subset log-probabilities into a ``(full_vocab,)`` dense row."""
    flat = sub_lp.reshape(-1).astype(mx.float32)
    dense = mx.full((int(full_vocab),), -float("inf"), dtype=mx.float32)
    return mx.put_along_axis(dense, vocab_ids, flat, axis=-1)


def apply_markov_step_logits(
    markov: Any,
    sub_base_logits: mx.array,
    prev_full_tokens: mx.array,
    vocab_ids: mx.array,
    full_vocab: int,
) -> mx.array:
    """Apply a Markov head correction over the subset ``vocab_ids``."""
    w2 = getattr(markov, "markov_w2", None)
    if w2 is not None and callable(getattr(markov, "get_prev_embeddings", None)):
        prev_emb = markov.get_prev_embeddings(prev_full_tokens)
        adapter = _inspect_lm_head(w2)
        if adapter is not None:
            rows = _slice_adapter_rows(adapter, vocab_ids)
            return sub_base_logits + _matmul_rows(adapter, prev_emb, rows)

    fold_w = getattr(markov, "_fold_weight", None)
    fold_b = getattr(markov, "_fold_bias", None)
    if (
        isinstance(fold_w, mx.array)
        and isinstance(fold_b, mx.array)
        and hasattr(markov, "_state")
        and hasattr(markov, "rnn_proj")
    ):
        state = markov._state
        dtype = state.dtype
        inputs = mx.concatenate(
            [
                state,
                markov.markov_w1(prev_full_tokens.reshape(-1)).astype(dtype),
                markov._hidden[:, markov._step].astype(dtype),
                markov._rows_f.astype(dtype),
            ],
            axis=-1,
        )
        proj = markov.rnn_proj(inputs).astype(mx.float32)
        r = markov.rank
        gate = mx.sigmoid(proj[:, :r]).astype(dtype)
        blend = ((1.0 - gate) * mx.tanh(proj[:, r : 2 * r]).astype(dtype)).astype(dtype)
        markov._state = (gate * state).astype(dtype) + blend
        latent = mx.tanh(proj[:, 2 * r :]).astype(dtype)
        bias = latent @ fold_w[vocab_ids].T + fold_b[vocab_ids]
        markov._step += 1
        logits = sub_base_logits.astype(mx.float32) + bias.astype(mx.float32)
        softcap = getattr(markov, "_softcap", None)
        if softcap:
            logits = mx.tanh(logits / softcap) * softcap
        vocab_bias = getattr(markov, "_vocab_bias", None)
        if vocab_bias is not None:
            logits = logits + vocab_bias[vocab_ids]
        return logits

    # Generic fallback: scatter subset logits into full vocab, apply, then slice.
    batch = int(sub_base_logits.shape[0])
    full_base = mx.full((batch, int(full_vocab)), -float("inf"), dtype=sub_base_logits.dtype)
    idx = mx.broadcast_to(vocab_ids[None, :], (batch, int(vocab_ids.shape[0])))
    full_base = mx.put_along_axis(full_base, idx, sub_base_logits, axis=-1)
    step_full = markov.apply_step_logits(full_base, prev_full_tokens)
    return step_full[:, vocab_ids]


__all__ = [
    "DEFAULT_MAX_DYNAMIC_TOKENS",
    "DEFAULT_PROMPT_TAIL_TOKENS",
    "DEFAULT_QWEN4_VOCAB_PATH",
    "DraftVocabHead",
    "DynamicContextVocab",
    "ENV_DRAFT_VOCAB",
    "apply_markov_step_logits",
    "is_qwen4_model_type",
    "parse_draft_vocab_file",
    "resolve_draft_vocab_path",
    "scatter_dense_logprobs",
    "union_dynamic_vocab",
]
