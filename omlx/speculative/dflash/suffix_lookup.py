# SPDX-License-Identifier: Apache-2.0
"""Adaptive-cost context prompt lookup (suffix drafter) for DFlash/DFlash2.

Inspired by Strata's ``SuffixDrafter`` + ``DraftPolicy`` (MIT):
1. Maintain a per-request 3-gram suffix index over prompt + committed tokens
   (``SuffixIndex``), supporting matches from ``min_match=3`` up to
   ``max_match=64`` tokens.
2. Gate every lookup proposal with an online acceptance + cycle-cost model
   (``AdaptiveLookupGate``): tracks geometric acceptance rate ``q`` across
   4 match-length buckets and measured verify-window costs across 3 context
   buckets, only triggering lookup when expected committed tokens/ms beats
   DFlash2's baseline by ``margin`` (and auto-disabling on prose / low hit
   rate).
3. Only changes proposed draft tokens/counts — target verify logits, greedy
   acceptance, and Leviathan/Chen stochastic acceptance stay 100% invariant.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_KEY_BITS = 20
_KEY_MASK = (1 << _KEY_BITS) - 1
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Strata DraftPolicy prior window cost shape relative to 1-token forward.
_SHAPE: tuple[float, ...] = (
    0.0,
    1.0,
    1.35,
    1.7,
    2.05,
    2.45,
    2.85,
    3.25,
    3.6,
    4.0,
    4.4,
    4.8,
    5.2,
    5.6,
    6.0,
    6.4,
    6.8,
)


def resolve_suffix_lookup_enabled(explicit: bool | None = None) -> bool:
    """Resolve opt-in flag for DFlash adaptive suffix lookup."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("OMLX_DFLASH_SUFFIX_LOOKUP", "").strip().lower()
    return raw in _TRUTHY


def resolve_suffix_min_match(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(3, int(explicit))
    raw = os.environ.get("OMLX_DFLASH_SUFFIX_MIN_MATCH", "").strip()
    if raw:
        try:
            return max(3, int(raw))
        except ValueError:
            pass
    return 3


def resolve_suffix_max_match(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(3, int(explicit))
    raw = os.environ.get("OMLX_DFLASH_SUFFIX_MAX_MATCH", "").strip()
    if raw:
        try:
            return max(3, int(raw))
        except ValueError:
            pass
    return 64


def resolve_suffix_max_drafts(
    explicit: int | None = None, *, default_depth: int = 7
) -> int:
    if explicit is not None and explicit > 0:
        return int(explicit)
    raw = os.environ.get("OMLX_DFLASH_SUFFIX_MAX_DRAFTS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return max(1, int(default_depth))


def resolve_suffix_margin(explicit: float | None = None) -> float:
    if explicit is not None:
        return max(0.0, float(explicit))
    raw = os.environ.get("OMLX_DFLASH_SUFFIX_MARGIN", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return 0.03


def _trigram_key(a: int, b: int, c: int) -> int:
    return (
        ((int(a) & _KEY_MASK) << (2 * _KEY_BITS))
        | ((int(b) & _KEY_MASK) << _KEY_BITS)
        | (int(c) & _KEY_MASK)
    )


def _shape_for(t: int) -> float:
    if t <= 0:
        return 0.0
    if t < len(_SHAPE):
        return _SHAPE[t]
    return _SHAPE[-1] + 0.4 * (t - (len(_SHAPE) - 1))


class SuffixIndex:
    """Per-request trigram suffix index over prompt + committed tokens."""

    def __init__(
        self,
        *,
        min_match: int = 3,
        max_match: int = 64,
        max_candidates: int = 32,
    ) -> None:
        self.min_match = max(3, int(min_match))
        self.max_match = max(self.min_match, int(max_match))
        self.max_candidates = max(1, int(max_candidates))
        self._ids: list[int] = []
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._recent: dict[int, list[int]] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = [int(t) for t in history]
        self._recent = {}
        if len(self._ids) < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = np.asarray(self._ids, dtype=np.int64) & _KEY_MASK
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Align the index with ``history`` and append ``committed`` tokens.

        Returns True when a full rebuild from ``history`` was needed.
        """
        ids = self._ids
        rebuilt = (
            len(ids) != len(history)
            or (bool(ids) and int(ids[-1]) != int(history[-1]))
            or (len(ids) >= 2 and int(ids[0]) != int(history[0]))
        )
        if rebuilt:
            self._rebuild(history)
            ids = self._ids
        recent = self._recent
        cap = self.max_candidates
        for tok in committed:
            token = int(tok)
            ids.append(token)
            end = len(ids) - 1
            if end >= 2:
                key = _trigram_key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
                    if len(bucket) > cap * 2:
                        del bucket[: len(bucket) - cap]
        return bool(rebuilt)

    def match(self, max_k: int) -> tuple[list[int], int]:
        """Find longest backward match of the current tail and return continuation.

        Returns ``(tokens, match_len)`` with at most ``max_k`` tokens, or
        ``([], 0)`` if no match of length >= ``min_match`` has a continuation.
        """
        ids = self._ids
        n = len(ids)
        if max_k < 1 or n <= self.min_match:
            return [], 0
        key = _trigram_key(ids[-3], ids[-2], ids[-1])
        candidates = list(reversed(self._recent.get(key, ())))
        if len(candidates) < self.max_candidates and self._sorted_keys.size:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (self.max_candidates - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end = -1
        best_len = 0
        tail = n - 1
        seen: set[int] = set()
        for end in candidates:
            if end >= tail or end in seen:
                continue
            seen.add(end)
            if len(seen) > self.max_candidates:
                break
            length = 0
            cap = min(self.max_match, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end = end
                best_len = length
                if length == self.max_match:
                    break
        if best_len < self.min_match or best_end < 0:
            return [], 0
        copied = ids[best_end + 1 : min(n, best_end + 1 + int(max_k))]
        if not copied:
            return [], 0
        return copied, best_len


class AdaptiveLookupGate:
    """Cost- and acceptance-gated selector between Suffix Lookup and DFlash2.

    Mirrors Strata's ``DraftPolicy``:
    - 4 match-length acceptance buckets: ``<6``, ``<12``, ``<24``, ``>=24``.
    - Decayed geometric MLE of continuation probability ``q`` per bucket.
    - Per-window-size round time EMA across 3 context-length buckets.
    - Selects lookup length ``k`` only when ``E_lookup(k) / cost(1 + k)``
      exceeds DFlash2's baseline ``E_dflash / cost_dflash`` by ``margin``.
    - Auto-disables (cools down) on repeated zero-accept lookup rounds.
    """

    BUCKETS = 4
    CTX_BUCKETS = 3
    PRIOR_Q = (0.55, 0.78, 0.90, 0.96)
    PRIOR_N = 4.0
    DECAY = 0.97
    DFLASH_TOK_ALPHA = 0.08
    COST_ALPHA = 0.10
    PROBES = 3
    PROBE_MIN_Q = 0.85
    STALE_ROUNDS = 300.0
    MISSES_BEFORE_QUIET = 3
    QUIET_CYCLES = 8

    def __init__(self, *, margin: float = 0.03) -> None:
        self.margin = max(0.0, float(margin))
        self._ok = [0.0] * self.BUCKETS
        self._bad = [0.0] * self.BUCKETS
        self._cost: list[dict[int, float]] = [{} for _ in range(self.CTX_BUCKETS)]
        self._cost_n: list[dict[int, float]] = [{} for _ in range(self.CTX_BUCKETS)]
        self._last_seen: list[dict[int, float]] = [{} for _ in range(self.CTX_BUCKETS)]
        self._dflash_tok: dict[int, float] = {}
        self._dflash_n: dict[int, float] = {}
        self._draft_ms_ema: float = 0.0
        self._rounds: float = 0.0
        self._misses: int = 0
        self._quiet: int = 0

        # Telemetry counters for inspection / benchmarking.
        self.lookup_cycles: int = 0
        self.lookup_drafted: int = 0
        self.lookup_accepted: int = 0
        self.dflash_cycles: int = 0
        self.quiet_activations: int = 0

    @staticmethod
    def match_bucket(match_len: int) -> int:
        if match_len < 6:
            return 0
        if match_len < 12:
            return 1
        if match_len < 24:
            return 2
        return 3

    @staticmethod
    def ctx_bucket(context_len: int) -> int:
        if context_len < 6000:
            return 0
        if context_len < 24000:
            return 1
        return 2

    def lookup_rate(self, match_len: int) -> float:
        b = self.match_bucket(match_len)
        return (self._ok[b] + self.PRIOR_N * self.PRIOR_Q[b]) / (
            self._ok[b] + self._bad[b] + self.PRIOR_N
        )

    def dflash_tokens(self, window_rows: int) -> float:
        t = max(1, int(window_rows))
        if self._dflash_n.get(t, 0.0) > 0.0:
            return self._dflash_tok[t]
        # Default DFlash2 prior (~0.72 geometric acceptance per drafted row).
        drafts = t - 1
        expected = 1.0
        run = 1.0
        for _ in range(drafts):
            run *= 0.72
            expected += run
        return expected

    def cost_ms(self, window_rows: int, context_len: int = 0) -> float:
        t = max(1, int(window_rows))
        bk = self.ctx_bucket(context_len)
        costs = self._cost[bk]
        counts = self._cost_n[bk]
        if counts.get(t, 0.0) > 0.0:
            return costs[t]
        num = 0.0
        den = 0.0
        s_t = _shape_for(t)
        for u, c_u in costs.items():
            n_u = counts.get(u, 0.0)
            if n_u > 0.0:
                w = min(n_u, 20.0)
                num += w * c_u * s_t / max(1e-6, _shape_for(u))
                den += w
        if den > 0.0:
            return num / den
        # Fallback to another context bucket if current bucket is empty.
        for other_bk in range(self.CTX_BUCKETS):
            if other_bk == bk:
                continue
            for u, c_u in self._cost[other_bk].items():
                n_u = self._cost_n[other_bk].get(u, 0.0)
                if n_u > 0.0:
                    w = min(n_u, 20.0)
                    num += w * c_u * s_t / max(1e-6, _shape_for(u))
                    den += w
        return num / den if den > 0.0 else s_t

    def _stale(self, t: int, bk: int) -> bool:
        if self._cost_n[bk].get(t, 0.0) <= 0.0:
            return False
        return (self._rounds - self._last_seen[bk].get(t, 0.0)) > self.STALE_ROUNDS

    def choose(
        self,
        *,
        dflash_drafts: int,
        lookup_avail: int,
        match_len: int,
        context_len: int = 0,
    ) -> int:
        """Choose number of lookup drafts ``0..lookup_avail`` (0 = use DFlash2)."""
        if lookup_avail <= 0 or match_len < 3:
            return 0
        if self._quiet > 0:
            return 0

        bk = self.ctx_bucket(context_len)
        t_dflash = max(1, int(dflash_drafts) + 1)
        base_cost = max(1e-6, self.cost_ms(t_dflash, context_len))
        base_rate = self.dflash_tokens(t_dflash) / base_cost

        q = self.lookup_rate(match_len)
        e = 1.0
        qi = 1.0
        best_rate = 0.0
        best_k = 0
        for k in range(1, int(lookup_avail) + 1):
            qi *= q
            e += qi
            t_k = 1 + k
            # Lookup avoids running the DFlash2 drafter forward.
            c_k = max(1e-3, self.cost_ms(t_k, context_len) - self._draft_ms_ema)
            rate = e / c_k
            if rate > best_rate:
                best_rate = rate
                best_k = k

        t_full = 1 + int(lookup_avail)
        if best_k > 0 and best_rate > base_rate * (1.0 + self.margin):
            if (
                best_k < int(lookup_avail)
                and q >= self.PROBE_MIN_Q
                and self._stale(t_full, bk)
            ):
                return int(lookup_avail)
            return best_k

        # Probe an unmeasured/stale lookup window width when match confidence is high.
        if (
            t_full > t_dflash
            and (
                self._cost_n[bk].get(t_full, 0.0) < self.PROBES
                or self._stale(t_full, bk)
            )
            and q >= self.PROBE_MIN_Q
        ):
            return int(lookup_avail)
        return 0

    def observe(
        self,
        *,
        was_lookup: bool,
        drafted: int,
        accepted: int,
        match_len: int,
        round_ms: float = 0.0,
        context_len: int = 0,
        draft_ms: float = 0.0,
    ) -> None:
        t = max(1, int(drafted) + 1)
        accepted = max(0, min(int(accepted), int(drafted)))
        bk = self.ctx_bucket(context_len)
        if round_ms > 0.0:
            n_prev = self._cost_n[bk].get(t, 0.0)
            alpha = max(self.COST_ALPHA, 1.0 / (n_prev + 1.0))
            if n_prev > 0.0:
                prev = self._cost[bk][t]
                clamped = min(round_ms, 2.0 * prev) if n_prev >= 3 else round_ms
                self._cost[bk][t] = (1.0 - alpha) * prev + alpha * clamped
            else:
                self._cost[bk][t] = round_ms
            self._cost_n[bk][t] = n_prev + 1.0
            self._last_seen[bk][t] = self._rounds

        self._rounds += 1.0
        if was_lookup:
            self.lookup_cycles += 1
            self.lookup_drafted += int(drafted)
            self.lookup_accepted += accepted
            b = self.match_bucket(match_len)
            self._ok[b] = self.DECAY * self._ok[b] + accepted
            self._bad[b] = self.DECAY * self._bad[b] + (
                1.0 if accepted < drafted else 0.0
            )
            if accepted > 0:
                self._misses = 0
            else:
                self._misses += 1
                if self._misses >= self.MISSES_BEFORE_QUIET:
                    self._misses = 0
                    self._quiet = self.QUIET_CYCLES
                    self.quiet_activations += 1
        else:
            self.dflash_cycles += 1
            if self._quiet > 0:
                self._quiet -= 1
            got = float(accepted + 1)
            n_tok = self._dflash_n.get(t, 0.0)
            if n_tok > 0.0:
                self._dflash_tok[t] = (
                    1.0 - self.DFLASH_TOK_ALPHA
                ) * self._dflash_tok[t] + self.DFLASH_TOK_ALPHA * got
            else:
                self._dflash_tok[t] = got
            self._dflash_n[t] = n_tok + 1.0
            if draft_ms > 0.0:
                if self._draft_ms_ema > 0.0:
                    self._draft_ms_ema = 0.9 * self._draft_ms_ema + 0.1 * draft_ms
                else:
                    self._draft_ms_ema = draft_ms


@dataclass
class _CycleRecord:
    was_lookup: bool
    drafted: int
    match_len: int
    context_len: int
    stats_ms: float
    wall_ts: float
    draft_ms: float = 0.0


def _stats_total_ms(state: Any) -> float:
    stats = getattr(state, "stats", None)
    if stats is None:
        return 0.0
    return float(
        getattr(stats, "backbone_ms", 0.0)
        + getattr(stats, "sample_ms", 0.0)
        + getattr(stats, "cache_ops_ms", 0.0)
        + getattr(stats, "mtp_head_ms", 0.0)
    )


class SuffixLookupManager:
    """Manages per-request ``SuffixIndex`` and adaptive cost-gated lookup."""

    def __init__(
        self,
        *,
        min_match: int = 3,
        max_match: int = 64,
        max_drafts: int = 7,
        margin: float = 0.03,
    ) -> None:
        self.min_match = max(3, int(min_match))
        self.max_match = max(self.min_match, int(max_match))
        self.max_drafts = max(1, int(max_drafts))
        self.gate = AdaptiveLookupGate(margin=margin)
        self._indices: dict[Any, SuffixIndex] = {}
        self._pending: dict[Any, _CycleRecord] = {}
        self._last_draft_ms: dict[Any, float] = {}

    def _index(self, uid: Any) -> SuffixIndex:
        idx = self._indices.get(uid)
        if idx is None:
            idx = SuffixIndex(min_match=self.min_match, max_match=self.max_match)
            self._indices[uid] = idx
        return idx

    def release(self, uids: Iterable[Any]) -> None:
        for uid in uids:
            self._indices.pop(uid, None)
            self._pending.pop(uid, None)
            self._last_draft_ms.pop(uid, None)

    def clear(self) -> None:
        self._indices.clear()
        self._pending.clear()
        self._last_draft_ms.clear()

    def observe_cycle(
        self,
        uid: Any,
        state: Any,
        *,
        accepted: int,
        drafted: int | None = None,
        untimed: bool = False,
    ) -> None:
        """Record the completed verify cycle's outcome for ``uid``."""
        rec = self._pending.pop(uid, None)
        if rec is None:
            return
        now = time.perf_counter()
        cur_stats_ms = _stats_total_ms(state)
        round_ms = 0.0
        if not untimed:
            if cur_stats_ms > rec.stats_ms > 0.0:
                round_ms = cur_stats_ms - rec.stats_ms
            elif cur_stats_ms == 0.0 and rec.wall_ts > 0.0:
                round_ms = (now - rec.wall_ts) * 1000.0
        draft_ms = self._last_draft_ms.pop(uid, rec.draft_ms)
        actual_drafted = rec.drafted if drafted is None else int(drafted)
        self.gate.observe(
            was_lookup=rec.was_lookup,
            drafted=actual_drafted,
            accepted=accepted,
            match_len=rec.match_len,
            round_ms=round_ms,
            context_len=rec.context_len,
            draft_ms=draft_ms,
        )

    def note_dflash_cycle(
        self, uid: Any, state: Any, drafted: int, *, draft_ms: float = 0.0
    ) -> None:
        """Mark that ``uid`` will verify ``drafted`` DFlash2 tokens next."""
        idx = self._indices.get(uid)
        self._pending[uid] = _CycleRecord(
            was_lookup=False,
            drafted=int(drafted),
            match_len=0,
            context_len=len(idx) if idx is not None else 0,
            stats_ms=_stats_total_ms(state),
            wall_ts=time.perf_counter(),
            draft_ms=float(draft_ms),
        )
        if draft_ms > 0.0:
            self._last_draft_ms[uid] = float(draft_ms)

    def seed_history(
        self, uid: Any, history: Sequence[int], committed: Sequence[int] = ()
    ) -> None:
        """Ensure ``uid``'s suffix index matches ``history + committed``."""
        self._index(uid).extend(history, committed)

    def propose_for_row(
        self,
        uid: Any,
        state: Any,
        history_before_committed: Sequence[int],
        committed_ids: Sequence[int],
        *,
        dflash_drafts: int,
        accepted_prev: int | None = None,
        drafted_prev: int | None = None,
        max_room: int | None = None,
        untimed: bool = False,
    ) -> list[int]:
        """Observe completed cycle (if any), extend index, and propose lookup tokens."""
        if accepted_prev is not None:
            self.observe_cycle(
                uid,
                state,
                accepted=accepted_prev,
                drafted=drafted_prev,
                untimed=untimed,
            )
        idx = self._index(uid)
        rebuilt = idx.extend(history_before_committed, committed_ids)
        _ = rebuilt
        limit = self.max_drafts
        if max_room is not None:
            limit = min(limit, max(0, int(max_room)))
        if limit < 1:
            return []
        cand, match_len = idx.match(limit)
        if not cand:
            return []
        take = self.gate.choose(
            dflash_drafts=dflash_drafts,
            lookup_avail=len(cand),
            match_len=match_len,
            context_len=len(idx),
        )
        if take <= 0:
            return []
        chosen = cand[:take]
        self._pending[uid] = _CycleRecord(
            was_lookup=True,
            drafted=len(chosen),
            match_len=match_len,
            context_len=len(idx),
            stats_ms=_stats_total_ms(state),
            wall_ts=time.perf_counter(),
        )
        return chosen
