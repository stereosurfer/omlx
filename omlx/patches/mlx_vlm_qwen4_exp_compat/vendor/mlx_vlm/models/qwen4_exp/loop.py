from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

__all__ = [
    "LoopAdapter",
]

_EPS = 1e-6


def _loop_matmul(x: mx.array, w_t: mx.array, *, row_exact: bool = False) -> mx.array:
    """Multiply ``x @ w_t``, matching one-row decode arithmetic per row when armed."""
    if row_exact and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 1:
        return mx.concatenate(
            [x[:, r : r + 1, :] @ w_t for r in range(x.shape[1])],
            axis=1,
        )
    return x @ w_t


def _rms_match(src: mx.array, ref: mx.array, eps: float = _EPS) -> mx.array:
    """Match the last-axis RMS of `src` to `ref` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


def _rms_norm_one_plus(x: mx.array, w: mx.array, eps: float = _EPS) -> mx.array:
    # Sidecar norm weights are stored zero-centered: the scale is `1 + w`.
    ms = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(ms + eps) * (1.0 + w.astype(mx.float32))


class LoopAdapter:
    """Runtime for a pre-folded `loop_adapter_mlx` recurrent-depth sidecar.

    Loops the core layer span `core_start..core_end` for `num_passes` total
    passes. Each extra pass re-enters through the workspace entry gate, and
    the mixer layers blend the previous pass's core-exit stream into the
    layer input. The trunk weights are untouched; all adapter math runs on
    the `[..., hc_count * hidden_size]` hyper-connection stream.

    The sidecar format is `mlx_serve_looped_qwen4_exp_v1`; per-pass gates are
    pre-folded for the sidecar's `num_passes`, so T is fixed at load time.
    """

    def __init__(self, weights: dict[str, mx.array], meta: dict[str, Any]):
        self.weights = weights
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start = int(meta["core_start"])
        self.core_end = int(meta["core_end"])
        self.hc_count = int(meta["hc_count"])
        self.hidden_size = int(meta["hidden_size"])
        self.mixer_layers = {int(x) for x in meta["mixer_layers"]}
        self.mixer_source = str(meta["mixer_source"])
        self.s_hat_mode = str(meta["s_hat_mode"])
        self.delta_rms_match = bool(meta["delta_rms_match"])
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "first"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "per_stream"))
        self.loop_cd_rms_match = bool(meta.get("loop_cd_rms_match", True))
        if not math.isfinite(self.loop_cd_omega) or self.loop_cd_omega < 0.0:
            raise ValueError(
                f"loop_cd_omega must be finite and >= 0.0, got {self.loop_cd_omega!r}"
            )
        if self.loop_cd_ref not in ("first", "prev"):
            raise ValueError(f"unsupported loop_cd_ref {self.loop_cd_ref!r}")
        if self.loop_cd_rms_mode not in ("per_stream", "global"):
            raise ValueError(
                f"unsupported loop_cd_rms_mode {self.loop_cd_rms_mode!r}"
            )
        if self.mixer_source != "core_exit":
            raise ValueError(f"unsupported mixer_source {self.mixer_source!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"unsupported s_hat_mode {self.s_hat_mode!r}")
        if self.num_passes < 2:
            raise ValueError("loop sidecar requires num_passes >= 2")
        self.lora_prefixes = {
            key.rsplit(".", 1)[0]
            for key in weights
            if key.endswith((".a_t", ".b_eff_t"))
        }
        self.dflash_bridges = bool(meta.get("has_dflash_bridges", False))
        self.signature = self._compute_signature(weights, meta)

    @staticmethod
    def _compute_signature(weights: dict[str, mx.array], meta: dict[str, Any]) -> str:
        """Stable 16-hex-char cache revision for SSD prefix cache isolation."""
        payload = {
            "sha256": meta.get("sha256")
            or [
                (k, list(v.shape), str(v.dtype))
                for k, v in sorted(weights.items())
            ],
            "num_passes": int(meta["num_passes"]),
            "core_start": int(meta["core_start"]),
            "core_end": int(meta["core_end"]),
            "mixer_layers": sorted(int(x) for x in meta["mixer_layers"]),
            "mixer_source": str(meta["mixer_source"]),
            "s_hat_mode": str(meta["s_hat_mode"]),
            "delta_rms_match": bool(meta["delta_rms_match"]),
            "loop_cd_omega": float(meta.get("loop_cd_omega", 0.0)),
            "loop_cd_ref": str(meta.get("loop_cd_ref", "first")),
            "loop_cd_rms_mode": str(meta.get("loop_cd_rms_mode", "per_stream")),
        }
        if not bool(meta.get("loop_cd_rms_match", True)):
            payload["loop_cd_rms_match"] = False
        if bool(meta.get("sushi_compat", False)):
            payload["sushi_compat"] = True
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return digest[:16]

    @classmethod
    def from_dir(
        cls,
        path: str | Path,
        *,
        loop_cd_omega: float | None = None,
        loop_cd_ref: str | None = None,
    ) -> "LoopAdapter":
        path = Path(path)
        if path.is_dir():
            return cls._load(
                path / "loop_adapter_mlx.safetensors",
                path / "loop_adapter_mlx.json",
                loop_cd_omega=loop_cd_omega,
                loop_cd_ref=loop_cd_ref,
            )
        return cls._load(
            path,
            path.with_suffix(".json"),
            loop_cd_omega=loop_cd_omega,
            loop_cd_ref=loop_cd_ref,
        )

    @classmethod
    def _load(
        cls,
        st_path: Path,
        json_path: Path,
        *,
        loop_cd_omega: float | None = None,
        loop_cd_ref: str | None = None,
    ) -> "LoopAdapter":
        meta = dict(json.loads(json_path.read_text()))
        if not meta.get("sha256"):
            meta["sha256"] = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if loop_cd_omega is not None:
            meta["loop_cd_omega"] = float(loop_cd_omega)
        if loop_cd_ref is not None:
            meta["loop_cd_ref"] = str(loop_cd_ref)
        weights = mx.load(str(st_path))
        # mx.load arrays bind to the loading stream; evaluate here or the
        # first request on another thread has no stream to run them on.
        mx.eval(list(weights.values()))
        if any(k.startswith("dflash_bridges.") for k in weights):
            logger.warning(
                "loop sidecar carries dflash_bridges tensors; "
                "this runtime does not consume them"
            )
        return cls(weights, meta)

    def workspace_entry(
        self,
        pass_idx: int,
        anchor: mx.array,
        s_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Gated re-entry for extra pass `pass_idx` (1..T-1)."""
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        prefix = anchor.shape[:-1]
        af = anchor.astype(mx.float32).reshape(*prefix, hc, d)
        sf = s_prev.astype(mx.float32).reshape(*prefix, hc, d)

        ns = _rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
        na = _rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS)
        else:
            s_hat = _rms_match(ns, af)

        cat = mx.concatenate(
            [ns.reshape(*prefix, hc * d), na.reshape(*prefix, hc * d)], axis=-1
        )
        a_t = w["workspace_entry.entry_a_t"]
        mid = _loop_matmul(cat.astype(a_t.dtype), a_t, row_exact=row_exact)
        delta = _loop_matmul(mid, w["workspace_entry.entry_b_t"], row_exact=row_exact)
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        gs_tanh = w[f"pass.{pass_idx}.workspace_entry.gs_tanh"].astype(mx.float32)
        gm = w[f"pass.{pass_idx}.workspace_entry.gm"].astype(mx.float32)
        if self.delta_rms_match:
            if not self.sushi_compat:
                gm = mx.tanh(gm)
            delta = _rms_match(delta, af)
        out = af + gs_tanh * (s_hat - af) + gm * delta
        return out.reshape(*prefix, hc * d).astype(anchor.dtype)

    def mixer(
        self,
        pass_idx: int,
        layer_idx: int,
        h: mx.array,
        m_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Cross-pass message blend before layer `layer_idx` on pass `pass_idx`."""
        if layer_idx not in self.mixer_layers:
            return h
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        prefix = h.shape[:-1]
        m4 = m_prev.astype(mx.float32).reshape(*prefix, hc, d)
        u = _rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"])
        a_t = w[f"mixer.{layer_idx}.mix_a_t"]
        mid = _loop_matmul(
            u.reshape(*prefix, hc * d).astype(a_t.dtype), a_t, row_exact=row_exact
        )
        delta = _loop_matmul(
            mid, w[f"mixer.{layer_idx}.mix_b_t"], row_exact=row_exact
        )
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        x4 = h.astype(mx.float32).reshape(*prefix, hc, d)
        one_plus_dk = w[
            f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"
        ].astype(mx.float32)
        gamma = w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"].astype(mx.float32)
        if self.delta_rms_match:
            if not self.sushi_compat:
                one_plus_dk = 1.0 + mx.tanh(one_plus_dk - 1.0)
                gamma = mx.tanh(gamma)
            delta = _rms_match(delta, x4)
        out = one_plus_dk * x4 + gamma * delta
        return out.reshape(*prefix, hc * d).astype(h.dtype)

    def lora_delta(
        self, prefix: str, x: mx.array, *, row_exact: bool = False
    ) -> mx.array | None:
        """``(x @ a_t) @ b_eff_t`` for ``prefix``, or None when absent."""
        a = self.weights.get(f"{prefix}.a_t")
        b = self.weights.get(f"{prefix}.b_eff_t")
        if a is None or b is None:
            return None
        mid = _loop_matmul(x.astype(a.dtype), a, row_exact=row_exact)
        delta = _loop_matmul(mid, b, row_exact=row_exact)
        return delta.astype(x.dtype)

    def core_lora(
        self,
        pass_idx: int,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Extra-pass Core LoRA for ``sub`` on layer ``layer_idx`` (pass >= 1)."""
        return self.lora_delta(
            f"pass.{pass_idx}.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def coda_lora(
        self,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Coda LoRA for ``sub`` on layer ``layer_idx``."""
        return self.lora_delta(
            f"coda.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def lora_sites(self, scope: str) -> dict[int, set[str]]:
        """``layer_idx -> {projection subkey, ...}`` carrying LoRAs in ``scope``."""
        sites: dict[int, set[str]] = {}
        core_prefixes = tuple(
            f"pass.{p}.layers." for p in range(1, self.num_passes)
        )
        coda_prefix = "coda.layers."
        for prefix in self.lora_prefixes:
            if scope == "core":
                split = next(
                    (
                        prefix[len(cp) :]
                        for cp in core_prefixes
                        if prefix.startswith(cp)
                    ),
                    None,
                )
            else:
                split = (
                    prefix[len(coda_prefix) :]
                    if prefix.startswith(coda_prefix)
                    else None
                )
            if not split:
                continue
            lid_s, _, sub = split.partition(".")
            if not sub:
                continue
            sites.setdefault(int(lid_s), set()).add(sub)
        return sites

    def apply_loop_cd(
        self,
        s_final: mx.array,
        s_ref: mx.array,
        omega: float | None = None,
        *,
        thinking_mask: bool | mx.array | None = None,
        row_exact: bool = False,
    ) -> mx.array:
        """Optional LoopCD-Hidden contrastive decode before the coda."""
        eff = self.loop_cd_omega if omega is None else float(omega)
        if eff == 0.0 or self.num_passes < 2 or thinking_mask is False:
            return s_final
        if (
            row_exact
            and s_final.ndim == 3
            and s_final.shape[0] == 1
            and s_final.shape[1] > 1
        ):
            rows = []
            for r in range(s_final.shape[1]):
                row_tm = (
                    thinking_mask[:, r : r + 1]
                    if isinstance(thinking_mask, mx.array) and thinking_mask.ndim >= 2
                    else thinking_mask
                )
                rows.append(
                    self.apply_loop_cd(
                        s_final[:, r : r + 1, :],
                        s_ref[:, r : r + 1, :],
                        omega=eff,
                        thinking_mask=row_tm,
                        row_exact=False,
                    )
                )
            return mx.concatenate(rows, axis=1)
        prefix = s_final.shape[:-1]
        if self.loop_cd_rms_mode == "global":
            mf = s_final.astype(mx.float32)
            rf = s_ref.astype(mx.float32)
            ext = mf + eff * (mf - rf)
            if self.loop_cd_rms_match:
                ext = _rms_match(ext, mf)
            out = ext.astype(s_final.dtype)
        else:
            hc, d = self.hc_count, self.hidden_size
            mf4 = s_final.astype(mx.float32).reshape(*prefix, hc, d)
            rf4 = s_ref.astype(mx.float32).reshape(*prefix, hc, d)
            ext4 = mf4 + eff * (mf4 - rf4)
            if self.loop_cd_rms_match:
                ext4 = _rms_match(ext4, mf4)
            out = ext4.reshape(*prefix, hc * d).astype(s_final.dtype)
        if isinstance(thinking_mask, mx.array):
            m = thinking_mask.astype(mx.bool_)
            if m.ndim == 1:
                m = m.reshape(m.shape[0], *([1] * (s_final.ndim - 1)))
            elif m.ndim == s_final.ndim - 1:
                m = m[..., None]
            out = mx.where(m, out, s_final)
        return out
