# SPDX-License-Identifier: Apache-2.0
"""Register the vendored Qwen4-Exp implementation with mlx-vlm."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..._torch_stub import install as install_torch_stub
from ...model_settings import QWEN4_EXP_MODEL_TYPES, is_qwen4_exp_model_type

logger = logging.getLogger(__name__)

_VENDOR_MLX_VLM = Path(__file__).resolve().parent / "vendor" / "mlx_vlm"
_APPLIED = False


def _append_package_path(package: Any, path: Path) -> None:
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    path_string = str(path)
    if path_string not in package_path:
        package_path.insert(0, path_string)


def apply_mlx_vlm_qwen4_exp_compat_patch() -> bool:
    """Expose ``mlx_vlm.models.qwen4_exp`` from oMLX's vendor tree."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        # transformers: import-checks remote tokenizer code; xgrammar imports torch.
        install_torch_stub()
        import mlx_vlm
        import mlx_vlm.models

        _append_package_path(mlx_vlm, _VENDOR_MLX_VLM)
        _append_package_path(mlx_vlm.models, _VENDOR_MLX_VLM / "models")
        importlib.import_module("mlx_vlm.models.qwen4_exp")
        for model_type in QWEN4_EXP_MODEL_TYPES:
            mlx_vlm.utils.MODEL_REMAPPING.setdefault(model_type, "qwen4_exp")
        from mlx_vlm.models.qwen3_5 import language as qwen35_language

        from ..mlx_vlm_mtp import (
            qwen35_verify_attention,
            qwen35_verify_linear,
        )

        # Reuse the shared primitives without replacing Qwen4's HC trunk.
        qwen35_verify_linear.apply()
        qwen35_verify_attention.apply(qwen35_language)
        _patch_prompt_utils()
        _patch_prompt_loop()
        _patch_model_file_bypass()
        _patch_vlm_arrays_cache_empty_ops()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Qwen4-Exp mlx-vlm registration failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Qwen4-Exp mlx-vlm compatibility patch applied")
    return True


def _patch_vlm_arrays_cache_empty_ops() -> None:
    """Make ``ArraysCache`` safe when unused reduced-depth slots remain ``None``.

    Request-level reduced loop depth leaves ``core_caches[max_p:]`` untouched
    (all ``None``). Patch only the empty-slot edge cases while delegating
    normal non-empty calls directly to the original implementation.
    """
    candidates = []
    try:
        from mlx_vlm.models.cache import ArraysCache as _VlmArraysCache

        candidates.append(_VlmArraysCache)
    except Exception:  # noqa: BLE001
        pass
    try:
        from mlx_lm.models.cache import ArraysCache as _LmArraysCache

        if _LmArraysCache not in candidates:
            candidates.append(_LmArraysCache)
    except Exception:  # noqa: BLE001
        pass

    for cache_cls in candidates:
        orig_extract = cache_cls.extract
        if not getattr(orig_extract, "_omlx_empty_slot_safe", False):

            def extract(self, idx, _orig=orig_extract, _base_cls=cache_cls):
                if all(c is not None for c in self.cache):
                    return _orig(self, idx)
                target_cls = type(self) if type(self) is _base_cls else _base_cls
                cache = target_cls(len(self.cache))
                cache.cache = [
                    c[idx : idx + 1] if c is not None else None for c in self.cache
                ]
                return cache

            extract._omlx_empty_slot_safe = True
            cache_cls.extract = extract

        orig_extend = cache_cls.extend
        if not getattr(orig_extend, "_omlx_empty_slot_safe", False):

            def extend(self, other, _orig=orig_extend):
                total_batch = self.batch_size + other.batch_size
                _orig(self, other)
                if (
                    total_batch > 1
                    and all(c is None for c in self.cache)
                    and getattr(self, "left_padding", None) is None
                    and getattr(self, "lengths", None) is None
                ):
                    self.left_padding = mx.zeros((total_batch,), dtype=mx.int32)

            extend._omlx_empty_slot_safe = True
            cache_cls.extend = extend


def _patch_model_file_bypass() -> None:
    """Route qwen4_exp checkpoints to the exposed built-in module.

    mlx-vlm >=0.7.1 gives ``config.model_file`` top priority: it imports the
    bundled architecture file as ``custom_model`` and ``load_model`` then
    requires ``custom_model.ModelConfig``. Published qwen4_exp checkpoints ship
    ``model_file=qwen4_exp.py`` exporting only ``ModelArgs``-style classes, so
    the load dies with ``module 'custom_model' has no attribute
    'ModelConfig'``. This patch's whole purpose is exposing
    ``mlx_vlm.models.qwen4_exp``, so for that model type drop ``model_file``
    and keep the registry resolution mlx-vlm 0.6.x used.
    """
    import mlx_vlm.utils as utils

    if getattr(utils.get_model_and_args, "_omlx_qwen4_exp_bypass", False):
        return

    original = utils.get_model_and_args

    def get_model_and_args(config, model_path=None):
        if str(config.get("model_type", "")).lower() == "qwen4_exp":
            config = {k: v for k, v in config.items() if k != "model_file"}
            return original(config, model_path=None)
        return original(config, model_path=model_path)

    get_model_and_args._omlx_qwen4_exp_bypass = True
    utils.get_model_and_args = get_model_and_args


def _patch_prompt_utils() -> None:
    """Teach the pinned formatter Qwen4's Qwen3.5-compatible media layout."""
    import mlx_vlm.prompt_utils as prompt_utils

    current = prompt_utils.get_message_json
    if getattr(current, "_omlx_qwen4_exp", False):
        return

    def get_message_json(model_type, *args, **kwargs):
        if is_qwen4_exp_model_type(model_type):
            model_type = "qwen3_5_moe"
        return current(model_type, *args, **kwargs)

    get_message_json._omlx_qwen4_exp = True
    prompt_utils.get_message_json = get_message_json



def _ple_prefetch_hook(model):
    hook = getattr(model, "prefetch_ple", None)
    if hook is None:
        hook = getattr(getattr(model, "language_model", None), "prefetch_ple", None)
    return hook


def _prompt_with_ple_lookahead(self, tokens):
    """mlx_lm's PromptProcessingBatch.prompt, telling the model the next chunk before each one."""
    from mlx_lm.generate import _right_pad_prompts

    if len(self.uids) != len(tokens):
        raise ValueError("The batch length doesn't match the number of inputs")
    if not tokens:
        return
    for sti, ti in zip(self.tokens, tokens):
        sti += ti
    lengths = [len(p) for p in tokens]
    max_length = max(lengths)
    padding = [max_length - l for l in lengths]
    max_padding = max(padding)
    if max_padding > 0:
        tokens = _right_pad_prompts(tokens, max_length=max_length)
        for c in self.prompt_cache:
            c.prepare(lengths=lengths, right_padding=padding)
    else:
        tokens = mx.array(tokens)
    hook = _ple_prefetch_hook(self.model)
    while tokens.shape[1] > 0:
        n_to_process = min(self.prefill_step_size, tokens.shape[1])
        if hook is not None and tokens.shape[1] > n_to_process:
            hook(tokens[:, n_to_process : 2 * n_to_process], tokens[:, :n_to_process])
        self.model(tokens[:, :n_to_process], cache=self.prompt_cache)
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()
        tokens = tokens[:, n_to_process:]
    if max_padding > 0:
        for c in self.prompt_cache:
            c.finalize()
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()


def _patch_prompt_loop() -> None:
    """Install the lookahead loop as the base of the scheduler's prompt wrapper, or as prompt() itself."""
    from mlx_lm.generate import PromptProcessingBatch

    _prompt_with_ple_lookahead._omlx_ple_lookahead = True
    if hasattr(PromptProcessingBatch, "_omlx_base_prompt"):
        PromptProcessingBatch._omlx_base_prompt = _prompt_with_ple_lookahead
    elif not getattr(PromptProcessingBatch.prompt, "_omlx_ple_lookahead", False):
        PromptProcessingBatch.prompt = _prompt_with_ple_lookahead


def is_applied() -> bool:
    return _APPLIED


def configure_qwen4_exp_runtime(
    model_path: str | Path,
    mode: str | None = None,
    *,
    mtp_enabled: bool = False,
    loop_cd_omega: float | None = None,
    loop_cd_ref: str | None = None,
    qsa_kv_bits: int | None = None,
    qsa_kv_dtype: str | None = None,
    qsa_indexer_kv_dtype: str = "auto",
    model_type: str | None = None,
) -> str:
    """Select PLE storage, QSA KV format/indexer dtype, loop sidecar, and Lightning MTP."""
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        configure_loop_runtime,
        configure_mtp_runtime,
        configure_ple_runtime,
        configure_qsa_kv_runtime,
        get_qsa_kv_runtime,
    )

    resolved = configure_ple_runtime(model_path, mode=mode)
    configure_qsa_kv_runtime(
        qsa_kv_bits,
        kv_dtype=qsa_kv_dtype,
        indexer_kv_dtype=qsa_indexer_kv_dtype,
    )
    resolved_kv_dtype, resolved_idx_dtype = get_qsa_kv_runtime()
    mtp_runtime = configure_mtp_runtime(model_path, enabled=mtp_enabled)
    loop_dir = configure_loop_runtime(
        model_path, loop_cd_omega=loop_cd_omega, loop_cd_ref=loop_cd_ref
    )
    if loop_dir is not None:
        logger.info(
            "Qwen4-Exp loop sidecar detected for %s; the trunk runs its "
            "core span once per sidecar pass",
            model_path,
        )
    logger.info("Qwen4-Exp PLE mode for %s: %s", model_path, resolved)
    if resolved_kv_dtype == "nvfp4":
        logger.info(
            "Qwen4-Exp QSA KV quantization enabled for %s: QAT NVFP4 (group_size=16, "
            "indexer_kv_dtype=%s)",
            model_path,
            resolved_idx_dtype,
        )
        if str(model_type or "").strip().lower() == "qwen4_exp":
            logger.warning(
                "Qwen3.8-Flash-Next (model_type=qwen4_exp) at %s is configured with "
                "qwen4_qsa_kv_dtype='nvfp4'; vLLM's Flash-Next recipe specifies FP8 KV "
                "cache without NVFP4 KV QAT, so 4-bit KV quantization may degrade "
                "generation quality on this checkpoint.",
                model_path,
            )
    elif resolved_kv_dtype == "int8":
        logger.info(
            "Qwen4-Exp QSA KV quantization enabled for %s: affine 8-bit "
            "(group_size=64, indexer_kv_dtype=%s)",
            model_path,
            resolved_idx_dtype,
        )
    elif resolved_idx_dtype == "fp8":
        logger.info(
            "Qwen4-Exp QSA compact FP8 indexer enabled for %s (BF16 KV)",
            model_path,
        )
    if mtp_enabled and not mtp_runtime.enabled:
        logger.warning(
            "Qwen4-Exp Lightning MTP was requested for %s, but no embedded "
            "MTP tensors were found",
            model_path,
        )
    elif mtp_runtime.enabled:
        logger.info(
            "Qwen4-Exp Lightning MTP enabled for %s (checkpoint layout: %s)",
            model_path,
            mtp_runtime.checkpoint_prefix,
        )
    return resolved
