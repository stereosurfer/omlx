# SPDX-License-Identifier: Apache-2.0
"""Qwen4 native per-segment chat encoder and strict token-ID output parser.

Implements two Basalt safety/correctness invariants for Qwen4 models:
(A) Per-segment prompt encoding: control tokens are tokenized only in
    ``allow_special=True`` segments, while user/system/assistant/tool text and
    tool schemas stay in ``allow_special=False`` data segments so control strings
    in data cannot emit special token IDs or BPE-merge across segment boundaries.
(B) Strict token-ID output parsing: ``<think>``, ``</think>``, ``<tool_call>``,
    ``</tool_call>``, ``<|im_end|>``, and ``<|endoftext|>`` are recognized ONLY
    by their special token IDs, never by regex/string matching decoded text.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeAlias
from weakref import WeakKeyDictionary

from omlx.api.tool_calling import (
    _build_tool_call,
    _coerce_param_value,
    _iter_xml_parameters,
    _remap_tool_call_names,
    _tool_param_properties,
    repair_parameter_open_tags,
)
from omlx.model_settings import is_qwen4_exp_model_type
from omlx.utils.tokenizer import create_streaming_detokenizer, unwrap_tokenizer

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"

# Tokens that must NEVER be emitted as special/added token IDs inside data segments.
QWEN4_CONTROL_TOKENS: tuple[str, ...] = (
    IM_START,
    IM_END,
    ENDOFTEXT,
    TOOL_CALL_O,
    TOOL_CALL_C,
    THINK_O,
    THINK_C,
    VISION_START,
    VISION_END,
    IMAGE_PAD,
    VIDEO_PAD,
    AUDIO_START,
    AUDIO_END,
    AUDIO_PAD,
)
_QWEN4_CONTROL_TOKEN_SET: frozenset[str] = frozenset(QWEN4_CONTROL_TOKENS)

ReasoningEffortType: TypeAlias = Literal["xhigh", "high", "low", "off"] | None

_XML_FUNCTION_RE = re.compile(
    r"<function=([^>\n]+)>\s*([\s\S]*?)(?:</function>|$)"
)

_SEGMENT_BACKEND_LOCK = threading.Lock()
_SEGMENT_BACKEND_CACHE: WeakKeyDictionary[Any, tuple[Any, Any]] = WeakKeyDictionary()
_FAIL_OPEN_WARNED_TYPES: set[type] = set()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Qwen4SpecialTokens:
    """Resolved special control token IDs for Qwen4 native parsing/encoding."""

    im_start_id: int
    im_end_id: int
    think_open_id: int
    think_close_id: int
    tool_call_open_id: int
    tool_call_close_id: int
    endoftext_id: int | None = None

    @property
    def stop_ids(self) -> tuple[int, ...]:
        if self.endoftext_id is not None and self.endoftext_id != self.im_end_id:
            return (self.im_end_id, self.endoftext_id)
        return (self.im_end_id,)


def _lookup_token_id(tokenizer: Any, token_text: str) -> int | None:
    """Resolve ``token_text`` to a valid non-negative integer token ID or None."""
    if tokenizer is None:
        return None
    raw = unwrap_tokenizer(tokenizer)
    for candidate in (tokenizer, raw):
        if candidate is None:
            continue
        convert = getattr(candidate, "convert_tokens_to_ids", None)
        if callable(convert):
            try:
                tid = convert(token_text)
            except Exception:
                tid = None
            if isinstance(tid, int) and tid >= 0:
                unk_id = getattr(candidate, "unk_token_id", None)
                unk_tok = getattr(candidate, "unk_token", None)
                if unk_id is None or tid != unk_id or token_text == unk_tok:
                    return tid
        get_vocab = getattr(candidate, "get_vocab", None)
        if callable(get_vocab):
            try:
                vocab = get_vocab()
            except Exception:
                vocab = None
            if isinstance(vocab, dict) and token_text in vocab:
                tid = vocab[token_text]
                if isinstance(tid, int) and tid >= 0:
                    return tid
        added_decoder = getattr(candidate, "added_tokens_decoder", None)
        if isinstance(added_decoder, dict):
            for tid, added in added_decoder.items():
                if isinstance(tid, int) and tid >= 0 and str(added) == token_text:
                    return tid
    return None


def resolve_qwen4_special_token_ids(tokenizer: Any) -> Qwen4SpecialTokens | None:
    """Return resolved Qwen4 special token IDs if all required tokens exist."""
    im_start_id = _lookup_token_id(tokenizer, IM_START)
    im_end_id = _lookup_token_id(tokenizer, IM_END)
    think_open_id = _lookup_token_id(tokenizer, THINK_O)
    think_close_id = _lookup_token_id(tokenizer, THINK_C)
    tool_call_open_id = _lookup_token_id(tokenizer, TOOL_CALL_O)
    tool_call_close_id = _lookup_token_id(tokenizer, TOOL_CALL_C)
    required = (
        im_start_id,
        im_end_id,
        think_open_id,
        think_close_id,
        tool_call_open_id,
        tool_call_close_id,
    )
    if any(tid is None for tid in required):
        return None
    if len(set(required)) != len(required):
        return None
    endoftext_id = _lookup_token_id(tokenizer, ENDOFTEXT)
    return Qwen4SpecialTokens(
        im_start_id=im_start_id,  # type: ignore[arg-type]
        im_end_id=im_end_id,  # type: ignore[arg-type]
        think_open_id=think_open_id,  # type: ignore[arg-type]
        think_close_id=think_close_id,  # type: ignore[arg-type]
        tool_call_open_id=tool_call_open_id,  # type: ignore[arg-type]
        tool_call_close_id=tool_call_close_id,  # type: ignore[arg-type]
        endoftext_id=endoftext_id,
    )


def is_qwen4_native_tokenizer(tokenizer: Any) -> bool:
    """Return True if ``tokenizer`` exposes distinct Qwen4 special control token IDs."""
    return resolve_qwen4_special_token_ids(tokenizer) is not None


def is_qwen4_model(
    model_name: str | None = None,
    model_config: dict[str, Any] | None = None,
) -> bool:
    """Return True when config or model name identifies a Qwen4 model."""
    if isinstance(model_config, dict):
        model_type = model_config.get("model_type")
        if is_qwen4_exp_model_type(model_type) or (
            isinstance(model_type, str)
            and model_type.strip().lower() in ("qwen4_moe_text", "qwen4_exp_text")
        ):
            return True
        text_config = model_config.get("text_config")
        if isinstance(text_config, dict):
            text_type = text_config.get("model_type")
            if is_qwen4_exp_model_type(text_type) or (
                isinstance(text_type, str)
                and text_type.strip().lower() in ("qwen4_moe_text", "qwen4_exp_text")
            ):
                return True
        if isinstance(model_type, str) and model_type.strip():
            # Explicit non-qwen4 model_type takes precedence over name heuristics.
            if "qwen4" not in model_type.strip().lower():
                return False
            return True
    if model_name:
        normalized = model_name.rsplit("/", 1)[-1].lower()
        return "qwen4" in normalized
    return False


@dataclass
class EncodeSegment:
    """One contiguous chunk of the rendered conversation."""

    text: str
    allow_special: bool
    trainable: bool = False
    tag: str = ""

    def __repr__(self) -> str:
        flag = "S" if self.allow_special else "."
        tr = "T" if self.trainable else "."
        return f"Seg[{flag}{tr} {self.tag}]{self.text!r}"


class Qwen4ChatEncoder:
    """Qwen4 per-segment chat protocol encoder (Basalt/Qwen4-35B-A3B layout)."""

    DEFAULT_TOOL_SYSTEM = ""
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    REASONING_INSTRUCTIONS: ClassVar[dict[ReasoningEffortType, str]] = {
        effort_level: f"Reasoning effort is set to {effort_level}."
        for effort_level in SUPPORTED_REASONING_EFFORTS
    }
    THINKING_MAPPING: ClassVar[
        dict[
            tuple[bool | None, ReasoningEffortType],
            ReasoningEffortType | None,
        ]
    ] = {
        (None, None): "high",
        (None, "off"): "off",
        (None, "low"): "low",
        (None, "high"): "high",
        (None, "xhigh"): "xhigh",
        (False, None): "off",
        (False, "off"): "off",
        (False, "low"): None,
        (False, "high"): None,
        (False, "xhigh"): None,
        (True, None): "high",
        (True, "off"): None,
        (True, "low"): "low",
        (True, "high"): "high",
        (True, "xhigh"): "xhigh",
    }

    def __init__(self, *, strict_arguments: bool = False) -> None:
        self.strict_arguments = strict_arguments
        self.reorder_tool_results = True

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = "high",
    ) -> ReasoningEffortType:
        """Validate and normalize ``(enable_thinking, reasoning_effort)``."""
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                f"unsupported enable_thinking value: {enable_thinking!r}, "
                "expected True, False, or None"
            )
        if (
            reasoning_effort is not None
            and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS
        ):
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}, "
                f"expected one of {cls.SUPPORTED_REASONING_EFFORTS}"
            )
        effective_reasoning_effort = cls.THINKING_MAPPING.get(
            (enable_thinking, reasoning_effort), None
        )
        if effective_reasoning_effort is None:
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}"
            )
        return effective_reasoning_effort

    def normalize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict[str, Any]]:
        """Normalize roles, reasoning fields, and tool result ordering without mutating input."""
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, "
                "expected True, False, or None"
            )
        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(messages)
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") not in self.SUPPORTED_ROLES:
                raise ValueError(
                    f"unsupported message role: {m.get('role')!r}, expected {self.SUPPORTED_ROLES}"
                )
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]

        if not preserve_thinking:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
    ) -> list[EncodeSegment]:
        """Build the ordered segment list for a conversation."""
        effective_effort = self.normalize_thinking_controls(
            enable_thinking, reasoning_effort
        )
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)

        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        effort_instructions = self.REASONING_INSTRUCTIONS.get(effective_effort)
        if effort_instructions is not None:
            msgs.insert(0, {"role": "system", "content": effort_instructions})

        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": self.DEFAULT_TOOL_SYSTEM})
                tools_target = 0

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(
                    segs, m, tools_norm if i == tools_target else None
                )
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m, thinking_off=effective_effort == "off")
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(
                    f"unsupported message role: {role!r}, expected {self.SUPPORTED_ROLES}"
                )

        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n", "gen", trainable=False)
            self._sp(segs, THINK_O, "gen", trainable=False)
            if effective_effort == "off":
                self._sp(segs, THINK_C, "gen", trainable=False)
        return segs

    def _sp(
        self, segs: list[EncodeSegment], text: str, tag: str, *, trainable: bool = False
    ) -> None:
        if text:
            segs.append(
                EncodeSegment(text, allow_special=True, trainable=trainable, tag=tag)
            )

    def _dt(
        self, segs: list[EncodeSegment], text: str, tag: str, *, trainable: bool = False
    ) -> None:
        if text:
            segs.append(
                EncodeSegment(text, allow_special=False, trainable=trainable, tag=tag)
            )

    def _render_system(
        self,
        segs: list[EncodeSegment],
        m: dict[str, Any],
        tools_norm: list[dict[str, Any]] | None,
    ) -> None:
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, m.get("content"), "sys/content", trainable=False)
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content", trainable=False)
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content", trainable=False)
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(
        self, segs: list[EncodeSegment], m: dict[str, Any], *, thinking_off: bool = False
    ) -> None:
        self._sp(segs, f"{IM_START}assistant\n", "asst/role", trainable=False)
        content_block: list[EncodeSegment] = []
        self._render_content(
            content_block, m.get("content"), "asst/content", trainable=True
        )
        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(content_block):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break

        reasoning_text = self._reasoning_to_text(m.get("reasoning_content")).strip()
        self._sp(segs, THINK_O, "asst/think", trainable=False)
        self._dt(segs, reasoning_text, "asst/think", trainable=True)
        self._sp(
            segs,
            THINK_C,
            "asst/think",
            trainable=not (thinking_off and not reasoning_text),
        )

        if content_block:
            segs.extend(content_block)
        for tc in m.get("tool_calls") or []:
            segs.extend(self._tool_call_segments(tc, trainable=True))

        self._sp(segs, IM_END, "asst/role", trainable=True)
        self._sp(segs, "\n", "asst/role", trainable=False)

    def _tool_call_segments(
        self, tc: dict[str, Any], *, trainable: bool
    ) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(
                (
                    "<parameter=",
                    self._as_text(k),
                    ">\n",
                    self._as_text(v),
                    "\n</parameter>\n",
                )
            )
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_O}\n", True, trainable, "tc/open"),
            EncodeSegment("".join(body), False, trainable, "tc/body"),
            EncodeSegment(TOOL_CALL_C, True, trainable, "tc/close"),
        ]

    @staticmethod
    def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
        index: dict[str, tuple[int, Any]] = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = (
                function.get("name")
                if isinstance(function, dict)
                else tool_call.get("name")
            )
            index[key] = (position, name)
        return index

    def _reorder_tool_results(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc: dict[str, Any]) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(
                        f"list argument element must be dict, got {item!r}"
                    )
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(
        self, segs: list[EncodeSegment], tools_norm: list[dict[str, Any]]
    ) -> None:
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
            "tools/prose",
        )
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
        )
        self._sp(segs, f"{TOOL_CALL_O}\n", "tools/ex")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex",
        )
        self._sp(segs, TOOL_CALL_C, "tools/ex")

    @staticmethod
    def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(
        self,
        segs: list[EncodeSegment],
        content: Any,
        tag: str,
        *,
        trainable: bool,
    ) -> None:
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag, trainable=trainable)
                    continue
                if not isinstance(part, dict):
                    self._dt(segs, self._as_text(part), tag, trainable=trainable)
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    self._dt(segs, part.get("text", ""), tag, trainable=trainable)
                elif ptype in ("image", "image_url", "input_image"):
                    self._sp(
                        segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}", f"{tag}/image"
                    )
                elif ptype in ("video", "video_url", "input_video"):
                    self._sp(
                        segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video"
                    )
                elif ptype in ("audio", "audio_url", "input_audio"):
                    self._sp(
                        segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio"
                    )
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag, trainable=trainable)


def _get_hf_segment_backends(raw_tokenizer: Any) -> tuple[Any, Any] | None:
    """Build or fetch cached ``(special_backend, data_backend)`` for HF fast tokenizers.

    ``special_backend`` recognizes added/special tokens (`encode_special_tokens=False`).
    ``data_backend`` strips Qwen4 control/media tokens from ``added_tokens`` and sets
    ``encode_special_tokens=True`` so data segments never emit control token IDs,
    without mutating the caller's tokenizer instance.
    """
    backend = getattr(raw_tokenizer, "backend_tokenizer", None) or getattr(
        raw_tokenizer, "_tokenizer", None
    )
    if backend is None:
        return None
    if not (
        callable(getattr(backend, "to_str", None))
        and callable(getattr(backend, "encode", None))
        and hasattr(backend, "encode_special_tokens")
    ):
        return None

    try:
        from tokenizers import Tokenizer as HFTokenizer
    except Exception:
        return None

    with _SEGMENT_BACKEND_LOCK:
        cached = _SEGMENT_BACKEND_CACHE.get(backend)
        if cached is not None:
            return cached

    try:
        spec_json = backend.to_str()
        spec_dict = json.loads(spec_json)
        added_tokens = spec_dict.get("added_tokens")
        if isinstance(added_tokens, list):
            spec_dict["added_tokens"] = [
                entry
                for entry in added_tokens
                if not (
                    isinstance(entry, dict)
                    and entry.get("content") in _QWEN4_CONTROL_TOKEN_SET
                )
            ]
        special_backend = HFTokenizer.from_str(spec_json)
        special_backend.encode_special_tokens = False
        data_backend = HFTokenizer.from_str(json.dumps(spec_dict))
        data_backend.encode_special_tokens = True
        pair = (special_backend, data_backend)
    except Exception:
        return None

    with _SEGMENT_BACKEND_LOCK:
        existing = _SEGMENT_BACKEND_CACHE.get(backend)
        if existing is not None:
            return existing
        _SEGMENT_BACKEND_CACHE[backend] = pair
    return pair


def _callable_supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        return kwarg in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _append_encoded_ids(ids: list[int], encoded: Any) -> None:
    raw_ids = encoded.ids if hasattr(encoded, "ids") else encoded
    ids.extend(int(t) for t in raw_ids)


def encode_qwen4_segments(
    tokenizer: Any, segments: list[EncodeSegment]
) -> list[int]:
    """Encode segments independently so data segments cannot spoof or BPE-merge."""
    raw = unwrap_tokenizer(tokenizer)
    ids: list[int] = []

    tokenize_seg = getattr(raw, "tokenize_segment", None) or getattr(
        tokenizer, "tokenize_segment", None
    )
    if callable(tokenize_seg) and _callable_supports_kwarg(tokenize_seg, "allow_special"):
        for seg in segments:
            if not seg.text:
                continue
            _append_encoded_ids(
                ids, tokenize_seg(seg.text, allow_special=seg.allow_special)
            )
        return ids

    hf_pair = _get_hf_segment_backends(raw)
    if hf_pair is not None:
        special_backend, data_backend = hf_pair
        for seg in segments:
            if not seg.text:
                continue
            backend = special_backend if seg.allow_special else data_backend
            enc = backend.encode(seg.text, add_special_tokens=False)
            _append_encoded_ids(ids, enc)
        return ids

    encode_fn = getattr(raw, "encode", None)
    if not callable(encode_fn):
        raise ValueError("Tokenizer does not expose encode()")
    has_allow_special_tokens = _callable_supports_kwarg(
        encode_fn, "allow_special_tokens"
    )
    has_add_special = _callable_supports_kwarg(encode_fn, "add_special_tokens")
    has_split = _callable_supports_kwarg(encode_fn, "split_special_tokens")
    for seg in segments:
        if not seg.text:
            continue
        if has_allow_special_tokens:
            if has_add_special:
                encoded = encode_fn(
                    seg.text,
                    add_special_tokens=False,
                    allow_special_tokens=seg.allow_special,
                )
            else:
                encoded = encode_fn(seg.text, allow_special_tokens=seg.allow_special)
        elif seg.allow_special:
            encoded = encode_fn(seg.text, add_special_tokens=False)
        elif has_split:
            encoded = encode_fn(
                seg.text, add_special_tokens=False, split_special_tokens=True
            )
        else:
            raw_type = type(raw)
            if raw_type not in _FAIL_OPEN_WARNED_TYPES:
                _FAIL_OPEN_WARNED_TYPES.add(raw_type)
                logger.warning(
                    "Tokenizer %s lacks tokenize_segment, HF segment backend, "
                    "allow_special_tokens, and split_special_tokens; data segments "
                    "fall back to encode(..., add_special_tokens=False)",
                    raw_type.__name__,
                )
            encoded = encode_fn(seg.text, add_special_tokens=False)
        _append_encoded_ids(ids, encoded)
    return ids


def _coerce_reasoning_kwargs(
    kwargs: dict[str, Any],
) -> tuple[bool | None, ReasoningEffortType, bool | None]:
    chat_kwargs = kwargs.get("chat_template_kwargs")
    merged: dict[str, Any] = {}
    if isinstance(chat_kwargs, dict):
        merged.update(chat_kwargs)
    for k, v in kwargs.items():
        if v is not None or k not in merged:
            merged[k] = v

    enable_thinking = merged.get("enable_thinking")
    reasoning_effort = merged.get("reasoning_effort")
    preserve_thinking = merged.get("preserve_thinking")
    if enable_thinking is None and merged.get("thinking") is False:
        enable_thinking = False
    elif enable_thinking is None and merged.get("thinking") is True:
        enable_thinking = True

    if isinstance(reasoning_effort, str):
        effort_norm = reasoning_effort.strip().lower()
        if effort_norm == "none":
            reasoning_effort = "off"
        elif effort_norm in ("minimal", "medium"):
            reasoning_effort = "low" if effort_norm == "minimal" else "high"
        else:
            reasoning_effort = effort_norm  # validated by Qwen4ChatEncoder
    return enable_thinking, reasoning_effort, preserve_thinking


def render_qwen4_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    **kwargs: Any,
) -> tuple[str, tuple[int, ...]]:
    """Render ``messages`` to ``(rendered_text, token_ids)`` using ``Qwen4ChatEncoder``."""
    enable_thinking, reasoning_effort, preserve_thinking = _coerce_reasoning_kwargs(
        kwargs
    )
    encoder = Qwen4ChatEncoder()
    segments = encoder.encode(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    rendered_text = "".join(seg.text for seg in segments)
    token_ids = tuple(encode_qwen4_segments(tokenizer, segments))
    return rendered_text, token_ids


def _to_parser_tool_call_dicts(calls: list[Any]) -> list[dict[str, str]]:
    """Convert validated ``ToolCall`` objects into ``convert_parser_tool_calls`` dicts."""
    out: list[dict[str, str]] = []
    for call in calls:
        if isinstance(call, dict):
            fn = call.get("function")
            if isinstance(fn, dict):
                out.append(
                    {
                        "id": str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                        "name": str(fn.get("name", "")),
                        "arguments": (
                            fn["arguments"]
                            if isinstance(fn.get("arguments"), str)
                            else json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                        ),
                    }
                )
            elif "name" in call:
                out.append(
                    {
                        "id": str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                        "name": str(call["name"]),
                        "arguments": (
                            call["arguments"]
                            if isinstance(call.get("arguments"), str)
                            else json.dumps(call.get("arguments") or {}, ensure_ascii=False)
                        ),
                    }
                )
            continue
        fn = getattr(call, "function", None)
        if fn is None:
            continue
        out.append(
            {
                "id": str(getattr(call, "id", None) or f"call_{uuid.uuid4().hex[:8]}"),
                "name": str(getattr(fn, "name", "")),
                "arguments": str(getattr(fn, "arguments", "{}") or "{}"),
            }
        )
    return out


def _parse_qwen4_tool_call_payload(
    payload: str,
    tokenizer: Any = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], bool]:
    """Parse the inner text between ``<tool_call>`` and ``</tool_call>`` token IDs.

    Returns ``(parsed_calls, failed)``. Never searches for ``<tool_call>`` or
    ``</tool_call>`` tags inside ``payload`` because boundaries were already
    enforced strictly by special token IDs.
    """
    stripped = payload.strip()
    if not stripped:
        return [], True

    # 1. XML-ish format: <function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>
    if "<function=" in stripped:
        calls: list[Any] = []
        matched = False
        for match in _XML_FUNCTION_RE.finditer(stripped):
            matched = True
            func_name = match.group(1).strip()
            body = match.group(2)
            if not func_name:
                return [], True
            param_props = _tool_param_properties(func_name, tools)
            args: dict[str, Any] = {}
            repaired_body = repair_parameter_open_tags(body)
            for key, raw_val in _iter_xml_parameters(repaired_body):
                args[key] = _coerce_param_value(raw_val, key, param_props, func_name)
            built = _build_tool_call(func_name, args)
            if built is None:
                return [], True
            calls.append(built)
        if matched and calls:
            if tools:
                _remap_tool_call_names(calls, tools)
            return _to_parser_tool_call_dicts(calls), False
        return [], True

    # 2. JSON object format: {"name": ..., "arguments": ...}
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return [], True
            if args is None:
                args = {}
            if isinstance(args, dict):
                built = _build_tool_call(obj["name"], args)
                if built is None:
                    return [], True
                calls = [built]
                if tools:
                    _remap_tool_call_names(calls, tools)
                return _to_parser_tool_call_dicts(calls), False
        return [], True

    # 3. Optional tokenizer.tool_parser fallback if customized on tokenizer
    tool_parser = getattr(tokenizer, "tool_parser", None)
    if callable(tool_parser):
        try:
            parsed = tool_parser(f"{TOOL_CALL_O}\n{stripped}\n{TOOL_CALL_C}")
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("name"):
            built = _build_tool_call(parsed["name"], parsed.get("arguments", {}))
            if built is not None:
                calls = [built]
                if tools:
                    _remap_tool_call_names(calls, tools)
                return _to_parser_tool_call_dicts(calls), False

    return [], True


class _FallbackDetokenizer:
    """Prefix-diff fallback detokenizer when ``create_streaming_detokenizer`` is unavailable."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._tokens: list[int] = []
        self._text = ""
        self.last_segment = ""

    def reset(self) -> None:
        self._tokens.clear()
        self._text = ""
        self.last_segment = ""

    def add_token(self, token_id: int) -> None:
        self._tokens.append(token_id)
        try:
            decoded = self._tokenizer.decode(
                self._tokens, skip_special_tokens=False
            )
        except TypeError:
            decoded = self._tokenizer.decode(self._tokens)
        if not isinstance(decoded, str):
            decoded = ""
        if decoded.startswith(self._text):
            self.last_segment = decoded[len(self._text) :]
        else:
            self.last_segment = decoded
        self._text = decoded

    def finalize(self) -> None:
        self.last_segment = ""


class Qwen4OutputParserSession:
    """Strict token-ID state machine for Qwen4 reasoning, tool calls, and stops."""

    def __init__(
        self,
        tokenizer: Any,
        token_ids: Qwen4SpecialTokens,
        tools: list[dict[str, Any]] | None = None,
        *,
        model_path: str | Path | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._token_ids = token_ids
        self._tools = tools
        try:
            detok = create_streaming_detokenizer(tokenizer, model_path=model_path)
        except Exception:
            detok = None
        self._detokenizer = (
            detok if detok is not None else _FallbackDetokenizer(tokenizer)
        )

        self._state: str = "content"  # "content" | "thinking" | "tool_call" | "stopped"
        self._reasoning_chunks: list[str] = []
        self._content_chunks: list[str] = []
        self._current_tool_chunks: list[str] = []
        self._tool_calls: list[dict[str, Any]] = []
        self._tool_call_failed = False
        self._finalized = False

    def notify_prefilled_thought(self) -> None:
        """Called when the chat prompt opened ``<think>`` before generation started."""
        if self._state == "content":
            self._state = "thinking"

    def notify_finish_reason(self, finish_reason: str | None) -> None:
        """No-op hook retained for parity with OutputParserSession protocol."""
        _ = finish_reason

    def _flush_detokenizer(self) -> str:
        try:
            self._detokenizer.finalize()
            flushed = self._detokenizer.last_segment or ""
            self._detokenizer.reset()
        except Exception:
            flushed = ""
        return flushed

    def _decode_regular_token(self, token_id: int) -> str:
        self._detokenizer.add_token(token_id)
        return self._detokenizer.last_segment or ""

    def _commit_to_active_channel(
        self, text: str
    ) -> tuple[str, str]:
        """Append ``text`` to current non-tool channel, returning (reasoning_d, content_d)."""
        if not text:
            return "", ""
        if self._state == "thinking":
            self._reasoning_chunks.append(text)
            return text, ""
        if self._state == "content":
            self._content_chunks.append(text)
            return "", text
        if self._state == "tool_call":
            self._current_tool_chunks.append(text)
        return "", ""

    def _close_current_tool_call(self) -> None:
        payload = "".join(self._current_tool_chunks)
        self._current_tool_chunks.clear()
        parsed_calls, failed = _parse_qwen4_tool_call_payload(
            payload, self._tokenizer, self._tools
        )
        if failed or not parsed_calls:
            self._tool_call_failed = True
        else:
            self._tool_calls.extend(parsed_calls)

    def feed_token(self, token_id: int) -> Any:
        """Alias for ``process_token``."""
        return self.process_token(token_id)

    def process_token(self, token_id: int) -> Any:
        from omlx.adapter.output_parser import OutputParserTokenResult

        tid = int(token_id)
        ids = self._token_ids

        if self._state == "stopped":
            return OutputParserTokenResult(
                stream_text="",
                visible_text="",
                is_stop=True,
                record_token=False,
                reasoning_delta="",
                content_delta="",
                parsed_channels=True,
            )

        if tid in ids.stop_ids:
            flushed = self._flush_detokenizer()
            reasoning_d, content_d = self._commit_to_active_channel(flushed)
            if self._state == "tool_call":
                # Unclosed <tool_call> terminated by EOS/stop.
                self._current_tool_chunks.clear()
                self._tool_call_failed = True
            self._state = "stopped"
            return OutputParserTokenResult(
                stream_text=flushed,
                visible_text=content_d,
                is_stop=True,
                record_token=False,
                reasoning_delta=reasoning_d,
                content_delta=content_d,
                parsed_channels=True,
            )

        if tid == ids.think_open_id:
            flushed = self._flush_detokenizer()
            reasoning_d, content_d = self._commit_to_active_channel(flushed)
            if self._state == "content":
                self._state = "thinking"
            return OutputParserTokenResult(
                stream_text=flushed,
                visible_text=content_d,
                is_stop=False,
                record_token=True,
                reasoning_delta=reasoning_d,
                content_delta=content_d,
                parsed_channels=True,
            )

        if tid == ids.think_close_id:
            flushed = self._flush_detokenizer()
            reasoning_d, content_d = self._commit_to_active_channel(flushed)
            if self._state == "thinking":
                self._state = "content"
            return OutputParserTokenResult(
                stream_text=flushed,
                visible_text=content_d,
                is_stop=False,
                record_token=True,
                reasoning_delta=reasoning_d,
                content_delta=content_d,
                parsed_channels=True,
            )

        if tid == ids.tool_call_open_id:
            flushed = self._flush_detokenizer()
            reasoning_d, content_d = self._commit_to_active_channel(flushed)
            if self._state == "tool_call" and self._current_tool_chunks:
                self._close_current_tool_call()
            self._state = "tool_call"
            self._current_tool_chunks.clear()
            return OutputParserTokenResult(
                stream_text=flushed,
                visible_text=content_d,
                is_stop=False,
                record_token=True,
                reasoning_delta=reasoning_d,
                content_delta=content_d,
                parsed_channels=True,
            )

        if tid == ids.tool_call_close_id:
            flushed = self._flush_detokenizer()
            if self._state == "tool_call":
                if flushed:
                    self._current_tool_chunks.append(flushed)
                self._close_current_tool_call()
                self._state = "content"
                return OutputParserTokenResult(
                    stream_text="",
                    visible_text="",
                    is_stop=False,
                    record_token=True,
                    reasoning_delta="",
                    content_delta="",
                    parsed_channels=True,
                )
            reasoning_d, content_d = self._commit_to_active_channel(flushed)
            return OutputParserTokenResult(
                stream_text=flushed,
                visible_text=content_d,
                is_stop=False,
                record_token=True,
                reasoning_delta=reasoning_d,
                content_delta=content_d,
                parsed_channels=True,
            )

        # Ordinary non-control token (even if decoded string happens to look like </think> or <tool_call>).
        piece = self._decode_regular_token(tid)
        reasoning_d, content_d = self._commit_to_active_channel(piece)
        return OutputParserTokenResult(
            stream_text="" if self._state == "tool_call" else piece,
            visible_text=content_d,
            is_stop=False,
            record_token=True,
            reasoning_delta=reasoning_d,
            content_delta=content_d,
            parsed_channels=True,
        )

    def finalize(self) -> Any:
        from omlx.adapter.output_parser import OutputParserFinalizeResult

        if self._finalized:
            return OutputParserFinalizeResult(
                stream_text="",
                visible_text="",
                reasoning_delta="",
                content_delta="",
                reasoning_text="".join(self._reasoning_chunks),
                content_text="".join(self._content_chunks),
                tool_calls=list(self._tool_calls),
                finish_reason="tool_calls" if self._tool_calls else None,
                tool_call_failed=self._tool_call_failed,
                parsed_channels=True,
                authoritative_tool_calls=True,
            )

        self._finalized = True
        flushed = self._flush_detokenizer()
        reasoning_d, content_d = self._commit_to_active_channel(flushed)
        if self._state == "tool_call":
            if self._current_tool_chunks:
                self._tool_call_failed = True
            self._current_tool_chunks.clear()
            self._state = "content"

        return OutputParserFinalizeResult(
            stream_text=flushed if self._state != "tool_call" else "",
            visible_text=content_d,
            reasoning_delta=reasoning_d,
            content_delta=content_d,
            reasoning_text="".join(self._reasoning_chunks),
            content_text="".join(self._content_chunks),
            tool_calls=list(self._tool_calls),
            finish_reason="tool_calls" if self._tool_calls else None,
            tool_call_failed=self._tool_call_failed,
            parsed_channels=True,
            authoritative_tool_calls=True,
        )


__all__ = [
    "ENDOFTEXT",
    "EncodeSegment",
    "IM_END",
    "IM_START",
    "Qwen4ChatEncoder",
    "Qwen4OutputParserSession",
    "Qwen4SpecialTokens",
    "THINK_C",
    "THINK_O",
    "TOOL_CALL_C",
    "TOOL_CALL_O",
    "encode_qwen4_segments",
    "is_qwen4_model",
    "is_qwen4_native_tokenizer",
    "render_qwen4_prompt",
    "resolve_qwen4_special_token_ids",
]
