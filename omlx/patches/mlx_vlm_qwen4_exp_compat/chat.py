# SPDX-License-Identifier: Apache-2.0
from types import MethodType

from mlx_vlm.tools.parsers import qwen3_coder

from omlx.exceptions import InvalidRequestError

from ..ernie5_5.processing import TokenizedPrompt

_TURN_END = "<|im_end|>\n"


def install_segment_chat(processor, tokenizer=None) -> None:
    target_tokenizer = (
        tokenizer if tokenizer is not None else getattr(processor, "tokenizer", processor)
    )
    if target_tokenizer is None:
        return
    raw_render = getattr(target_tokenizer, "apply_chat_template", None)
    if getattr(raw_render, "_is_qwen4_segment_chat", False):
        if processor is not None and processor is not target_tokenizer:
            processor.apply_chat_template = raw_render
        return
    render = getattr(type(target_tokenizer), "apply_chat_template", None)
    if render is None:
        raw_instance_render = raw_render

    from omlx.adapter.qwen4 import is_qwen4_native_tokenizer, render_qwen4_prompt

    def apply_chat_template(
        tokenizer, messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        partial = (
            continue_final_message and messages and messages[-1]["role"] == "assistant"
        )
        if continue_final_message and not partial:
            raise InvalidRequestError(
                "This model cannot continue a partial assistant message.",
                field="messages",
            )
        if partial:
            kwargs["add_generation_prompt"] = False
        if is_qwen4_native_tokenizer(tokenizer):
            call_kwargs = dict(kwargs)
            tools = call_kwargs.pop("tools", None)
            add_generation_prompt = bool(call_kwargs.pop("add_generation_prompt", False))
            return_dict = bool(call_kwargs.pop("return_dict", False))
            rendered_text, token_ids = render_qwen4_prompt(
                tokenizer,
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                **call_kwargs,
            )
            token_ids = list(token_ids)
            if partial:
                suffix_ids = tokenizer.encode(_TURN_END)
                if suffix_ids and token_ids[-len(suffix_ids) :] == suffix_ids:
                    token_ids = token_ids[: -len(suffix_ids)]
                rendered_text = rendered_text.removesuffix(_TURN_END)
            if tokenize:
                if return_dict:
                    return {
                        "input_ids": token_ids,
                        "attention_mask": [1] * len(token_ids),
                    }
                return token_ids
            return TokenizedPrompt(rendered_text, token_ids)

        if render is None:
            if raw_instance_render is None:
                raise ValueError("Tokenizer does not expose apply_chat_template")
            token_ids = raw_instance_render(
                messages, tokenize=True, return_dict=False, **kwargs
            )
            if partial:
                token_ids = token_ids[: -len(tokenizer.encode(_TURN_END))]
            if tokenize:
                return token_ids
            text = raw_instance_render(messages, tokenize=False, **kwargs)
            if partial:
                text = text.removesuffix(_TURN_END)
            return TokenizedPrompt(text, token_ids)

        token_ids = render(
            tokenizer, messages, tokenize=True, return_dict=False, **kwargs
        )
        if partial:
            token_ids = token_ids[: -len(tokenizer.encode(_TURN_END))]
        if tokenize:
            return token_ids
        text = render(tokenizer, messages, tokenize=False, **kwargs)
        if partial:
            text = text.removesuffix(_TURN_END)
        return TokenizedPrompt(text, token_ids)

    bound = MethodType(apply_chat_template, target_tokenizer)
    apply_chat_template._is_qwen4_segment_chat = True
    try:
        target_tokenizer.apply_chat_template = bound
    except Exception:
        pass
    if processor is not None and processor is not target_tokenizer:
        processor.apply_chat_template = bound
    target_tokenizer.has_tool_calling = True
    target_tokenizer.tool_call_start = qwen3_coder.tool_call_start
    target_tokenizer.tool_call_end = qwen3_coder.tool_call_end
    target_tokenizer.tool_parser = qwen3_coder.parse_tool_call
