# SPDX-License-Identifier: Apache-2.0
from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt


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
    if raw_render is None:
        raw_render = getattr(processor, "apply_chat_template", None)

    from omlx.adapter.qwen4 import is_qwen4_native_tokenizer, render_qwen4_prompt

    def apply_chat_template(
        messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        if continue_final_message:
            raise InvalidRequestError(
                "This model cannot continue a partial assistant message.",
                field="messages",
            )
        if is_qwen4_native_tokenizer(target_tokenizer):
            call_kwargs = dict(kwargs)
            tools = call_kwargs.pop("tools", None)
            add_generation_prompt = bool(call_kwargs.pop("add_generation_prompt", False))
            return_dict = bool(call_kwargs.pop("return_dict", False))
            rendered_text, token_ids = render_qwen4_prompt(
                target_tokenizer,
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                **call_kwargs,
            )
            if tokenize:
                if return_dict:
                    return {
                        "input_ids": list(token_ids),
                        "attention_mask": [1] * len(token_ids),
                    }
                return list(token_ids)
            return TokenizedPrompt(rendered_text, token_ids)

        if raw_render is None:
            raise ValueError("Tokenizer does not expose apply_chat_template")
        token_ids = raw_render(messages, tokenize=True, return_dict=False, **kwargs)
        if tokenize:
            return token_ids
        return TokenizedPrompt(raw_render(messages, tokenize=False, **kwargs), token_ids)

    apply_chat_template._is_qwen4_segment_chat = True
    try:
        target_tokenizer.apply_chat_template = apply_chat_template
    except Exception:
        pass

    if processor is not None and processor is not target_tokenizer:
        processor.apply_chat_template = apply_chat_template
    target_tokenizer.has_tool_calling = True
    target_tokenizer.tool_call_start = qwen3_coder.tool_call_start
    target_tokenizer.tool_call_end = qwen3_coder.tool_call_end
    target_tokenizer.tool_parser = qwen3_coder.parse_tool_call
