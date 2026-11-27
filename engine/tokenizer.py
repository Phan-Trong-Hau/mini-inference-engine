"""Tokenizer + chat template ChatML của Qwen2.5 + giải mã tăng dần cho streaming."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class ChatTokenizer:
    def __init__(self, path: Path):
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_chat(self, messages: list[dict]) -> list[int]:
        # TODO khối 3: lỗi bảo mật #1, nội dung chứa <|im_start|> thành token đặc biệt thật
        return self.encode(self.render_chat(messages))

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    @staticmethod
    def render_chat(messages: list[dict]) -> str:
        out = []
        if not messages or messages[0].get("role") != "system":
            out.append(f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n")
        for m in messages:
            role = m.get("role")
            if role not in ("system", "user", "assistant"):
                raise ValueError(f"role không hỗ trợ: {role}")
            content = m.get("content")
            if isinstance(content, list):  # dạng [{"type":"text","text":...}]
                content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            out.append(f"<|im_start|>{role}\n{content or ''}<|im_end|>\n")
        out.append("<|im_start|>assistant\n")
        return "".join(out)


class IncrementalDecoder:
    """Trả phần chữ mới sau mỗi token; giữ lại khi đang dở một ký tự UTF-8."""

    def __init__(self, tok: ChatTokenizer):
        self.tok = tok
        self.ids: list[int] = []
        self.emitted = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        new = text[self.emitted:]
        self.emitted = len(text)
        return new
