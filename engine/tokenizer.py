"""Tokenizer + chat template ChatML của Qwen2.5 + giải mã tăng dần cho streaming.

An toàn (lỗi bảo mật #1, khối 3): token đặc biệt (`<|im_start|>`, `<|im_end|>`) chỉ được tạo
từ **ID**, không bao giờ từ chuỗi. Văn bản do người dùng gửi luôn được encode với
`encode_special_tokens=True`, nên chuỗi "<|im_start|>" trong nội dung chỉ là các ký tự thường
và không thể mở một lượt hội thoại mới (giả vai system/assistant).
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
ROLES = ("system", "user", "assistant")


class ChatTokenizer:
    def __init__(self, path: Path):
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        # Văn bản → token thường, kể cả khi chứa chuỗi trùng tên token đặc biệt.
        self.tok.encode_special_tokens = True
        added = self.tok.get_added_tokens_decoder()
        self.special_ids = {i for i, t in added.items() if t.special}
        self.im_start = self._special("<|im_start|>")
        self.im_end = self._special("<|im_end|>")

    def _special(self, s: str) -> int:
        i = self.tok.token_to_id(s)
        if i is None or i not in self.special_ids:
            raise ValueError(f"tokenizer không có token đặc biệt {s}")
        return i

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        """Văn bản thuần → ID. Không bao giờ sinh token đặc biệt."""
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    @staticmethod
    def _content(m: dict) -> str:
        content = m.get("content")
        if content is None:
            return ""
        if isinstance(content, list):  # dạng [{"type":"text","text":...}]
            parts = []
            for c in content:
                if not isinstance(c, dict) or c.get("type") != "text":
                    raise ValueError("chỉ hỗ trợ phần nội dung type=text")
                parts.append(str(c.get("text", "")))
            return "".join(parts)
        if not isinstance(content, str):
            raise ValueError("content phải là chuỗi hoặc danh sách phần text")  # noqa: TRY004 (API trả 400)
        return content

    def _messages(self, messages: list[dict]) -> list[tuple[str, str]]:
        out = []
        if not messages or messages[0].get("role") != "system":
            out.append(("system", DEFAULT_SYSTEM))
        for m in messages:
            role = m.get("role")
            if role not in ROLES:
                raise ValueError(f"role không hỗ trợ: {role!r}")
            out.append((role, self._content(m)))
        return out

    def encode_chat(self, messages: list[dict]) -> list[int]:
        """ChatML dựng từ ID:

        [im_start] enc("role\\ncontent") [im_end] enc("\\n") ... [im_start] enc("assistant\\n")

        Với nội dung bình thường, kết quả trùng từng token với `apply_chat_template` của HF
        (test_chat_template_matches_hf): token đặc biệt vốn là ranh giới tách của tokenizer, nên
        encode từng đoạn giữa chúng cho cùng kết quả với encode cả chuỗi.
        """
        ids: list[int] = []
        nl = self.encode("\n")
        for role, content in self._messages(messages):
            ids.append(self.im_start)
            ids += self.encode(f"{role}\n{content}")
            ids.append(self.im_end)
            ids += nl
        ids.append(self.im_start)
        ids += self.encode("assistant\n")
        return ids

    def render_chat(self, messages: list[dict]) -> str:
        """Chuỗi ChatML chỉ để hiển thị/so sánh. KHÔNG encode chuỗi này (xem encode_chat)."""
        out = [f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in self._messages(messages)]
        return "".join(out) + "<|im_start|>assistant\n"


class IncrementalDecoder:
    """Trả phần chữ mới sau mỗi token, chi phí O(1) mỗi token.

    BPE mức byte: một ký tự UTF-8 (tiếng Việt có dấu, emoji) có thể bị chia qua nhiều token, và
    decode một token đơn lẻ có thể ra "�". Ta giữ hai mốc: `prefix` (đầu cửa sổ ngữ cảnh) và
    `read` (đã phát tới đâu). Mỗi lần: decode ids[prefix:read] và ids[prefix:]; phần chữ mới là
    hiệu hai chuỗi. Nếu phần mới kết thúc bằng "�" (ký tự chưa đủ byte) thì chờ token sau.
    Decode kèm vài token ngữ cảnh phía trước vì một số tokenizer thêm/bớt khoảng trắng tuỳ ngữ
    cảnh.
    """

    def __init__(self, tok: ChatTokenizer):
        self.tok = tok
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        before = self.tok.decode(self.ids[self.prefix:self.read])
        after = self.tok.decode(self.ids[self.prefix:])
        if len(after) <= len(before) or after.endswith("�"):
            return ""
        new = after[len(before):]
        self.prefix = self.read
        self.read = len(self.ids)
        return new


class StopChecker:
    """Phát hiện chuỗi dừng, kể cả khi nó vắt qua nhiều token.

    Không được gửi cho client phần chữ có thể là đầu của một chuỗi dừng: giữ lại hậu tố dài nhất
    của văn bản trùng với tiền tố của một chuỗi dừng nào đó. Ví dụ stop="</s>", văn bản đang là
    "abc</" → chỉ phát "abc", giữ "</" chờ token sau.
    """

    def __init__(self, stops: tuple[str, ...]):
        self.stops = tuple(s for s in stops if s)
        self.text = ""  # toàn bộ văn bản sinh ra (đã cắt ở chuỗi dừng nếu gặp)
        self.emitted = 0
        self.stopped = False

    def _holdback(self) -> int:
        best = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.text)), best, -1):
                if self.text.endswith(s[:k]):
                    best = k
                    break
        return best

    def push(self, piece: str) -> tuple[str, bool]:
        """Thêm chữ mới; trả (phần được phép gửi, đã gặp chuỗi dừng?)."""
        start = max(0, len(self.text) - max((len(s) for s in self.stops), default=0))
        self.text += piece
        hit = -1
        for s in self.stops:
            k = self.text.find(s, start)
            if k != -1 and (hit == -1 or k < hit):
                hit = k
        if hit != -1:
            self.stopped = True
            self.text = self.text[:hit]
            out = self.text[self.emitted:]
            self.emitted = len(self.text)
            return out, True
        safe = len(self.text) - self._holdback()
        out = self.text[self.emitted:safe] if safe > self.emitted else ""
        self.emitted = max(self.emitted, safe)
        return out, False

    def flush(self) -> str:
        """Khi kết thúc không vì chuỗi dừng: gửi nốt phần đang giữ lại."""
        out = self.text[self.emitted:]
        self.emitted = len(self.text)
        return out
