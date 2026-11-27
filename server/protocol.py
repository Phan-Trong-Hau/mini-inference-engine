"""Schema request/response kiểu OpenAI và kiểm tham số (khối 7).

Nguyên tắc (SPEC mục 5): tham số không hỗ trợ → 400, KHÔNG lặng lẽ bỏ qua. Pydantic với
`extra="forbid"`: trường lạ (tools, functions, logit_bias, ...) cũng thành 400. Trường được
OpenAI định nghĩa nhưng ta không làm được (n > 1, logprobs, penalty ≠ 0) được khai báo để báo
lỗi rõ ràng thay vì “trường lạ”.

Giới hạn chống lạm dụng (bảo mật): độ dài từng chuỗi, số message, số chuỗi dừng, khoảng giá trị
của mọi số. Giới hạn kích thước body nằm ở middleware (server/app.py).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TEXT_CHARS = 200_000  # một prompt/message; tokenizer chạy trong thread pool nhưng vẫn tốn CPU
MAX_MESSAGES = 256
MAX_STOP = 4
MAX_STOP_CHARS = 64
MAX_SEED = 2**63 - 1


class UnsupportedParam(ValueError):
    def __init__(self, param: str, msg: str):
        super().__init__(msg)
        self.param = param


class TextPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["text"]
    text: str = Field(max_length=MAX_TEXT_CHARS)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart] | None = None
    name: str | None = Field(default=None, max_length=64)

    @field_validator("content")
    @classmethod
    def _len(cls, v):
        if isinstance(v, str) and len(v) > MAX_TEXT_CHARS:
            raise ValueError(f"content dài quá {MAX_TEXT_CHARS} ký tự")
        return v


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class _Common(BaseModel):
    """Trường chung của /v1/chat/completions và /v1/completions."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(max_length=256)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0, le=1_000_000)  # mở rộng (SPEC: top_k*)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    user: str | None = Field(default=None, max_length=256)  # chỉ để ghi log; không ảnh hưởng
    ignore_eos: bool = False  # mở rộng cho benchmark (như vLLM)
    # Khai báo để báo 400 rõ ràng (OpenAI có, ta chưa làm):
    n: int = 1
    logprobs: bool | int | None = None
    top_logprobs: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict | None = None
    response_format: dict | None = None
    tools: list | None = None
    tool_choice: str | dict | None = None
    functions: list | None = None
    function_call: str | dict | None = None
    best_of: int | None = None
    echo: bool = False
    suffix: str | None = None
    parallel_tool_calls: bool | None = None

    @field_validator("stop")
    @classmethod
    def _stop(cls, v):
        if v is None:
            return ()
        v = [v] if isinstance(v, str) else v
        if len(v) > MAX_STOP:
            raise ValueError(f"tối đa {MAX_STOP} chuỗi dừng")
        for s in v:
            if not s or len(s) > MAX_STOP_CHARS:
                raise ValueError(f"chuỗi dừng phải dài 1..{MAX_STOP_CHARS} ký tự")
        return tuple(v)

    @model_validator(mode="after")
    def _unsupported(self):
        bad = [("n", self.n != 1, "chỉ hỗ trợ n=1"),
               ("logprobs", bool(self.logprobs), "logprobs chưa hỗ trợ"),
               ("top_logprobs", self.top_logprobs is not None, "top_logprobs chưa hỗ trợ"),
               ("presence_penalty", self.presence_penalty != 0, "penalty chưa hỗ trợ"),
               ("frequency_penalty", self.frequency_penalty != 0, "penalty chưa hỗ trợ"),
               ("logit_bias", bool(self.logit_bias), "logit_bias chưa hỗ trợ"),
               ("response_format", self.response_format not in (None, {"type": "text"}),
                "response_format chỉ hỗ trợ {'type': 'text'} (JSON: khối 18)"),
               ("tools", bool(self.tools), "tool calling ngoài phạm vi (SPEC mục 8)"),
               ("tool_choice", self.tool_choice not in (None, "none"), "tool calling ngoài phạm vi"),
               ("functions", bool(self.functions), "function calling ngoài phạm vi"),
               ("function_call", self.function_call not in (None, "none"), "ngoài phạm vi"),
               ("best_of", self.best_of not in (None, 1), "best_of chưa hỗ trợ"),
               ("echo", self.echo, "echo chưa hỗ trợ"),
               ("suffix", self.suffix is not None, "suffix chưa hỗ trợ"),
               ("parallel_tool_calls", bool(self.parallel_tool_calls), "ngoài phạm vi")]
        for param, cond, msg in bad:
            if cond:
                raise UnsupportedParam(param, msg)
        if self.stream_options is not None and not self.stream:
            raise UnsupportedParam("stream_options", "stream_options chỉ dùng khi stream=true")
        return self

    @property
    def requested_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class ChatRequest(_Common):
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)

    def as_dicts(self) -> list[dict]:
        out = []
        for m in self.messages:
            c = m.content
            if isinstance(c, list):
                c = "".join(p.text for p in c)
            out.append({"role": m.role, "content": c or ""})
        return out


class CompletionRequest(_Common):
    # chỉ chuỗi: prompt dạng mảng token ID / nhiều prompt chưa hỗ trợ (→ 400 qua kiểu)
    prompt: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


def error_body(message: str, type_: str = "invalid_request_error", param: str | None = None,
               code: str | None = None) -> dict:
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}
