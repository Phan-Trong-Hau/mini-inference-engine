"""Structured output (khối 18): JSON Schema (tập con) → automaton ký tự → mask token.

Ý tưởng: ràng buộc decoding — ở mỗi bước chỉ cho phép những token mà chuỗi ký tự của nó đi
được trên automaton từ trạng thái hiện tại; EOS chỉ được phép ở trạng thái chấp nhận. Mọi đầu ra
hoàn chỉnh vì thế là JSON hợp lệ THEO schema (không cần “thử lại”).

Tập con hỗ trợ (đủ cho trích xuất dữ liệu; mọi giới hạn để tự động hữu hạn và có cận độ dài):
  object  : properties theo đúng thứ tự khai báo, TẤT CẢ bắt buộc, không thuộc tính thêm
  string  : maxLength (mặc định 32, ≤ 256), ký tự ASCII in được trừ " và \\ (không escape);
            hoặc enum các chuỗi
  integer : tối đa 9 chữ số, có thể âm
  number  : phần nguyên ≤ 9 chữ số, phần thập phân tuỳ chọn ≤ 6 chữ số
  boolean, null
  array   : items (một schema), minItems/maxItems (maxItems ≤ 16)
JSON in gọn: không khoảng trắng. Bảo vệ (an ninh): schema ≤ 8 KiB JSON, độ sâu ≤ 4, ≤ 32 thuộc
tính mỗi object, tổng trạng thái ≤ 20 000 — vượt là ValueError (server trả 400).

Automaton: trạng thái "cấu trúc" có bảng chuyển {ký tự → trạng thái}; trạng thái "trong chuỗi"
lưu (r = số ký tự còn được phép, after = trạng thái sau dấu " đóng) — không cần một bảng 95 ký tự
cho mỗi vị trí. Dựng NGƯỢC: mỗi phần tử biết trước trạng thái tiếp theo (continuation).
"""

from __future__ import annotations

import json
from collections import OrderedDict

import numpy as np
import torch

MAX_SCHEMA_BYTES = 8192
MAX_DEPTH = 4
MAX_PROPS = 32
MAX_STATES = 20000
STR_OK = frozenset(chr(c) for c in range(32, 127)) - {'"', "\\"}


class _S:
    __slots__ = ("acc", "after", "r", "t")

    def __init__(self, t=None, acc=False, r=None, after=None):
        self.t = t if t is not None else {}  # ký tự → id trạng thái (cấu trúc)
        self.acc = acc
        self.r = r  # trạng thái trong chuỗi: số ký tự còn được phép
        self.after = after


class Grammar:
    def __init__(self, schema: dict):
        raw = json.dumps(schema, sort_keys=False, separators=(",", ":"))
        # khoá cache: chính nội dung schema (thứ tự thuộc tính có nghĩa). KHÔNG dùng id(self):
        # id của Grammar đã bị thu gom có thể được cấp lại cho Grammar khác → mask sai (bẫy)
        self.key = raw
        if len(raw) > MAX_SCHEMA_BYTES:
            raise ValueError(f"schema quá lớn ({len(raw)} > {MAX_SCHEMA_BYTES} byte)")
        self.states: list[_S] = []
        self._strs: dict[tuple[int, int], int] = {}
        end = self._new(_S(acc=True))
        self.start = self._value(schema, end, 0)
        self.max_chars = self._longest()

    # ---------- dựng ----------
    def _new(self, s: _S) -> int:
        if len(self.states) >= MAX_STATES:
            raise ValueError("schema sinh quá nhiều trạng thái")
        self.states.append(s)
        return len(self.states) - 1

    def _lit_union(self, words: list[str], cont: int) -> int:
        """Trie của các chuỗi, kết thúc ở cont."""
        root = self._new(_S())
        for w in words:
            cur = root
            for i, ch in enumerate(w):
                last = i == len(w) - 1
                nxt = self.states[cur].t.get(ch)
                if last:
                    if nxt is not None and nxt != cont:
                        raise ValueError("enum mơ hồ (một giá trị là tiền tố của giá trị khác)")
                    self.states[cur].t[ch] = cont
                else:
                    if nxt is None or nxt == cont:
                        nxt = self._new(_S())
                        self.states[cur].t[ch] = nxt
                    cur = nxt
        return root

    def _str_state(self, r: int, after: int) -> int:
        key = (r, after)
        if key not in self._strs:
            self._strs[key] = self._new(_S(r=r, after=after))
        return self._strs[key]

    def _digits(self, max_digits: int, cont: int, frac: int = 0) -> int:
        """[1-9][0-9]{0,max-1} | 0, rồi (nếu frac) ('.' [0-9]{1,frac})?, rồi tới cont.
        Kết thúc số không có ký tự riêng: trạng thái “đã có ≥ 1 chữ số” CHÉP bảng chuyển và cờ
        chấp nhận của cont (cont luôn là trạng thái cấu trúc)."""
        c = self.states[cont]

        def ending(extra: dict) -> int:
            s = _S(t={**c.t, **extra}, acc=c.acc)
            return self._new(s)
        frac_start = None
        if frac:
            # .d{1,frac}
            nxt = None
            for i in range(frac, 0, -1):
                t = {str(d): nxt for d in range(10)} if nxt is not None else {}
                nxt = ending(t)
            first = nxt
            frac_start = self._new(_S(t={str(d): first for d in range(10)}))
        dot = {".": frac_start} if frac_start is not None else {}
        nxt = None
        for i in range(max_digits - 1, 0, -1):  # đã có i chữ số (i ≥ 1)
            t = dict(dot)
            if nxt is not None:
                t.update({str(d): nxt for d in range(10)})
            nxt = ending(t)
        after_first = ending({**dot, **({str(d): nxt for d in range(10)} if nxt is not None
                                         else {})})
        zero = ending(dict(dot))
        st = {str(d): after_first for d in range(1, 10)}
        st["0"] = zero
        return self._new(_S(t=st))

    def _value(self, sc: dict, cont: int, depth: int) -> int:
        if not isinstance(sc, dict):
            raise ValueError("schema phải là object")  # noqa: TRY004 — ValueError → HTTP 400
        if depth > MAX_DEPTH:
            raise ValueError(f"schema sâu quá {MAX_DEPTH}")
        if "enum" in sc:
            vals = sc["enum"]
            if not vals or not all(isinstance(v, str) and set(v) <= STR_OK and len(v) <= 64
                                   for v in vals) or len(vals) > 64:
                raise ValueError("enum: 1–64 chuỗi ASCII in được, ≤ 64 ký tự, không \" \\")
            return self._lit_union([f'"{v}"' for v in vals], cont)
        ty = sc.get("type")
        if ty == "string":
            n = int(sc.get("maxLength", 32))
            if not 0 <= n <= 256:
                raise ValueError("maxLength phải trong 0..256")
            return self._lit_union(['"'], self._str_state(n, cont))
        if ty == "integer":
            body = self._digits(9, cont)
            return self._new(_S(t={**self.states[body].t, "-": body}))
        if ty == "number":
            body = self._digits(9, cont, frac=6)
            return self._new(_S(t={**self.states[body].t, "-": body}))
        if ty == "boolean":
            return self._lit_union(["true", "false"], cont)
        if ty == "null":
            return self._lit_union(["null"], cont)
        if ty == "array":
            lo, hi = int(sc.get("minItems", 0)), int(sc.get("maxItems", 8))
            if not 0 <= lo <= hi <= 16:
                raise ValueError("cần 0 ≤ minItems ≤ maxItems ≤ 16")
            item = sc.get("items")
            if item is None:
                raise ValueError("array cần items")
            close = self._lit_union(["]"], cont)
            # after[i] = vừa xong phần tử thứ i (1-based)
            nxt_item = None
            after = None
            for i in range(hi, 0, -1):
                t = {}
                if i >= lo:
                    t["]"] = cont
                if i < hi:
                    t[","] = nxt_item
                after = self._new(_S(t=t))
                nxt_item = self._value(item, after, depth + 1)
            first = nxt_item if hi > 0 else None
            t = {}
            if lo == 0:
                t["]"] = cont
            if first is not None:
                t.update(self.states[first].t)
            del close
            return self._new(_S(t={"[": self._new(_S(t=t))}))
        if ty == "object":
            props = sc.get("properties", {})
            if not isinstance(props, dict) or len(props) > MAX_PROPS:
                raise ValueError(f"object: properties là dict ≤ {MAX_PROPS} khoá")
            for k in props:
                if not (isinstance(k, str) and 0 < len(k) <= 64 and set(k) <= STR_OK):
                    raise ValueError(f"tên thuộc tính không hợp lệ: {k!r}")
            keys = list(props)
            nxt = self._lit_union(["}"], cont)
            for i in range(len(keys) - 1, -1, -1):
                v = self._value(props[keys[i]], nxt, depth + 1)
                prefix = ("{" if i == 0 else ",") + f'"{keys[i]}":'
                nxt = self._lit_union([prefix], v)
            if not keys:
                nxt = self._lit_union(["{"], nxt)
            return nxt
        raise ValueError(f"kiểu không hỗ trợ: {ty!r}")

    # ---------- chạy ----------
    def step(self, s: int, ch: str) -> int | None:
        st = self.states[s]
        if st.r is not None:
            if ch == '"':
                return st.after
            if ch in STR_OK and st.r > 0:
                return self._str_state(st.r - 1, st.after)
            return None
        return st.t.get(ch)

    def walk(self, s: int, text: str) -> int | None:
        for ch in text:
            s = self.step(s, ch)
            if s is None:
                return None
        return s

    def accepting(self, s: int) -> bool:
        return self.states[s].acc

    def _longest(self) -> int:
        """Số ký tự tối đa của mọi đầu ra (automaton không chu trình) — cận cho max_tokens."""
        memo: dict[int, int] = {}

        def lg(s):
            if s in memo:
                return memo[s]
            st = self.states[s]
            if st.r is not None:
                v = st.r + 1 + lg(st.after)
            else:
                v = max((1 + lg(n) for n in st.t.values()), default=0)
            memo[s] = v
            return v
        import sys

        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 100000))
        try:
            return lg(self.start)
        finally:
            sys.setrecursionlimit(old)


class TokenMasker:
    """Mask token theo trạng thái, dùng chung cho mọi Grammar cùng tokenizer. Mask lưu trên GPU,
    tính lười cho trạng thái lần đầu gặp và giữ trong cache (theo (grammar, state))."""

    def __init__(self, tokenizer, vocab_size: int, eos_ids, device):
        self.V = vocab_size
        self.device = device
        self.eos = list(eos_ids)
        n_tok = tokenizer.vocab_size
        strs = []
        for i in range(n_tok):
            s = tokenizer.decode([i])
            # chỉ token ASCII in được trọn vẹn (byte-level BPE có token nửa ký tự UTF-8)
            strs.append(s if s and all(32 <= ord(c) < 127 for c in s) else None)
        self.strs = strs
        self.by_first: dict[str, list[int]] = {}
        lens = np.zeros(vocab_size, dtype=np.int32)
        plain = np.zeros(vocab_size, dtype=bool)  # toàn ký tự được phép trong chuỗi
        quote_tok = []
        for i, s in enumerate(strs):
            if s is None:
                continue
            self.by_first.setdefault(s[0], []).append(i)
            lens[i] = len(s)
            if set(s) <= STR_OK:
                plain[i] = True
            elif '"' in s:
                quote_tok.append(i)
        self.lens, self.plain = lens, plain
        self.quote_tok = quote_tok
        # LRU có giới hạn: mỗi mask là V byte trên GPU (152 KB) — không giới hạn thì một client
        # gửi nhiều schema khác nhau làm đầy VRAM
        self.cache: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.max_cached = 256

    def mask(self, g: Grammar, s: int) -> torch.Tensor:
        key = (g.key, s)
        m = self.cache.get(key)
        if m is not None:
            self.cache.move_to_end(key)
            return m
        ok = np.zeros(self.V, dtype=bool)
        st = g.states[s]
        if st.r is not None:
            # trong chuỗi: token toàn ký tự thường dài ≤ r; hoặc token chứa " đóng chuỗi tại
            # vị trí ≤ r và phần sau đi được từ trạng thái sau chuỗi
            ok |= self.plain & (self.lens <= st.r) & (self.lens > 0)
            cands = self.quote_tok
        else:
            cands = [i for ch in st.t for i in self.by_first.get(ch, ())]
        for i in cands:
            if g.walk(s, self.strs[i]) is not None:
                ok[i] = True
        if g.accepting(s):
            ok[self.eos] = True
        m = torch.from_numpy(ok).to(self.device)
        self.cache[key] = m
        if len(self.cache) > self.max_cached:
            self.cache.popitem(last=False)
        return m

    def advance(self, g: Grammar, s: int, tok: int) -> int | None:
        if tok in self.eos:
            return s if g.accepting(s) else None
        t = self.strs[tok]
        return None if t is None else g.walk(s, t)


def validate(value, sc: dict) -> bool:
    """Kiểm một giá trị JSON có đúng schema (tập con ở trên) — dùng trong test."""
    if "enum" in sc:
        return value in sc["enum"]
    ty = sc.get("type")
    if ty == "string":
        return isinstance(value, str) and len(value) <= int(sc.get("maxLength", 32))
    if ty == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if ty == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if ty == "boolean":
        return isinstance(value, bool)
    if ty == "null":
        return value is None
    if ty == "array":
        return (isinstance(value, list) and int(sc.get("minItems", 0)) <= len(value)
                <= int(sc.get("maxItems", 8)) and all(validate(v, sc["items"]) for v in value))
    if ty == "object":
        props = sc.get("properties", {})
        return (isinstance(value, dict) and list(value) == list(props)
                and all(validate(value[k], props[k]) for k in props))
    return False
