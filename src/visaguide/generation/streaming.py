"""Stream the "answer" field out of a JSON reply while the model is still writing it.

The answer comes back as structured JSON ({"answer": ..., "citations": [...],
"coverage": ...}), so the raw token stream is JSON text, not prose. Showing it to a
student as-is would print braces and escape sequences. AnswerStreamer is a small
incremental JSON scanner: it tracks string/escape state and nesting depth, finds the
top-level "answer" key, and passes the decoded characters of its value to a callback
as they arrive. Everything else (citations, coverage) is ignored here; the final
message is parsed and checked normally once the stream ends.

It never raises on odd input: the worst case is that nothing is streamed and the
user sees the answer when it's complete, as before.
"""

from collections.abc import Callable

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r",
            "t": "\t"}


class AnswerStreamer:
    def __init__(self, on_text: Callable[[str], None], key: str = "answer"):
        self.on_text = on_text
        self.key = key
        self.depth = 0
        self.in_str = False
        self.esc = False
        self.uni: str | None = None      # hex digits of a \uXXXX escape being read
        self.high: str | None = None     # pending high surrogate of a \u pair
        self.buf: list[str] = []         # current non-answer string (keys)
        self.last_string = ""
        self.current_key = ""
        self.after_colon = False
        self.streaming = False
        self.done = False

    def feed(self, chunk: str) -> None:
        out: list[str] = []
        for ch in chunk:
            self._step(ch, out)
        if out:
            self.on_text("".join(out))

    def _emit(self, c: str, out: list[str]) -> None:
        target = out if self.streaming else self.buf
        code = ord(c)
        if 0xD800 <= code < 0xDC00:
            self.high = c
            return
        if self.high is not None:
            if 0xDC00 <= code < 0xE000:
                c = chr(0x10000 + ((ord(self.high) - 0xD800) << 10) + (code - 0xDC00))
            self.high = None
        target.append(c)

    def _step(self, ch: str, out: list[str]) -> None:
        if self.in_str:
            if self.uni is not None:
                self.uni += ch
                if len(self.uni) == 4:
                    try:
                        self._emit(chr(int(self.uni, 16)), out)
                    except ValueError:
                        pass
                    self.uni = None
            elif self.esc:
                self.esc = False
                if ch == "u":
                    self.uni = ""
                else:
                    self._emit(_ESCAPES.get(ch, ch), out)
            elif ch == "\\":
                self.esc = True
            elif ch == '"':
                self.in_str = False
                if self.streaming:
                    self.streaming, self.done = False, True
                else:
                    self.last_string = "".join(self.buf)
            else:
                self._emit(ch, out)
            return

        if ch == '"':
            self.in_str, self.buf = True, []
            self.streaming = (self.depth == 1 and self.after_colon and not self.done
                              and self.current_key == self.key)
            self.after_colon = False
        elif ch in "{[":
            self.depth += 1
            self.after_colon = False
        elif ch in "}]":
            self.depth -= 1
        elif ch == ":" and self.depth == 1:
            self.current_key, self.after_colon = self.last_string, True
        elif ch == ",":
            self.after_colon = False
