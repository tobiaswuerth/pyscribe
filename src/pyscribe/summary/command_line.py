# POSIX follows its shell (shlex). On Windows no shell is in the way: a program splits its own
# command line, by the rules of Microsoft's C runtime, which these follow. An unclosed quote is a
# mistake on either, and refused.

import os
import shlex

_BLANKS = " \t"
UNCLOSED = "No closing quotation"


def split_command(line: str, *, windows: bool = os.name == "nt") -> list[str]:
    return _WindowsWords(line).split() if windows else shlex.split(line)


class _WindowsWords:
    def __init__(self, line: str) -> None:
        self._line = line
        self._at = 0

    def split(self) -> list[str]:
        if not self._skip_blanks():
            return []
        argv = [self._program()]
        while self._skip_blanks():
            argv.append(self._argument())
        return argv

    def _skip_blanks(self) -> bool:
        while self._at < len(self._line) and self._line[self._at] in _BLANKS:
            self._at += 1
        return self._at < len(self._line)

    def _program(self) -> str:
        """Quotes group it; its backslashes are only path separators."""
        line = self._line
        if line[self._at] == '"':
            end = line.find('"', self._at + 1)
            if end < 0:
                raise ValueError(UNCLOSED)
            name, self._at = line[self._at + 1 : end], end + 1
            return name
        start = self._at
        while self._at < len(line) and line[self._at] not in _BLANKS:
            self._at += 1
        return line[start : self._at]

    def _argument(self) -> str:
        """Quotes group blanks into it, and "" inside quotes is a quote."""
        line, parts, quoted = self._line, list[str](), False
        while self._at < len(line) and (quoted or line[self._at] not in _BLANKS):
            char = line[self._at]
            if char == "\\":
                parts.append(self._backslashes())
            elif char == '"' and quoted and line.startswith('""', self._at):
                parts.append('"')
                self._at += 2
            else:
                quoted ^= char == '"'
                parts.append("" if char == '"' else char)
                self._at += 1
        if quoted:
            raise ValueError(UNCLOSED)
        return "".join(parts)

    def _backslashes(self) -> str:
        """Before a quote, a pair is one, and an odd one makes it a character."""
        start = self._at
        while self._at < len(self._line) and self._line[self._at] == "\\":
            self._at += 1
        count = self._at - start
        if not self._line.startswith('"', self._at):
            return "\\" * count
        if count % 2:
            self._at += 1
            return "\\" * (count // 2) + '"'
        return "\\" * (count // 2)
