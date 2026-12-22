import ast
import io
import json
import re
import tokenize
import tomllib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from tools.files import listed_problems, python_files
from tools.suppressions import SUPPRESSION

KINDS = ("why", "outside", "shown")
ACCEPTED = "tools/allowed_prose.toml"
_KIND_NAMES = f"{', '.join(KINDS[:-1])} or {KINDS[-1]}"
_LEADING = re.compile(r"^[\s#:;,\-\u2013\u2014]+")


def said(source: str) -> list[str]:
    return [*_comments(source), *_docstrings(source)]


def _comments(source: str) -> list[str]:
    blocks: list[list[str]] = []
    previous: tuple[int, int] | None = None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        row, column = token.start
        text = _comment_text(token.string)
        alone = not token.line[:column].strip()
        if text and alone and previous == (row - 1, column):
            blocks[-1].append(text)
        elif text:
            blocks.append([text])
        previous = (row, column) if text and alone else None
    return [_one_line(" ".join(block)) for block in blocks]


def _comment_text(comment: str) -> str:
    if comment.startswith("#!"):
        return ""
    return _LEADING.sub("", SUPPRESSION.sub("", comment)).strip()


def _docstrings(source: str) -> list[str]:
    return [
        _one_line(node.value.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def found_prose(root: Path, files: Iterable[Path]) -> Counter[tuple[str, str]]:
    return Counter(
        (path.relative_to(root).as_posix(), text)
        for path in files
        for text in said(path.read_text(encoding="utf-8"))
    )


def accepted_prose(text: str) -> Counter[tuple[str, str]]:
    return Counter(
        (path, _one_line(accepted))
        for path, kinds in tomllib.loads(text).items()
        for accepted in _texts(path, kinds)
    )


def _texts(path: str, kinds: object) -> Iterator[str]:
    if not isinstance(kinds, Mapping):
        msg = f"{ACCEPTED}: {path} must be a table of kinds."
        raise TypeError(msg)
    if not kinds:
        msg = f"{ACCEPTED}: {path} lists no text; delete it."
        raise ValueError(msg)
    for kind, texts in kinds.items():
        if kind not in KINDS:
            msg = f"{ACCEPTED}: {path}: '{kind}' is not a kind of prose; use {_KIND_NAMES}."
            raise ValueError(msg)
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            msg = f"{ACCEPTED}: {path}: {kind} must be a list of texts."
            raise TypeError(msg)
        if not texts:
            msg = f"{ACCEPTED}: {path}: {kind} lists no text; delete it."
            raise ValueError(msg)
        yield from texts


def compare_prose(
    found: Mapping[tuple[str, str], int], accepted: Mapping[tuple[str, str], int]
) -> list[str]:
    return listed_problems(found, accepted, _unaccepted, _stale)


def _unaccepted(path: str, text: str, count: int) -> str:
    return (
        f"{path}: {_quoted(text)} x{count} is not accepted in {ACCEPTED}: say it in the code (a "
        "name, a type, a test or a check) or delete it; accept only what neither can say, under "
        f"its kind ({_KIND_NAMES})."
    )


def _stale(path: str, text: str, found: int, accepted: int) -> str:
    return f"{ACCEPTED}: {path} has {found} of {_quoted(text)}, not {accepted}; update the entry."


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def prose(root: Path) -> list[str]:
    accepted = accepted_prose((root / ACCEPTED).read_text(encoding="utf-8"))
    return compare_prose(found_prose(root, python_files(root)), accepted)
