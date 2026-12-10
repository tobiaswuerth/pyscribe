import ast
from collections.abc import Mapping
from pathlib import Path

from tools.files import read_sources
from tools.imports import imported_names

CHECKED = ("src", "tests", "tools", "scripts", "hardware", "noxfile.py")
HOLDERS = frozenset(
    {
        "Queue",
        "SimpleQueue",
        "JoinableQueue",
        "Lock",
        "RLock",
        "Semaphore",
        "BoundedSemaphore",
        "Condition",
        "Event",
        "Barrier",
    }
)
"""What multiprocessing builds on named semaphores, which Python's garbage collector releases at a
moment of its own: inside a call into the resource tracker that breaks it (ReentrantCallError)."""
WITHOUT_SEMAPHORES = frozenset({"threading", "queue", "asyncio"})


def _maker(call: ast.Call, imported: Mapping[str, str]) -> str | None:
    function = call.func
    if isinstance(function, ast.Attribute) and function.attr in HOLDERS:
        owner = ast.unparse(function.value)
        return imported.get(owner, owner)
    if isinstance(function, ast.Name):
        module, _, name = imported.get(function.id, "").rpartition(".")
        return module if name in HOLDERS else None
    return None


def _holds_a_semaphore(call: ast.Call, imported: Mapping[str, str]) -> bool:
    maker = _maker(call, imported)
    return maker is not None and maker.split(".")[0] not in WITHOUT_SEMAPHORES


def semaphore_holders(sources: Mapping[str, str]) -> list[str]:
    found = []
    for name, source in sorted(sources.items()):
        tree = ast.parse(source)
        imported = imported_names(tree)
        found += [
            f"{name}:{node.lineno} {ast.unparse(node.func)} makes a multiprocessing object that "
            "holds a named semaphore; pass data between processes through "
            "context.Pipe(duplex=False) instead."
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _holds_a_semaphore(node, imported)
        ]
    return found


def semaphores(root: Path) -> list[str]:
    return semaphore_holders(read_sources(root, CHECKED))
