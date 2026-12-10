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
        "Value",
        "Array",
        "Pool",
    }
)
"""What multiprocessing builds on named semaphores, which Python's garbage collector releases at a
moment of its own: inside a call into the resource tracker that breaks it (ReentrantCallError)."""
MULTIPROCESSING = "multiprocessing"
ON_THREADS = "multiprocessing.dummy"


def _from_multiprocessing(module: str) -> bool:
    path = f"{module}."
    return path.startswith(f"{MULTIPROCESSING}.") and not path.startswith(f"{ON_THREADS}.")


def _holds_a_semaphore(call: ast.Call, imported: Mapping[str, str]) -> bool:
    function = call.func
    if isinstance(function, ast.Name):
        module, _, name = imported.get(function.id, "").rpartition(".")
        return name in HOLDERS and _from_multiprocessing(module)
    if not (isinstance(function, ast.Attribute) and function.attr in HOLDERS):
        return False
    head, dot, rest = ast.unparse(function.value).partition(".")
    if head not in imported:
        return True  # a name of the module's own, taken for a multiprocessing context
    return _from_multiprocessing(imported[head] + dot + rest)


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
