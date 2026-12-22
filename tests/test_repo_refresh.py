import ast

from repo_files import ROOT


def _takes_arguments(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    signature = function.args
    named = [*signature.posonlyargs, *signature.args, *signature.kwonlyargs]
    return bool(signature.vararg or signature.kwarg or [a for a in named if a.arg != "self"])


def test_what_is_drawn_again_takes_no_arguments() -> None:
    """NiceGUI's refresh() without arguments draws with those of the last call, not the defaults."""
    refreshable = [
        (f"{path.relative_to(ROOT).as_posix()}:{node.lineno} {node.name}", _takes_arguments(node))
        for path in sorted((ROOT / "src").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and any("refreshable" in ast.unparse(decorator) for decorator in node.decorator_list)
    ]

    assert len(refreshable) > 1
    assert [name for name, takes in refreshable if takes] == []
