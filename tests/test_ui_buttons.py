import ast

from repo_files import ROOT

UI = ROOT / "src" / "pyscribe" / "ui"
_BUTTONS = {"button", "dropdown_button"}


_HELPERS = {"text_button"}


def _is_button_call(func: ast.expr) -> bool:
    if isinstance(func, ast.Attribute):
        return func.attr in _BUTTONS
    return isinstance(func, ast.Name) and func.id in _HELPERS


def _text_button(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and _is_button_call(node.func)
        and bool(node.args)
        and not (isinstance(node.args[0], ast.Constant) and node.args[0].value in {"", None})
    )


def _receiver_makes_text_button(node: ast.expr, named: set[str]) -> bool:
    while True:
        if _text_button(node) or ast.unparse(node) in named:
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            return False


def borderless_text_buttons(source: str) -> list[int]:
    tree = ast.parse(source)
    named = {
        ast.unparse(target)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and _text_button(node.value)
        for target in node.targets
    }
    found = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "props"
            and _receiver_makes_text_button(node.func.value, named)
        ):
            continue
        texts = [a.value for a in node.args if isinstance(a, ast.Constant)]
        if any("flat" in str(text).split() for text in texts):
            found.append(node.lineno)
    return found


def test_a_flat_text_button_is_found_however_it_is_written() -> None:
    source = (
        'ui.button("Save").props("flat no-caps")\n'
        'ui.button("Save", icon="save").mark("x").props("outline")\n'
        'ui.button(icon="close").props("flat round")\n'
        'self.stop = ui.button("Stop")\n'
        'self.stop.props("flat")\n'
        'ui.dropdown_button("Copy", split=True).props("no-caps flat")\n'
        'ui.button(text).props("unelevated")\n'
        'text_button("Save").props("flat")\n'
        'self.keep = text_button("Keep")\n'
        'self.keep.props("flat")\n'
    )

    assert borderless_text_buttons(source) == [1, 5, 6, 8, 10]


def test_no_button_with_a_text_is_flat() -> None:
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted(UI.rglob("*.py"))
        for line in borderless_text_buttons(path.read_text(encoding="utf-8"))
    ]

    assert found == [], f"give these an 'outline' (or 'unelevated' for the main action): {found}"
