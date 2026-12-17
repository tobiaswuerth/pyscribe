import ast

from repo_files import ROOT

BY_ID = {
    ("os", "kill"),
    ("os", "killpg"),
    ("os", "pidfd_open"),
    ("signal", "pidfd_send_signal"),
    ("_winapi", "OpenProcess"),
    ("_winapi", "TerminateProcess"),
}


def processes_acted_on_by_id(source: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and (node.func.value.id, node.func.attr) in BY_ID
    ]


def test_a_call_that_acts_on_a_process_by_its_id_is_found() -> None:
    source = (
        "os.kill(pid, signal.SIGTERM)\n"
        "monkeypatch.setattr(os, 'kill', record)\n"
        "_winapi.OpenProcess(1, False, pid)\n"
        "process.kill()\n"
    )

    assert processes_acted_on_by_id(source) == [1, 3]


def test_tests_act_on_a_process_only_through_a_reference_the_system_keeps() -> None:
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        if path.name != "hang_guards.py"
        for line in processes_acted_on_by_id(path.read_text(encoding="utf-8"))
    ]

    assert found == [], (
        f"an id may belong to another process by now; use hang_guards.Watched: {found}"
    )
