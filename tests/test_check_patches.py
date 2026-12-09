from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.patches import patches

LIBRARIES = "import os\nimport torch\nfrom nicegui import app, ui\nfrom pathlib import Path\n"


def _test_file(body: str, imports: str = LIBRARIES) -> str:
    lines = "".join(f"    {line}\n" for line in body.splitlines())
    return f"{imports}\n\ndef test_it(monkeypatch, env):\n{lines}"


@pytest.mark.parametrize(
    "body",
    [
        'monkeypatch.setattr(os, "getcwd", str)',
        'monkeypatch.setattr(torch.cuda, "is_available", bool)',
        'monkeypatch.setattr(ui.notification, "dismiss", print)',
        'monkeypatch.setattr(app.native, "main_window", None)',
        'monkeypatch.setattr(Path, "replace", print)',
        'monkeypatch.setattr("os.getcwd", str)',
        'monkeypatch.delattr(os, "getcwd")',
        'monkeypatch.setenv("HOME", "x")',
    ],
)
def test_a_library_may_be_patched(tmp_path: Path, body: str) -> None:
    root = write_repo(tmp_path, {"tests/test_m.py": _test_file(body)})

    assert patches(root) == []


@pytest.mark.parametrize(
    ("imports", "body", "target"),
    [
        (
            "from pyscribe.audio import recorder\n",
            'monkeypatch.setattr(recorder, "Recorder", object)',
            "recorder",
        ),
        (
            "import pyscribe.app\n",
            'monkeypatch.setattr(pyscribe.app, "main", print)',
            "pyscribe.app",
        ),
        ("", 'monkeypatch.setattr(env.controller.runs, "views", list)', "env.controller.runs"),
        ("", 'monkeypatch.setattr("pyscribe.app.main", print)', "'pyscribe.app.main'"),
        ("", 'monkeypatch.setattr("helpers.LIMIT", 1)', "'helpers.LIMIT'"),
        ("import helpers\n", 'monkeypatch.setattr(helpers, "LIMIT", 1)', "helpers"),
        ("import sys\n", 'monkeypatch.setattr(sys.modules["m"], "x", 1)', "sys.modules['m']"),
        ("", 'monkeypatch.delattr(env.store, "load_info")', "env.store"),
        ("", 'monkeypatch.setattr(target=env.store, name="x", value=1)', "env.store"),
    ],
)
def test_patching_pyscribe_a_test_helper_or_an_object_in_hand_is_refused(
    tmp_path: Path, imports: str, body: str, target: str
) -> None:
    root = write_repo(
        tmp_path,
        {"tests/test_m.py": _test_file(body, imports), "tests/helpers.py": "LIMIT = 3\n"},
    )

    [problem] = patches(root)

    line = imports.count("\n") + 4
    patcher = body.removeprefix("monkeypatch.").split("(", maxsplit=1)[0]
    assert problem.startswith(f"tests/test_m.py:{line}: monkeypatch.{patcher} on ")
    assert f" on `{target}` " in problem
    assert problem.endswith(
        "patches PyScribe's own code; pass a fake through its interface instead: a constructor "
        "or function parameter, or the test harness."
    )


def test_every_python_file_of_the_repository_is_checked(tmp_path: Path) -> None:
    body = 'monkeypatch.setattr(env.store, "x", 1)'
    root = write_repo(
        tmp_path,
        {
            "tests/test_a.py": _test_file(body),
            "hardware/smoke_m.py": _test_file(body),
            "src/pyscribe/m.py": "x = 1\n",
        },
    )

    assert [p.split(":", 2)[:2] for p in patches(root)] == [
        ["hardware/smoke_m.py", "8"],
        ["tests/test_a.py", "8"],
    ]
