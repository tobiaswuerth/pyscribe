from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.patches import patches

LIBRARIES = (
    "import importlib.util\nimport os\nimport sys\nimport torch\nfrom nicegui import app, ui\n"
    "from pathlib import Path\nfrom torch import cuda as gpu\n"
)


def _test_file(body: str, imports: str = LIBRARIES) -> str:
    lines = "".join(f"    {line}\n" for line in body.splitlines())
    return f"{imports}\n\ndef test_it(monkeypatch, env):\n{lines}"


@pytest.mark.parametrize(
    "body",
    [
        'monkeypatch.setattr(os, "getcwd", str)',
        'monkeypatch.setattr(torch.cuda, "is_available", bool)',
        'monkeypatch.setattr(torch.backends.cudnn, "enabled", False)',
        'monkeypatch.setattr(importlib.util, "find_spec", print)',
        'monkeypatch.setattr(gpu, "is_available", bool)',
        'monkeypatch.setattr(name="x", value=1)',
        'monkeypatch.setitem(sys.modules, "msvcrt", env)',
        "monkeypatch.setitem(sys.modules, env.name, env)",
        'monkeypatch.setitem(os.environ, "pyscribe", "x")',
        'monkeypatch.delitem(sys.modules, "pyscribe.app")',
        "monkeypatch.setenv(*env.variable)",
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


def test_a_library_named_like_a_stub_or_a_pyscribe_module_may_be_patched(tmp_path: Path) -> None:
    body = (
        'monkeypatch.setattr(sf, "SoundFile", print)\nmonkeypatch.setattr(platform, "system", str)'
    )
    imports = "import platform\nimport soundfile as sf\n"
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file(body, imports),
            "typings/soundfile.pyi": "class SoundFile: ...\n",
            "src/pyscribe/audio/platform.py": "x = 1\n",
        },
    )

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
        ("", 'stuck.setattr(env.store, "save_info", print)', "env.store"),
        ("from .fakes import store\n", 'monkeypatch.setattr(store, "x", 1)', "store"),
        ("", 'monkeypatch.setattr(None, "x", 1)', "None"),
        ("from tools import checks\n", 'monkeypatch.setattr(checks, "CHECKS", {})', "checks"),
        ("", 'monkeypatch.setattr(target=env.store, name="x", value=1)', "env.store"),
        ("from tests import helpers\n", 'monkeypatch.setattr(helpers, "LIMIT", 1)', "helpers"),
        ("import tests.helpers as th\n", 'monkeypatch.setattr(th, "LIMIT", 1)', "th"),
        ("", 'monkeypatch.setattr("tests.helpers.LIMIT", 1)', "'tests.helpers.LIMIT'"),
        ("from devices import rig\n", 'monkeypatch.setattr(rig, "x", 1)', "rig"),
        ("import src.pyscribe.app as m\n", 'monkeypatch.setattr(m, "main", print)', "m"),
        ("import os\nos = env.os\n", 'monkeypatch.setattr(os, "x", 1)', "os"),
        ("import os\nimport pyscribe.app as os\n", 'monkeypatch.setattr(os, "x", 1)', "os"),
        ("import time\n", 'def later(time):\n    monkeypatch.setattr(time, "x", 1)', "time"),
        (
            "import sys\n",
            'monkeypatch.setitem(sys.modules, "pyscribe.app", env)',
            "'pyscribe.app'",
        ),
    ],
)
def test_patching_pyscribe_a_test_helper_or_an_object_in_hand_is_refused(
    tmp_path: Path, imports: str, body: str, target: str
) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file(body, imports),
            "tests/helpers.py": "LIMIT = 3\n",
            "tests/devices/rig.py": "x = 1\n",
        },
    )

    [problem] = patches(root)

    line = imports.count("\n") + body.count("\n") + 4
    patcher = body.splitlines()[-1].strip().split("(", maxsplit=1)[0]
    assert problem.startswith(f"tests/test_m.py:{line}: {patcher} on ")
    assert f" on `{target}` " in problem
    assert problem.endswith(
        "patches PyScribe's own code; pass a fake through its interface instead: a constructor "
        "or function parameter, or the test harness."
    )


@pytest.mark.parametrize(
    "rebinding",
    [
        "os = env.os",
        "for os in env.modules: pass",
        "with env.module() as os: pass",
        "def os(): pass",
        "async def os(): pass",
        "class os: pass",
        "lambda os: os",
        "try: pass\nexcept OSError as os: pass",
        "match env:\n    case [*os]: pass",
        "match env:\n    case os: pass",
        "import pyscribe.app as os",
        "from tests import helpers as os",
    ],
)
def test_a_library_name_bound_to_anything_else_in_the_file_is_not_a_library(
    tmp_path: Path, rebinding: str
) -> None:
    test = "def test_it(monkeypatch):\n    monkeypatch.setattr(os, 'x', 1)\n"
    root = write_repo(tmp_path, {"tests/test_m.py": f"import os\n{rebinding}\n\n\n{test}"})

    [problem] = patches(root)

    assert " on `os` patches PyScribe's own code" in problem


@pytest.mark.parametrize(
    ("body", "hiding"),
    [
        ("patch = monkeypatch.setattr", "monkeypatch.setattr"),
        (
            'monkeypatch.setattr(**{"target": env.store, "name": "x", "value": 1})',
            "monkeypatch.setattr(**{'target': env.store, 'name': 'x', 'value': 1})",
        ),
        ("monkeypatch.delattr(*env.patched)", "monkeypatch.delattr(*env.patched)"),
    ],
)
def test_a_patch_that_hides_its_target_is_refused(tmp_path: Path, body: str, hiding: str) -> None:
    root = write_repo(tmp_path, {"tests/test_m.py": _test_file(body)})

    assert patches(root) == [
        (
            f"tests/test_m.py:{len(LIBRARIES.splitlines()) + 4}: `{hiding}` hides what it "
            "patches; call it with its target written out."
        )
    ]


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

    line = str(len(LIBRARIES.splitlines()) + 4)
    assert [p.split(":", 2)[:2] for p in patches(root)] == [
        ["hardware/smoke_m.py", line],
        ["tests/test_a.py", line],
    ]
