import tomllib
from pathlib import Path

from sample_repo import write_repo

from tools.imports import (
    declared_dependencies,
    dependencies,
    domain,
    domain_imports,
    undeclared_imports,
)

PYPROJECT = (
    "[project]\n"
    "dependencies = [\n"
    '  "Fast_API>=1",\n'
    "  \"pywebview[pyside6]>=6; sys_platform == 'linux'\",\n"
    '  "onnx-asr[hub]>=0.12",\n'
    '  "pyannote-audio",\n'
    '  "python-multipart==0.0.20",\n'
    '  "zope.interface>1",\n'
    "]\n"
    "[dependency-groups]\n"
    'dev = ["pytest"]\n'
)


def test_declared_dependencies_are_normalised_without_extras_markers_or_versions() -> None:
    assert declared_dependencies(tomllib.loads(PYPROJECT)) == {
        "fast-api",
        "pywebview",
        "onnx-asr",
        "pyannote-audio",
        "python-multipart",
        "zope-interface",
    }


def _undeclared(distribution: str, files: str) -> str:
    return (
        f"{distribution} is imported in {files} but not declared; "
        f"add '{distribution}' to [project] dependencies in pyproject.toml."
    )


def test_every_third_party_import_must_be_a_declared_dependency() -> None:
    declared = {"fast-api", "pywebview", "onnx-asr", "pyannote-audio", "python-multipart", "numpy"}
    sources = {
        "src/pyscribe/a.py": (
            "from __future__ import annotations\nimport os\nimport numpy as np\n"
            "import fast_api.routing\nimport pyscribe.b\nfrom . import b\nfrom .b import c\n"
            "import webview\nfrom onnx_asr import load\nfrom pyannote.audio import Pipeline\n"
            "import multipart\nimport starlette.requests\n"
        ),
        "src/pyscribe/sub/b.py": (
            "from collections import abc\n"
            "def f():\n    from huggingface_hub import hf_hub_download\n    import starlette\n"
            "if True:\n    import ctranslate2\n"
        ),
    }

    newest_file_first = dict(reversed(sources.items()))
    assert undeclared_imports(newest_file_first, declared) == [
        _undeclared("ctranslate2", "src/pyscribe/sub/b.py"),
        _undeclared("huggingface-hub", "src/pyscribe/sub/b.py"),
        _undeclared("starlette", "src/pyscribe/a.py, src/pyscribe/sub/b.py"),
    ]
    assert undeclared_imports({}, set()) == []


def _undeclared_for_development(distribution: str, files: str) -> str:
    return (
        f"{distribution} is imported in {files} but not declared; add "
        f"'{distribution}' to a group in [dependency-groups] in pyproject.toml."
    )


def test_the_package_uses_its_dependencies_and_the_code_beside_it_the_groups_too(
    tmp_path: Path,
) -> None:
    root = write_repo(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\ndependencies = ["numpy>=2"]\n[dependency-groups]\n'
                'dev = ["pytest>=9", {include-group = "nox"}]\nnox = ["nox"]\n'
            ),
            "src/pyscribe/a.py": "import numpy\nimport requests\nimport pytest\n",
            "src/pyscribe/stubs.pyi": "import nothing\n",
            "tests/test_a.py": "import pytest\nimport nox\nimport numpy\nimport helpers\n",
            "tests/helpers.py": "import tools.checks\nimport noxfile\nimport httpx\n",
            "tools/checks.py": "import httpx\nfrom smoke import step\n",
            "hardware/smoke.py": "import release\n",
            "scripts/release.py": "import json\n",
            "noxfile.py": "import nox\n",
        },
    )

    assert dependencies(root) == [
        _undeclared("pytest", "src/pyscribe/a.py"),
        _undeclared("requests", "src/pyscribe/a.py"),
        _undeclared_for_development("httpx", "tests/helpers.py, tools/checks.py"),
    ]


def test_the_domain_layer_imports_pydantic_and_the_pure_standard_library_only() -> None:
    allowed = (
        "import json\nfrom pydantic import BaseModel\nfrom pyscribe.domain import x\n"
        "from pathlib import PurePath\nfrom collections.abc import Sequence\n"
    )
    rejected = (
        "import numpy as np\nimport os\nfrom pathlib import Path, PurePath\n"
        "import platformdirs.unix\nfrom subprocess import run\nimport pathlib\n"
    )
    calls = "def show(path):\n    print(open(path).read())\n    return input()\n"
    sources = {
        "src/pyscribe/domain/ok.py": allowed,
        "src/pyscribe/domain/bad.py": rejected,
        "src/pyscribe/domain/calls.py": calls,
    }

    why = (
        "which the domain layer may not use: it does no I/O and takes pydantic and the pure "
        "parts of the standard library only."
    )
    move = "Move the code that needs it to a layer above."
    assert domain_imports(sources) == [
        *(
            f"src/pyscribe/domain/bad.py imports {module}, {why} {move}"
            for module in ("numpy", "os", "pathlib", "pathlib.Path", "platformdirs", "subprocess")
        ),
        *(
            f"src/pyscribe/domain/calls.py calls {call}(), which does I/O; the domain layer does "
            f"none. {move}"
            for call in ("input", "open", "print")
        ),
    ]


def test_the_domain_of_a_repository_is_read_from_its_folder(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "src/pyscribe/domain/a.py": "import httpx2\n",
            "src/pyscribe/ui/b.py": "import nicegui\n",
        },
    )

    [problem] = domain(root)
    assert "domain/a.py imports httpx2" in problem


def test_a_domain_package_named_like_a_generated_folder_is_read_too(tmp_path: Path) -> None:
    root = write_repo(tmp_path, {"src/pyscribe/domain/build/a.py": "import httpx2\n"})

    [problem] = domain(root)
    assert "domain/build/a.py imports httpx2" in problem
