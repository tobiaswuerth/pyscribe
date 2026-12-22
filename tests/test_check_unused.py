from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.unused import unused, unused_names


def test_a_module_name_nothing_reads_is_reported() -> None:
    sources = {
        "a.py": "LIMIT = 3\nKEPT = 4\n\n\ndef f():\n    return KEPT\n",
        "b.py": "LIMIT = 5\nprint(LIMIT)\n",
    }

    assert unused_names(sources) == ["a.py:1 LIMIT is defined, but nothing reads it: delete it"]


def test_a_name_read_through_an_import_or_an_attribute_is_used() -> None:
    sources = {
        "pkg/settings.py": "WAIT: float = 1.0\nSTEP = 2\nPATH = 'x'\n",
        "pkg/__init__.py": "NAME = 'pkg'\n",
        "user.py": (
            "from pkg.settings import (\n    WAIT,\n)\nfrom pkg import NAME\n"
            "import pkg.settings\n\nprint(WAIT, NAME, pkg.settings.STEP)\n"
        ),
        "other.py": "from elsewhere.settings import PATH\n",
    }

    assert unused_names(sources) == []


def test_names_pytest_reads_dunder_names_and_other_assignments_are_not_reported() -> None:
    sources = {
        "conftest.py": "pytest_plugins = ['p']\ncollect_ignore = []\n__version__ = '1'\n",
        "test_a.py": "pytestmark = []\n_ = (1, 2)\nANNOTATED_ONLY: int\n",
        "test_b.py": "os.sep = '/'\nA, B = 1, 2\n",
    }

    assert unused_names(sources) == []


def test_unused_names_of_a_repository_are_found_in_its_python_files(tmp_path: Path) -> None:
    root = write_repo(tmp_path, {"a.py": "ONE = 1\n", "b.pyi": "TWO = 2\n"})

    assert unused(root) == ["a.py:1 ONE is defined, but nothing reads it: delete it"]


def test_names_exported_imported_by_star_relatively_or_read_in_a_string_annotation_are_used() -> (
    None
):
    sources = {
        "api.py": "PUBLIC = 1\n__all__ = ['PUBLIC']\n",
        "star.py": "STARRED = 2\n",
        "reader.py": "from star import *\n",
        "types.py": "ALIAS = int\n\n\ndef f(x: 'list[ALIAS]') -> 'ALIAS': ...\n",
        "__init__.py": "ROOT = 3\n",
        "sibling.py": "from . import ROOT\n",
        "pkg/__init__.py": "PKG = 4\n",
        "pkg/mod.py": "from . import PKG\n",
        "local.py": (
            "ALIAS2 = int\nALIAS3 = int\n\n\ndef g(x: 'not ( valid') -> 'ALIAS3':\n"
            "    z: 'ALIAS2' = 1\n"
        ),
        "dynamic.py": "__all__ = list(NAMES)\n",
        "mixed.py": "LISTED = 1\nMORE = ()\n__all__ = ['LISTED', *MORE]\n",
    }

    assert unused_names(sources) == []


def test_a_file_with_a_byte_order_mark_or_another_declared_encoding_is_read(
    tmp_path: Path,
) -> None:
    root = write_repo(tmp_path, {})
    (root / "bom.py").write_bytes(b"\xef\xbb\xbfONE = 1\n")
    (root / "latin.py").write_bytes(b"# coding: latin-1\nTWO = '\xe9'\n")

    assert unused(root) == [
        "bom.py:1 ONE is defined, but nothing reads it: delete it",
        "latin.py:2 TWO is defined, but nothing reads it: delete it",
    ]


def test_a_name_read_as_an_attribute_counts_for_the_module_its_base_names() -> None:
    sources = {
        "a.py": "N = 1\nM = 2\nK = 3\n",
        "b.py": "import other\n\n\nclass C:\n    N = 2\n\n\nprint(C.N, other.C.N)\n",
        "c.py": "import x.a as alias\nimport importlib\n\nprint(alias.M)\n",
        "d.py": "print(importlib.import_module('a').K)\n",
    }

    assert unused_names(sources) == ["a.py:1 N is defined, but nothing reads it: delete it"]


@pytest.mark.parametrize(
    "body",
    [
        "seen = []\n    seen.append(1)",
        "seen: list[int] = []\n    run(seen.append)",
        "seen = list[int]()\n    seen.extend([1])",
        "seen = {}\n    seen['a'] = 1",
        "seen = set()\n    seen.add(1)\n    seen.clear()",
        "seen = defaultdict(list)\n    del seen['a']",
        "seen = []\n    def each(x):\n        seen.append(x)\n    run(each)",
    ],
)
@pytest.mark.parametrize("function", ["def", "async def"])
def test_what_a_function_collects_without_looking_at_it_is_reported(
    function: str, body: str
) -> None:
    assert unused_names({"a.py": f"{function} f():\n    {body}\n"}) == [
        "a.py:2 seen is filled, but nothing reads it: check what it holds or delete it"
    ]


@pytest.mark.parametrize(
    "body",
    [
        "seen = []\n    seen.append(1)\n    return seen",
        "seen = []\n    def each(x):\n        return x in seen\n    run(each)",
        "seen = {}\n    return seen.setdefault('a', 1)",
        "seen = {}\n    return seen['a']",
        "seen = [1]\n    seen.append(2)",
        "seen = dict(a=1)\n    seen.update(b=2)",
        "seen = made()\n    seen.add(1)",
        "seen = set(given)\n    seen.add(1)",
        "self.seen = []",
        "global seen\n    seen = []",
        "nonlocal seen\n    seen = []",
    ],
)
def test_what_a_function_collects_and_reads_is_not_reported(body: str) -> None:
    assert unused_names({"a.py": f"def f():\n    {body}\n"}) == []
