"""Modules and classes that outgrow the size limits are found."""

from pathlib import Path

from sample_repo import write_repo

from tools.checks import CHECKS
from tools.limits import CLASS_METHODS, MODULE_LINES, limits, oversized


def _methods(count: int, *, indent: str = "    ") -> str:
    return "".join(f"{indent}def m{n}(self) -> None: ...\n" for n in range(count))


def test_a_module_longer_than_the_limit_is_reported_and_one_at_the_limit_is_not() -> None:
    at_limit = "x = 1\n" * MODULE_LINES
    sources = {"src/ok.py": at_limit, "tests/long.py": at_limit + "y = 2\n"}

    assert oversized(sources) == [
        (
            f"tests/long.py has {MODULE_LINES + 1} lines, more than {MODULE_LINES}; split it "
            "into modules of one responsibility each."
        )
    ]


def test_a_class_with_more_methods_than_the_limit_is_reported_wherever_it_is_defined() -> None:
    source = (
        f"class Fits:\n{_methods(CLASS_METHODS)}"
        f"class TooBig:\n{_methods(CLASS_METHODS + 1)}"
        "def factory() -> None:\n"
        f"    class Nested:\n{_methods(CLASS_METHODS + 1, indent='        ')}"
    )

    assert oversized({"src/m.py": source}) == [
        f"src/m.py:{line} {name} has {CLASS_METHODS + 1} methods, more than {CLASS_METHODS}; "
        "split it into classes of one responsibility each."
        for line, name in [(CLASS_METHODS + 2, "TooBig"), (2 * CLASS_METHODS + 5, "Nested")]
    ]


def test_methods_count_async_ones_and_those_of_inner_classes_count_for_their_own() -> None:
    inner = f"    class Inner:\n{_methods(CLASS_METHODS, indent='        ')}"
    source = (
        f"class Outer:\n{inner}    async def a(self) -> None: ...\n{_methods(CLASS_METHODS - 1)}"
    )

    assert oversized({"m.py": source}) == []


def test_the_limits_of_a_repository_cover_its_python_files_and_stubs(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tools/a.py": "x = 1\n" * (MODULE_LINES + 1),
            "typings/lib.pyi": f"class Api:\n{_methods(CLASS_METHODS + 1)}",
            ".venv/big.py": "x = 1\n" * (MODULE_LINES + 1),
        },
    )

    assert [problem.split(" ")[0] for problem in limits(root)] == [
        "tools/a.py",
        "typings/lib.pyi:1",
    ]
    assert CHECKS["limits"] is limits
