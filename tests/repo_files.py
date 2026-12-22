import ast
import tomllib
from pathlib import Path
from typing import NotRequired, TypedDict

ROOT = Path(__file__).resolve().parents[1]

Project = TypedDict(
    "Project",
    {"version": str, "dependencies": list[str], "classifiers": list[str], "requires-python": str},
)


class BuildSystem(TypedDict):
    requires: list[str]


class DependencyGroups(TypedDict):
    cpu: list[str]
    gpu: list[str]


class CoverageReport(TypedDict):
    fail_under: float
    precision: int


class Coverage(TypedDict):
    report: CoverageReport


Complexipy = TypedDict("Complexipy", {"max-complexity-allowed": int, "paths": list[str]})


class Contract(TypedDict):
    type: str
    ancestors: NotRequired[list[str]]
    protected_modules: NotRequired[list[str]]
    allowed_importers: NotRequired[list[str]]


class ImportLinter(TypedDict):
    contracts: list[Contract]


class UvSource(TypedDict):
    index: str
    group: str
    marker: NotRequired[str]


Uv = TypedDict("Uv", {"default-groups": list[str], "sources": dict[str, list[UvSource]]})


class IniOptions(TypedDict):
    timeout: int


class Pytest(TypedDict):
    ini_options: IniOptions


class Tool(TypedDict):
    complexipy: Complexipy
    coverage: Coverage
    importlinter: ImportLinter
    pytest: Pytest
    uv: Uv


Pyproject = TypedDict(
    "Pyproject",
    {
        "project": Project,
        "build-system": BuildSystem,
        "dependency-groups": DependencyGroups,
        "tool": Tool,
    },
)


def read_pyproject() -> Pyproject:
    config = tomllib.loads(read_text("pyproject.toml"))
    return {
        "project": config["project"],
        "build-system": config["build-system"],
        "dependency-groups": config["dependency-groups"],
        "tool": config["tool"],
    }


def read_text(*parts: str) -> str:
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def module_constants(tree: ast.Module) -> dict[str, object]:
    return {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Constant)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
