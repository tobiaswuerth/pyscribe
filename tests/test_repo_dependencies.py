import re
import tomllib

from repo_files import ROOT, read_pyproject, read_text


def _locked_version(packages: list[dict[str, object]], dependency: dict[str, str]) -> str:
    if "version" in dependency:
        return dependency["version"]
    [version] = [p["version"] for p in packages if p["name"] == dependency["name"]]
    return str(version)


def test_the_published_package_installs_the_windows_triton_matching_torch() -> None:
    """Without Triton, torch's CUDA build warns on import; on Windows it comes as triton-windows."""
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    [pyscribe] = [p for p in packages if p["name"] == "pyscribe-app"]
    published = {d["name"]: d for d in pyscribe["dependencies"]}
    assert published.get("triton-windows", {}).get("marker") == "sys_platform == 'win32'", (
        "add triton-windows to the dependencies, for Windows only"
    )

    [cuda_torch] = [p for p in packages if p["name"] == "torch" and "+cu" in p["version"]]
    [triton] = [d for d in cuda_torch["dependencies"] if d["name"] == "triton"]
    wanted = _locked_version(packages, triton).split(".")[:2]
    [windows] = [p["version"] for p in packages if p["name"] == "triton-windows"]
    assert windows.split(".")[:2] == wanted, (
        f"pin triton-windows to {'.'.join(wanted)}.x, the Triton the locked torch uses on Linux"
    )


CUBLAS_OF_THE_OLDEST_CUDA_12_TORCH = (12, 6)
"""`--torch-backend auto` picks torch's CUDA 12.6 build for drivers 560-569; it pins cuBLAS 12.6."""


def test_the_cublas_floor_admits_the_cublas_every_cuda_12_torch_pins() -> None:
    [cublas] = [d for d in read_pyproject()["project"]["dependencies"] if "nvidia-cublas-cu12" in d]
    floor = re.search(r">=\s*(\d+)\.(\d+)", cublas)

    assert floor is not None, "give nvidia-cublas-cu12 a lower bound"
    assert (int(floor[1]), int(floor[2])) <= CUBLAS_OF_THE_OLDEST_CUDA_12_TORCH, (
        "a higher floor makes the install fail next to torch's CUDA 12.6 build"
    )


def test_a_plain_uv_sync_keeps_the_cuda_build_of_torch() -> None:
    """`uv run` syncs the default groups; without gpu it swaps CUDA torch for the CPU build."""
    uv = read_pyproject()["tool"]["uv"]

    assert "gpu" in uv["default-groups"], "keep gpu in [tool.uv] default-groups"
    for package in ("torch", "torchaudio"):
        sources = {s["group"]: s["index"] for s in uv["sources"][package]}
        assert sources == {"cpu": "pytorch-cpu", "gpu": "pytorch-cu132"}, package


def test_every_pytorch_package_comes_from_the_index_of_its_torch_build() -> None:
    """PyPI's Linux torchcodec needs CUDA torch; next to the CPU build it fails to load."""
    pyproject = read_pyproject()
    groups, sources = pyproject["dependency-groups"], pyproject["tool"]["uv"]["sources"]

    for package in ("torch", "torchaudio", "torchcodec"):
        for group in ("cpu", "gpu"):
            named = [d for d in groups[group] if re.match(rf"{package}(?![\w.-])", d)]
            assert named, f"add {package} to the {group} group"
        cpu = [s for s in sources[package] if s["group"] == "cpu"]
        assert cpu == [{"index": "pytorch-cpu", "group": "cpu"}], package


def test_the_typed_classifier_is_backed_by_a_marker_file() -> None:
    assert "Typing :: Typed" in read_pyproject()["project"]["classifiers"]
    assert (ROOT / "src" / "pyscribe" / "py.typed").read_bytes() == b""


def test_torch_floors_agree_between_the_dependencies_and_the_groups() -> None:
    config = read_pyproject()
    requirements = {
        "project": config["project"]["dependencies"],
        "cpu": config["dependency-groups"]["cpu"],
        "gpu": config["dependency-groups"]["gpu"],
    }
    floors = {
        (place, match[1]): match[2]
        for place, listed in requirements.items()
        for requirement in listed
        if (match := re.match(r"(torch|torchaudio)>=([\d.]+)$", requirement))
    }

    assert len(floors) == 6, "list torch and torchaudio with a minimum in all three places"
    for package in ("torch", "torchaudio"):
        assert {floors[place, package] for place in requirements} == {floors["project", package]}


def test_dependabot_leaves_the_pytorch_packages_to_the_pytorch_indexes() -> None:
    config = read_pyproject()
    published = config["project"]["dependencies"]
    triton = [re.split(r"[^\w-]", d, maxsplit=1)[0] for d in published if d.startswith("triton")]
    held_back = {*config["tool"]["uv"]["sources"], *triton}
    ignored = set(
        re.findall(r'dependency-name: "?([\w-]+)"?', read_text(".github", "dependabot.yml"))
    )

    assert {"torch", "torchaudio", "torchcodec", "triton-windows"} <= held_back
    assert held_back <= ignored, f"add {sorted(held_back - ignored)} to dependabot's ignore list"


def test_dependabot_leaves_cublas_and_the_capped_opentelemetry_alone() -> None:
    config = read_pyproject()
    requirements = config["project"]["dependencies"]
    cap = next(r for r in requirements if r.startswith("opentelemetry-api"))
    dependabot = read_text(".github", "dependabot.yml")

    assert cap.endswith(",<1.46")
    assert "- dependency-name: nvidia-cublas-cu12\n" in dependabot
    assert '- dependency-name: opentelemetry-api\n        versions: [">= 1.46"]' in dependabot


def test_dependabot_proposes_uv_build_apart_from_the_other_dependencies() -> None:
    """Its update fails until the workflows install the same uv, which would hold up the rest."""
    dependabot = read_text(".github", "dependabot.yml")
    uv = dependabot[dependabot.index("package-ecosystem: uv") :]

    assert 'patterns: ["*"]\n        exclude-patterns: ["uv-build"]' in uv


def test_dependabot_keeps_the_hooks_of_the_gate_current() -> None:
    ecosystems = re.findall(r"package-ecosystem: ([\w-]+)", read_text(".github", "dependabot.yml"))

    assert {"github-actions", "pre-commit", "uv"} <= set(ecosystems)
