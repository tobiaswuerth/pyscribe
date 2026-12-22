"""Downloads and loads that touch no network, for the engine's download tests."""

from collections.abc import Callable, Iterable
from pathlib import Path

from pyscribe.engine import hub
from pyscribe.engine.api import Report

Reported = list[tuple[str, float, float | None]]


def recorder(reported: Reported) -> Report:
    def report(stage: str, fraction: float, stage_fraction: float | None = None, /) -> None:
        reported.append((stage, fraction, stage_fraction))

    return report


class FakeDownloads:
    """Records each download and reports it half and then fully done, as the Hub's bars would."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, tuple[str, ...]]] = []

    def __call__(
        self, repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /
    ) -> None:
        self.asked.append((repo, files))
        on_progress(0.5)
        on_progress(1.0)

    def holds(self, repo: str, name: str) -> bool:
        return any(asked == repo and name in files for asked, files in self.asked)


def fake_hub(
    downloads: FakeDownloads, cached: Iterable[tuple[str, str]], root: Path
) -> hub.HuggingFace:
    on_disk = set(cached)
    return hub.HuggingFace(
        cached=lambda repo, name: (repo, name) in on_disk or downloads.holds(repo, name),
        models_root=root,
        download=downloads,
    )


class LoadedPipeline:
    def to(self, device: object) -> "LoadedPipeline":
        del device
        return self

    def __call__(self, inputs: dict[str, object], hook: object) -> object:
        del inputs, hook
        return None
