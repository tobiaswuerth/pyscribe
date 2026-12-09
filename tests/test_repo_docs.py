"""What the README states matches the code."""

import re

from repo_files import ROOT, read_text

from pyscribe.domain.transcription import PRESETS
from pyscribe.jobs.protocol import DEFAULT_PORT


def test_every_readme_link_works_on_pypi() -> None:
    """PyPI shows the README without the repository: relative paths and anchors lead nowhere."""
    targets = re.findall(r"\]\(([^)\s]+)", read_text("README.md"))

    assert targets, "the README has links"
    relative = [t for t in targets if not t.startswith("https://")]
    assert relative == [], "write these as https://github.com/tobiaswuerth/pyscribe/... URLs"


def test_the_readme_shows_the_worker_default_port() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert f"http://gpu-box:{DEFAULT_PORT}" in readme, f"use port {DEFAULT_PORT} in the README"


def test_the_readme_states_the_download_sizes_of_the_presets() -> None:
    sizes = [preset.download_gb for preset in PRESETS]
    stated = re.search(r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) GB", read_text("README.md"))

    assert stated, "state the model download sizes in the README as 'N to M GB'"
    assert (float(stated[1]), float(stated[2])) == (min(sizes), max(sizes)), (
        f"the README says {stated[0]}; the presets range from {min(sizes)} to {max(sizes)} GB"
    )
