"""The issue forms on GitHub: blank issues are off, so every kind of report needs a form."""

import re
from pathlib import Path

FORMS = Path(__file__).parents[1] / ".github" / "ISSUE_TEMPLATE"


def _labels_by_form() -> dict[str, list[str]]:
    """Map each form's name to the labels it applies (its top-level `labels: [...]` line)."""
    forms: dict[str, list[str]] = {}
    for path in sorted(FORMS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        name = re.search(r"^name: (.+)$", text, re.MULTILINE)
        if name is None:  # config.yml configures the chooser; it is no form
            continue
        labels = re.search(r"^labels: \[(.*)\]$", text, re.MULTILINE)
        assert labels is not None, f"{path.name} applies no label"
        forms[name[1]] = [label.strip() for label in labels[1].split(",") if label.strip()]
    return forms


def test_a_feature_request_is_not_filed_as_a_bug() -> None:
    forms = _labels_by_form()

    assert forms["Bug report"] == ["bug"]
    assert forms["Feature request"] == ["enhancement"]
