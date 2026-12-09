"""The repository checks by name, and how a run of some of them reports."""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.files import ROOT, Check
from tools.imports import dependencies, domain
from tools.limits import limits
from tools.settings import settings
from tools.suppressions import suppressions
from tools.twins import twins
from tools.waits import waits

CHECKS: dict[str, Check] = {
    "suppressions": suppressions,
    "settings": settings,
    "twins": twins,
    "dependencies": dependencies,
    "domain": domain,
    "limits": limits,
    "waits": waits,
}


def run(checks: Mapping[str, Check], names: Sequence[str], root: Path = ROOT) -> int:
    unknown = [n for n in names if n not in checks]
    if unknown or not names:
        sys.stderr.write(f"Name a check: {', '.join(checks)}.\n")
        return 2
    problems = [problem for name in names for problem in checks[name](root)]
    sys.stderr.writelines(f"{problem}\n" for problem in problems)
    return 1 if problems else 0
