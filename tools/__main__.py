"""Run checks by name: `python -m tools suppressions settings twins dependencies`."""

import sys

from tools.checks import CHECKS, run

if __name__ == "__main__":
    sys.exit(run(CHECKS, sys.argv[1:]))
