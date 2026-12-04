"""Run one check: `python -m tools suppressions` or `python -m tools twins`."""

import sys

from tools.checks import CHECKS, run

if __name__ == "__main__":
    sys.exit(run(CHECKS, sys.argv[1:]))
