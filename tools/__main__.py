"""Run checks by name: `python -m tools suppressions settings twins dependencies domain stubs`."""

import sys

from tools.checks import CHECKS, run
from tools.stubs import stubs

if __name__ == "__main__":
    sys.exit(run(CHECKS | {"stubs": stubs}, sys.argv[1:]))
