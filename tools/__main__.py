"""Run repository checks by name: `python -m tools limits stubs`; with none, list them."""

import sys

from tools.checks import CHECKS, run
from tools.stubs import stubs

if __name__ == "__main__":
    sys.exit(run(CHECKS | {"stubs": stubs}, sys.argv[1:]))
