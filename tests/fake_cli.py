"""Stands in for a summarizer's command: Codex, Pi, OpenClaw or the user's own.

It writes what it saw (its arguments, the files of its folder with their text, its standard input)
as JSON to the file FAKE_CLI_SEEN, if set, then answers as FAKE_CLI_MODE says: markdown (default),
json, claude (as `claude -p --output-format json` answers), preamble, fenced, untitled, empty, crash
(exit 3, FAKE_CLI_STDERR on stderr), garbled (an answer that is no UTF-8), garbled_crash (exit 3
with an error that is no UTF-8, on FAKE_CLI_STREAM: stderr or stdout), hang (never answers,
after writing its process id to FAKE_CLI_STARTED) or flood (17 MB of output, then it never ends).
With FAKE_CLI_LEAVE set to detached, holding or holding-answer, it starts, before it reads its
standard input, a process that never ends and writes its pid to the file FAKE_CLI_LEAVE_PID:
detached from its output, holding it open, or holding its answer (standard output) open alone; it
holds the standard input open always. With FAKE_CLI_DEAF set the program ends then, without
reading its standard input. An answer goes to the file after --output-last-message when that is
given, else to standard output.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from hang_guards import PYTHON, hang

from pyscribe.storage.atomic import write_text_atomic

ANSWERS = {
    "markdown": "# Plan für Q1\n\n## Summary\n\nÜbersicht.\n",
    "json": json.dumps({"title": "Plan für Q1", "summary_markdown": "## Summary\n\nÜbersicht."}),
    "preamble": "Here are the notes:\n\n# Plan für Q1\n\n## Summary\n\nÜbersicht.",
    "fenced": "```markdown\n# Plan für Q1\n\n## Summary\n\nÜbersicht.\n```",
    "untitled": "## Summary\n\nÜbersicht.",
    "empty": "  \n",
    "garbled": "# Plan für Q1\n\n## Summary\n\nÜbersicht.\n",
    "claude": json.dumps(
        {
            "structured_output": {
                "title": "Plan für Q1",
                "summary_markdown": "## Summary\n\nÜbersicht.",
            }
        }
    ),
}

mode = os.environ.get("FAKE_CLI_MODE", "markdown")
if leave := os.environ.get("FAKE_CLI_LEAVE"):
    child = subprocess.Popen(
        [PYTHON, "-c", "from hang_guards import hang; hang()"],
        stdout=None if leave in {"holding", "holding-answer"} else subprocess.DEVNULL,
        stderr=None if leave == "holding" else subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
    )
    write_text_atomic(Path(os.environ["FAKE_CLI_LEAVE_PID"]), str(child.pid))
if "FAKE_CLI_DEAF" in os.environ:
    sys.exit(0)
stdin = sys.stdin.buffer.read().decode("utf-8")
if "FAKE_CLI_SEEN" in os.environ:
    seen = {
        "argv": sys.argv[1:],
        "files": {p.name: p.read_text(encoding="utf-8") for p in sorted(Path.cwd().iterdir())},
        "stdin": stdin,
    }
    Path(os.environ["FAKE_CLI_SEEN"]).write_text(json.dumps(seen), encoding="utf-8")
if mode == "flood":
    sys.stdout.buffer.write(b"x" * (17 << 20))
    sys.stdout.flush()
    hang()
if mode == "crash":
    sys.stderr.write(os.environ.get("FAKE_CLI_STDERR", "fatal: not logged in\n"))
    sys.exit(3)
if mode == "hang":
    write_text_atomic(Path(os.environ["FAKE_CLI_STARTED"]), str(os.getpid()))
    hang()
    sys.exit(0)
if mode == "garbled_crash":
    stream = sys.stdout if os.environ.get("FAKE_CLI_STREAM") == "stdout" else sys.stderr
    stream.buffer.write(b"fatal: \xff\n")
    sys.exit(3)
answer = ANSWERS[mode].encode()
if mode == "garbled":
    answer = answer.replace("ü".encode(), b"\xfc")  # Latin-1, no UTF-8
if "--output-last-message" in sys.argv:
    Path(sys.argv[sys.argv.index("--output-last-message") + 1]).write_bytes(answer)
else:
    sys.stdout.buffer.write(answer)
