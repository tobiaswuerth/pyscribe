"""Stands in for the `claude` command: answers like `claude -p --output-format json` would.

FAKE_CLAUDE_MODE picks the answer: ok (default), not_logged_in, overloaded, empty, crash, hang (no
answer, for the timeout; it writes its process id to the file FAKE_CLAUDE_STARTED once it runs),
raw (replies with the JSON text in FAKE_CLAUDE_JSON), string_title, list_summary or garbled (fails
with bytes that are no UTF-8). crash writes FAKE_CLAUDE_STDERR to stderr if set. What it saw goes
as JSON to the file FAKE_CLAUDE_SEEN, if set.
"""

import json
import os
import sys
from pathlib import Path

from hang_guards import hang

from pyscribe.storage.atomic import write_text_atomic

mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
transcript = sys.stdin.buffer.read().decode("utf-8")
seen = {
    "argv": sys.argv[1:],
    "cwd_entries": [p.name for p in Path.cwd().iterdir()],
    "api_key_set": "ANTHROPIC_API_KEY" in os.environ,
    "first_line": transcript.splitlines()[0] if transcript else "",
    "stdin": transcript,
}
if "FAKE_CLAUDE_SEEN" in os.environ:
    Path(os.environ["FAKE_CLAUDE_SEEN"]).write_text(json.dumps(seen), encoding="utf-8")
if mode == "crash":
    sys.stderr.write(os.environ.get("FAKE_CLAUDE_STDERR", "claude: fatal error\n"))
    sys.exit(3)
if mode == "hang":
    if "FAKE_CLAUDE_STARTED" in os.environ:
        write_text_atomic(Path(os.environ["FAKE_CLAUDE_STARTED"]), str(os.getpid()))
    hang()
    sys.exit(0)
if mode == "garbled":
    sys.stdout.buffer.write(b"\xff not JSON")
    sys.stderr.buffer.write(b"claude: fatal \xff\n")
    sys.exit(1)
if mode == "raw":
    sys.stdout.write(os.environ["FAKE_CLAUDE_JSON"])
    sys.exit(0)
if mode == "not_logged_in":
    reply = {"type": "result", "is_error": True, "result": "Not logged in · Please run /login"}
elif mode == "overloaded":
    reply = {"is_error": True, "result": "Overloaded, retry later"}
elif mode == "empty":
    reply = {"is_error": False, "structured_output": {"title": " ", "summary_markdown": ""}}
elif mode == "string_title":
    reply = {"structured_output": {"title": ["a", "b"], "summary_markdown": "M"}}
elif mode == "list_summary":
    reply = {"structured_output": {"title": "T", "summary_markdown": ["a", "b"]}}
else:
    reply = {
        "is_error": False,
        "result": json.dumps(seen),
        "structured_output": {
            "title": "Plan für Q1",
            "summary_markdown": "## Summary\n\nÜbersicht.",
        },
    }
sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
