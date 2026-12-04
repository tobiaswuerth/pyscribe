"""Stands in for the `claude` command: answers like `claude -p --output-format json` would.

FAKE_CLAUDE_MODE picks the answer: ok (default), not_logged_in, overloaded, empty or crash.
"""

import json
import os
import sys
from pathlib import Path

mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
transcript = sys.stdin.buffer.read().decode("utf-8")
seen = {
    "argv": sys.argv[1:],
    "cwd_entries": [p.name for p in Path.cwd().iterdir()],
    "api_key_set": "ANTHROPIC_API_KEY" in os.environ,
    "first_line": transcript.splitlines()[0] if transcript else "",
}
if mode == "crash":
    sys.stderr.write("claude: fatal error\n")
    sys.exit(3)
if mode == "not_logged_in":
    reply = {"type": "result", "is_error": True, "result": "Not logged in · Please run /login"}
elif mode == "overloaded":
    reply = {"is_error": True, "result": "Overloaded, retry later"}
elif mode == "empty":
    reply = {"is_error": False, "structured_output": {"title": " ", "summary_markdown": ""}}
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
