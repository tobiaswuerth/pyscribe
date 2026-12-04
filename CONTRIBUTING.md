# Contributing

## Set up

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12.

```sh
git clone https://github.com/tobiaswuerth/pyscribe.git
cd pyscribe
uv sync                  # CPU only: uv sync --no-group gpu --group cpu
uv run prek install      # checks on commit, the whole gate before push
```

## The gate

`uv run nox` is the gate; CI runs the same sessions and one required check fails unless every job
passed. A change is done when it is green. The sessions are listed in the README. Run one with
`uv run nox -s lint`; `lint` fails on untracked files, so track or ignore them.

What it enforces:

- ruff with every rule on, strict mypy on Windows, macOS and Linux, import-linter layers
  (dependencies point down, heavy ML libraries stay in `engine/`), vulture for dead code.
- 100 % line and branch coverage; each test file passes alone; tests also pass at the lowest
  dependency versions; the built wheel starts both commands.
- Every suppression (`noqa`, `type: ignore`, `pragma: no cover`, `fmt: off`, ...) is listed with
  its reason in `tools/allowed_suppressions.toml`; no coverage exclusions, no mypy
  `ignore_errors`, no new ruff per-file ignores.
- No function body written twice (renamed variables do not hide a copy).
- Every third-party import in `src/pyscribe` is a declared dependency.
- Text files are UTF-8 without a byte order mark; the app loads no ML library at start-up.

## How to change things

- **Test first.** Write a test that fails for the right reason, through the public interface,
  then make it pass. A bug fix starts with a test that reproduces the bug.
- **No suppressions.** Fix the cause. If one is truly right, ask in the pull request; it is
  scoped to one rule and one place, with its reason.
- Match the surrounding code; keep functions small and one module to one job. Comments only for a
  reason the code cannot show.
- Tests use fake audio libraries and temporary folders; never point them at your real recordings
  or settings, and never put real recordings, transcripts or tokens in a commit or an issue.
- Add a line to the top `CHANGELOG.md` section for anything a user would notice.

Open a pull request against `main` with the checklist from the template.
