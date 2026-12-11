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

`uv run nox` is the gate, run before every commit; CI runs the same sessions and one required check
fails unless every job passed. A change is done when it is green. Before a push, `uv run nox -s
push` (the pre-push hook) runs the gate and the lowest dependency versions from fresh clones of
HEAD. The sessions are listed in the README. Run one with `uv run nox -s lint`; `lint` fails on
untracked files, so track or ignore them. `uv run nox -s tests -- -x -n0` runs the tests in one
process and stops at the first failure.

What it enforces:

- ruff with every rule on, strict mypy on Windows, macOS and Linux, import-linter layers
  (dependencies point down, heavy ML libraries stay in `engine/`), vulture for dead code.
- 100 % line and branch coverage; each test file passes alone; tests also pass at the lowest
  dependency versions; the built wheel starts both commands.
- Every suppression (`noqa`, `type: ignore`, `pragma: no cover`, `fmt: off`, ...) is listed with
  its reason in `tools/allowed_suppressions.toml`; no coverage exclusions, no mypy
  `ignore_errors`, no new ruff per-file ignores.
- Every comment and docstring is accepted, under its kind, in `tools/allowed_prose.toml`: `why`
  (a cause, a constraint, an alternative ruled out), `outside` (how a system, library, format or
  person outside this code behaves) or `shown` (text the program shows, such as the session list
  of `nox --list`). Everything else is said in the code: a name, a type, a test or a check.
- Tests pass fakes through the code's own interfaces (a constructor or function parameter, the
  test harness): `monkeypatch.setattr` reaches only third-party and standard-library modules, and
  no code writes another object's private attribute (`job._process = fake`) unless
  `tools/allowed_patches.toml` lists it with its reason.
- No function body written twice (renamed variables do not hide a copy).
- Every wait outside the tests has a timeout; no multiprocessing object that holds a named
  semaphore (a queue, lock, event, value, array or pool): processes pass data through
  `context.Pipe(duplex=False)`. A context manager cleans up in a `finally` (or a handler that
  catches everything), so an error in its `with` block skips nothing.
- Every third-party import in `src/pyscribe` is a declared dependency; the domain layer imports
  only the standard library and pydantic.
- The hand-written stubs in `typings/` match the installed libraries (mypy's stubtest).
- Text files are UTF-8 without a byte order mark; the app loads no ML library at start-up.

The model adapters are tested against fakes in the gate, and against the real ML libraries with
tiny models by `uv run nox -s models` (it downloads about 0.8 GB) and the weekly CI run.

## How to change things

- **Test first.** Write a test that fails for the right reason, through the public interface,
  then make it pass. A bug fix starts with a test that reproduces the bug.
- **No suppressions.** Fix the cause. If one is truly right, ask in the pull request; it is
  scoped to one rule and one place, with its reason.
- Match the surrounding code; keep functions small and one module to one job. Comments only for a
  reason the code cannot show; the prose check lists each one.
- Tests use fake audio libraries and temporary folders; never point them at your real recordings
  or settings, and never put real recordings, transcripts or tokens in a commit or an issue.
- Tests wait for events, never for time. Only `tests/hang_guards.py` reads the clock: its guards
  give up on a wait that should have ended long before. The gate refuses a sleep, a clock read or
  a short real timeout anywhere else in the tests, and a test fails if PyScribe's own code reads
  the real clock in it: pass that code a `FakeClock`. `tests/conftest.py` lists the reads that
  only bound a wait; the tests of real audio devices (`tests/devices`) are left out.
- Add a line to the top `CHANGELOG.md` section for anything a user would notice.

Open a pull request against `main` with the checklist from the template.
