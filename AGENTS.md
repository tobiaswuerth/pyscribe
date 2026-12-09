# PyScribe: notes for coding agents

The rules for contributions are in [CONTRIBUTING.md](CONTRIBUTING.md); the commands and the code
layout are in the [README](README.md#development). This file records what they leave open.

## Gate

- The gate is `uv run nox`: green means it passed. Run it before every commit.
- Before a push, `uv run nox -s push` runs the gate and the lowest dependency versions from fresh
  clones of HEAD (the pre-push hook does this).
- While the gate or the push checks run, leave the working tree alone.
- Mutation tests of changed code: `uv run nox -s mutants -- "pyscribe.domain.search*"` (mutmut,
  in WSL on Windows). mutmut maps tests to functions imperfectly, so a survivor is a candidate:
  rerun it by hand in the copy's `mutants/` folder, with `PYTHONPATH=src` and
  `MUTANT_UNDER_TEST=<its name>` set, against the tests of its module before writing a test.

## Decisions of the owner

- Size limits, checked by `python -m tools limits`: modules of at most 400 lines, classes of at
  most 10 methods. Functions: at most 50 statements, 5 parameters, cyclomatic complexity 10 (ruff)
  and cognitive complexity 15 (complexipy).
- Libraries listed as contained in the import-linter contracts of `pyproject.toml` are imported by
  their one owning module; numpy, pydantic, platformdirs, httpx2, soundfile, sounddevice, av and
  NiceGUI are shared within their layer.
- mypy runs without `disallow_any_decorated`: Hypothesis's `@given` types every property test as
  `Callable[..., None]`, which no code here can change.
- Summaries run only through command-line tools that can be kept from using tools on the
  transcript, which is untrusted text: Claude Code, Pi and OpenClaw with every tool off, and Codex
  in its read-only sandbox. Any other tool is the user's own "custom command".

## Before a release

1. `uv run nox -s properties`: the property tests with fresh random examples.
2. `uv run nox -s audit`: known advisories at the locked, the lowest and the newest versions.
3. Once a release is published, its stored files go into `tests/upgrades/<version>`: the next
   release must read them, and a test fails until they are there. Install the release without
   its dependencies (the files need none but pydantic and platformdirs) and run the writer:

   ```sh
   uv venv --python 3.12 .nox/fixtures
   uv pip install --python .nox/fixtures --no-deps pyscribe-app==<version>
   uv pip install --python .nox/fixtures pydantic platformdirs
   .nox/fixtures/Scripts/python tests/upgrades/write_fixtures.py  # bin/python elsewhere
   ```
