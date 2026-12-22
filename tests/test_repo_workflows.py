import re

import pytest
from repo_files import ROOT, read_pyproject, read_text


def test_ci_runs_the_oldest_supported_python() -> None:
    requires = read_pyproject()["project"]["requires-python"]
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    oldest = requires.removeprefix(">=").split(",")[0]
    assert f'UV_PYTHON: "{oldest}"' in ci, f"set UV_PYTHON to {oldest} in ci.yml"


@pytest.mark.parametrize("workflow", ["ci.yml", "highest.yml", "audit.yml"])
def test_every_workflow_step_runs_in_bash_on_every_os(workflow: str) -> None:
    """Windows runners default to PowerShell, where "$SESSION" is not the environment variable."""
    text = read_text(".github", "workflows", workflow).replace("\r\n", "\n")

    assert re.search(r"^defaults:\n  run:\n    shell: bash\b", text, re.MULTILINE), (
        f"give {workflow} defaults: run: shell: bash"
    )
    shells = set(re.findall(r"\bshell:[ \t]*([^\s#}]*)", text))
    assert shells == {"bash"}, f"no job or step of {workflow} may set another shell"


@pytest.mark.parametrize(("workflow", "job"), [("ci.yml", "checks"), ("highest.yml", "highest")])
def test_linux_jobs_that_import_soundcard_start_a_sound_server_first(
    workflow: str, job: str
) -> None:
    """The soundcard library connects to PulseAudio when imported; the runners have none."""
    text = read_text(".github", "workflows", workflow).replace("\r\n", "\n")
    jobs = re.split(r"^  (?=[a-z-]+:\n)", text, flags=re.MULTILINE)
    [found] = [j for j in jobs if j.startswith(f"{job}:")]

    assert "uses: ./.github/actions/pulseaudio" in found, (
        f"start a PulseAudio server in {workflow}'s {job} job"
    )
    assert "pulseaudio --start" in read_text(".github", "actions", "pulseaudio", "action.yml")


def test_two_quick_pushes_release_one_after_the_other_and_tag_the_published_commit() -> None:
    ci = read_text(".github", "workflows", "ci.yml")
    jobs = re.split(r"^  (?=[a-z-]+:\n)", ci, flags=re.MULTILINE)
    release_jobs = [
        j for j in jobs if j.startswith(("release-plan:", "publish:", "github-release:"))
    ]

    assert len(release_jobs) == 3
    for job in release_jobs:
        assert re.search(
            r"concurrency:\s+group: release[^\n]*\n\s+cancel-in-progress: false", job
        ), job
    assert "skip-existing: true" in ci
    assert "git log --first-parent --reverse -G" in ci, "tag the commit whose build is on PyPI"
    assert '--target "$target"' in ci


def _ci_jobs() -> dict[str, str]:
    ci = read_text(".github", "workflows", "ci.yml")
    return {
        name: body
        for job in re.split(r"^  (?=[a-z-]+:\n)", ci, flags=re.MULTILINE)[1:]
        for name, _, body in [job.partition(":\n")]
    }


def test_a_version_is_published_only_after_the_property_tests_ran_with_fresh_examples() -> None:
    jobs = _ci_jobs()

    assert "nox -s properties" in jobs["release-checks"]
    assert "needs.release-plan.outputs.publish == 'true'" in jobs["release-checks"]
    assert re.search(r"needs: \[release-plan, release-checks\b", jobs["publish"])


def test_a_version_is_published_only_after_the_newest_dependencies_were_tested() -> None:
    jobs = _ci_jobs()
    newest = read_text(".github", "workflows", "highest.yml")

    assert "uses: ./.github/workflows/highest.yml" in jobs["release-newest"]
    assert "needs.release-plan.outputs.publish == 'true'" in jobs["release-newest"]
    assert re.search(r"needs: \[[^\]]*\brelease-newest\]", jobs["publish"])
    assert re.search(r"^  workflow_call:$", newest, re.MULTILINE)
    assert "nox -s highest" in newest


def test_ci_installs_the_exact_uv_that_builds_the_package() -> None:
    [backend] = read_pyproject()["build-system"]["requires"]
    assert re.fullmatch(r"uv_build==\d+\.\d+\.\d+", backend), "pin uv_build to one version"
    version = backend.removeprefix("uv_build==")
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    for workflow in workflows:
        text = workflow.read_text(encoding="utf-8").replace("\r\n", "\n")
        steps = re.findall(r"uses: astral-sh/setup-uv@[0-9a-f]{40}[^\n]*\n((?:\s+[^\n]*\n)*)", text)
        assert steps, f"{workflow.name} installs no uv"
        for step in steps:
            assert f'version: "{version}"' in step, f"pin setup-uv to {version} in {workflow.name}"


def test_a_weekly_audit_looks_up_advisories_at_the_locked_lowest_and_newest_versions() -> None:
    audit = read_text(".github", "workflows", "audit.yml").replace("\r\n", "\n")
    nox = read_text("noxfile.py")

    assert re.search(r"schedule:\n\s+- cron: ", audit), "run the audit on a schedule"
    assert "workflow_dispatch:" in audit
    assert "nox -s audit" in audit
    session = nox[nox.index("def audit(") :].split("\n@nox.session", 1)[0]
    for needed in ('"audit"', '"lowest-direct"', '"--upgrade"', '"--locked"'):
        assert needed in session, f"the audit session misses {needed}"
    assert not re.search(r"--ignore[=\"' ]", nox), (
        "accept an advisory only until a release fixes it: --ignore-until-fixed"
    )


def _gate_sessions() -> list[str]:
    gate = re.search(r"nox\.options\.sessions = \[([^\]]*)\]", read_text("noxfile.py"))
    assert gate is not None
    return re.findall(r'"(\w+)"', gate[1])


@pytest.mark.parametrize("session", [*_gate_sessions(), "lowest"])
def test_ci_runs_every_gate_session_and_the_lowest_versions_on_every_os(session: str) -> None:
    ci = read_text(".github", "workflows", "ci.yml").replace("\r\n", "\n")

    assert "os: [ubuntu-latest, windows-latest, macos-latest]" in ci
    matrix = re.search(r"session: \[([^\]]*)\]", ci)
    assert matrix is not None
    assert session in [s.strip() for s in matrix[1].split(",")], f"run {session} on every OS"
