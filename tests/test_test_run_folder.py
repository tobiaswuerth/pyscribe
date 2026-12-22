import getpass
import os
import sys
import tempfile
from pathlib import Path

import pytest
from conftest import RUN_FOLDER_VARIABLE
from hang_guards import SESSION_TIMEOUT_S, SESSION_WAIT_S
from inner_sessions import copy_the_conftest_into


def _temp_of_its_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    temp = tmp_path / "temp"
    temp.mkdir()
    for variable in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(variable, str(temp))
    monkeypatch.delenv(RUN_FOLDER_VARIABLE, raising=False)
    return temp


def test_the_folders_of_a_run_live_in_one_folder_in_the_temporary_folder() -> None:
    run = Path(os.environ[RUN_FOLDER_VARIABLE])
    home = Path(os.environ["HOME"]).parent
    caches = Path(os.environ["MPLCONFIGDIR"]).parent

    assert Path(tempfile.gettempdir()).parent == run
    assert run.name.startswith("pyscribe-test-run-")
    assert home.parent == run
    assert caches.parent == run


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_worker_that_ends_abruptly_leaves_no_folder_behind(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_abrupt="""
        import os


        def test_ends_its_worker():
            os._exit(1)
        """
    )
    temp = _temp_of_its_own(monkeypatch, tmp_path)

    result = pytester.runpytest_subprocess("-n", "1", timeout=SESSION_WAIT_S)

    result.stdout.fnmatch_lines(["*crashed while running*test_ends_its_worker*"])
    assert [entry.name for entry in temp.iterdir() if entry.name.startswith("pyscribe-")] == []


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_what_the_code_leaves_in_the_temporary_folder_goes_with_the_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_leaving="""
        import tempfile


        def test_leaves_a_folder():
            tempfile.mkdtemp(prefix="pyscribe-summary-")
        """
    )
    temp = _temp_of_its_own(monkeypatch, tmp_path)

    result = pytester.runpytest_subprocess("-n", "0", timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1)
    assert [entry.name for entry in temp.iterdir() if entry.name.startswith("pyscribe-")] == []


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_run_whose_folder_cannot_be_removed_fails_and_says_so(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_stuck="""
        import os
        import stat
        from pathlib import Path


        def test_leaves_a_file_that_cannot_be_deleted():
            locked = Path(os.environ["PYSCRIBE_TEST_RUN_FOLDER"]) / "locked"
            locked.mkdir()
            (locked / "kept").write_text("x")
            (locked / "kept").chmod(stat.S_IREAD)
            locked.chmod(stat.S_IREAD | stat.S_IEXEC)
        """
    )
    temp = _temp_of_its_own(monkeypatch, tmp_path)

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*could not remove its temporary folder*"])
    [run] = temp.glob("pyscribe-test-run-*")
    (run / "locked").chmod(0o700)
    (run / "locked" / "kept").chmod(0o600)


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_file_a_worker_keeps_open_until_it_ends_does_not_fail_the_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_open="""
        import os
        from pathlib import Path

        KEPT = []


        def test_keeps_a_file_open():
            KEPT.append((Path(os.environ["MPLCONFIGDIR"]).parent / "kept").open("w"))
        """
    )
    temp = _temp_of_its_own(monkeypatch, tmp_path)

    result = pytester.runpytest_subprocess("-n", "1", timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.OK
    assert [entry.name for entry in temp.iterdir() if entry.name.startswith("pyscribe-")] == []


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_pytest_removing_an_old_run_with_a_folder_named_like_a_store_does_not_fail_the_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tests = pytester.mkdir("tests")  # as in the repository, whose root the run starts in
    copy_the_conftest_into(tests)
    (tests / "test_nothing.py").write_text("def test_nothing(tmp_path):\n    pass\n", "utf-8")
    temp = _temp_of_its_own(monkeypatch, tmp_path)
    old_run = temp / f"pytest-of-{getpass.getuser()}" / "garbage-old-run"
    (old_run / "recordings").mkdir(parents=True)
    (old_run / "recordings" / "kept").write_text("x", encoding="utf-8")

    # pytester gives its runs a temporary root of their own; pytest's usual one is wanted here.
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    result = pytester.run(
        sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests", timeout=SESSION_WAIT_S
    )

    assert result.ret == pytest.ExitCode.OK
    assert not old_run.exists()
