import gc
import os
import shutil
import sys
import textwrap
from pathlib import Path

import platformdirs
import pytest
from conftest import HYPOTHESIS_PROFILE_VARIABLE, MODELS_CACHE_VARIABLE, RUN_FOLDER_VARIABLE
from hang_guards import SESSION_TIMEOUT_S, SESSION_WAIT_S, WAIT_S
from hypothesis import settings
from inner_sessions import copy_the_conftest_into

from pyscribe.engine.models import models_dir
from pyscribe.engine.process import TELEMETRY_OFF
from pyscribe.storage.settings import Settings, default_settings_path
from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.prompt import SummaryError
from pyscribe.summary.runner import Runner


def _unused_home() -> Path:
    return Path(os.environ["HOME"]).parent


def test_default_stores_point_into_the_unused_home() -> None:
    home = _unused_home()
    assert home.name.startswith("pyscribe-unused-home-")
    assert home.parent == Path(os.environ[RUN_FOLDER_VARIABLE])

    for path in (default_settings_path(), models_dir(), Settings().save_dir):
        assert path.is_relative_to(home), path
    assert Path(os.environ["HF_HOME"]).is_relative_to(home)
    assert platformdirs.user_documents_path().is_relative_to(home)


@pytest.mark.parametrize("variable", ["MPLCONFIGDIR", "PULSE_COOKIE"])
def test_library_files_go_to_a_test_folder_outside_the_home(variable: str) -> None:
    """Matplotlib keeps a cache and libpulse writes its cookie wherever they are told."""
    path = Path(os.environ[variable])

    assert path.parent.name.startswith("pyscribe-test-caches-")
    assert not path.is_relative_to(_unused_home())


def test_tests_that_load_the_ml_libraries_themselves_send_no_telemetry() -> None:
    """Like the engine process: on Linux, ONNX Runtime writes a device id into the cache."""
    assert {name: os.environ.get(name) for name in TELEMETRY_OFF} == TELEMETRY_OFF


def test_the_claude_command_tests_could_reach_only_fails() -> None:
    """The real one sends the transcript out and costs money."""
    found = shutil.which("claude")
    assert found is not None
    assert Path(found).parent.parent.name.startswith("pyscribe-test-caches-")

    with pytest.raises(SummaryError, match=r"exit code 97.*A test ran the claude command"):
        ClaudeCli(runner=Runner(timeout_s=WAIT_S)).summarize(
            "[00:00:01] Speaker 1: Hallo", "haiku", language="German"
        )


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_test_writing_into_the_default_home_fails_the_run(pytester: pytest.Pytester) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_careless="""
        import platformdirs


        def test_saves_settings_in_the_default_place():
            folder = platformdirs.user_config_path("PyScribe")
            folder.mkdir(parents=True)
            (folder / "settings.json").write_text("{}")
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*wrote into the default home*settings.json*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_the_models_tests_keep_their_downloads_in_the_folder_they_are_given(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_cache="""
        import os


        def test_downloads_land_in_the_given_folder():
            assert os.environ["HF_HOME"] == os.environ["PYSCRIBE_TEST_MODELS_CACHE"]
            assert os.environ["HOME"] != os.environ["HF_HOME"]
        """
    )
    monkeypatch.setenv(MODELS_CACHE_VARIABLE, str(tmp_path / "downloads"))

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.OK


@pytest.mark.timeout(SESSION_TIMEOUT_S)
@pytest.mark.parametrize(("named", "passed"), [((), 1), (("models", "devices"), 2)])
def test_tests_that_need_downloads_or_audio_devices_run_only_when_named(
    pytester: pytest.Pytester, named: tuple[str, ...], passed: int
) -> None:
    """`nox -s models` and `nox -s audio` name their folders; other runs need not import them."""
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(test_unit="def test_unit():\n    pass\n")
    for folder in ("models", "devices"):
        (pytester.path / folder).mkdir()
        (pytester.path / folder / f"test_{folder}.py").write_text("def test_it():\n    pass\n")

    result = pytester.runpytest_subprocess(*named, timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=passed)


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_pytester_run_reads_only_its_own_configuration(pytester: pytest.Pytester) -> None:
    """Not the settings of a checkout around its temporary folder (`nox -s fresh` puts it in one).

    With those it collects from that checkout down, through other tests' temporary folders.
    """
    pytester.makepyfile(
        test_root="""
        from pathlib import Path


        def test_rooted_in_its_own_folder(pytestconfig):
            here = Path.cwd().resolve()
            assert pytestconfig.rootpath.resolve() == here
            assert pytestconfig.inipath is not None
            assert pytestconfig.inipath.resolve().parent == here
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1)


def test_what_collection_built_is_left_out_of_garbage_collection() -> None:
    """Frozen objects are no longer walked by garbage collection.

    NiceGUI's user fixture collects twice per test; walking every module and collected test each
    time cost minutes per run.
    """
    assert gc.get_freeze_count() > len(gc.get_objects())


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_test_that_opens_a_file_outside_its_folders_fails_the_run(
    pytester: pytest.Pytester,
) -> None:
    """Like a real recording or settings file elsewhere: refused even where nothing is found."""
    copy_the_conftest_into(pytester.path)
    probe = Path(Path.cwd().anchor) / "pyscribe-store-guard-probe" / "settings.json"
    pytester.makepyfile(
        test_nosy=f"""
        import pytest
        from pathlib import Path


        def test_reads_a_store_it_does_not_own():
            with pytest.raises(FileNotFoundError):  # where a careless test expects nothing
                Path({str(probe)!r}).read_text()
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*opened*pyscribe-store-guard-probe*outside*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
@pytest.mark.parametrize(
    "touch",
    [
        "os.chmod(store, 0o600)",
        "os.utime(store)",
        "os.truncate(store, 0)",
        "os.link(store, 'stolen')",
        "os.link('mine', store)",
        "os.symlink('mine', store)",
    ],
)
def test_a_store_changed_without_being_opened_fails_the_run(
    pytester: pytest.Pytester, touch: str
) -> None:
    copy_the_conftest_into(pytester.path)
    probe = Path(Path.cwd().anchor) / "pyscribe-store-guard-probe" / "settings.json"
    pytester.makepyfile(
        test_nosy=f"""
        import os
        from contextlib import suppress

        store = {str(probe)!r}


        def test_changes_a_store_it_does_not_own():
            with suppress(OSError):
                {touch}
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*opened*pyscribe-store-guard-probe*outside*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_the_guard_ends_with_the_run_in_a_process_that_goes_on(
    pytester: pytest.Pytester,
) -> None:
    """A tool that runs the tests in its own process, as mutmut does, then reads its own files."""
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(test_quiet="def test_nothing():\n    pass\n")
    probe = Path(Path.cwd().anchor) / "pyscribe-store-guard-probe" / "after-the-run.txt"
    pytester.path.joinpath("run.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "import pytest\n"
        'code = pytest.main(["-q", "-p", "no:cacheprovider", "test_quiet.py"])\n'
        "try:\n"
        f"    Path({str(probe)!r}).read_text()\n"
        "except FileNotFoundError:\n"
        '    print("read after the run")\n'
        "sys.exit(int(code))\n",
        encoding="utf-8",
    )

    result = pytester.run(sys.executable, "run.py", timeout=SESSION_WAIT_S)

    assert result.ret == 0
    result.stdout.fnmatch_lines(["read after the run"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["one-process", "parallel"])
def test_a_store_opened_by_code_that_hides_the_error_fails_the_run(
    pytester: pytest.Pytester, workers: list[str]
) -> None:
    """A library that catches every error (as one reading fonts does) cannot hide the attempt."""
    copy_the_conftest_into(pytester.path)
    probe = Path(Path.cwd().anchor) / "pyscribe-store-guard-probe" / "settings.json"
    pytester.makepyfile(
        test_hidden=f"""
        from pathlib import Path


        def test_reads_a_store_and_hides_it():
            try:
                Path({str(probe)!r}).read_text()
            except Exception:
                pass
        """
    )

    result = pytester.runpytest_subprocess(*workers, timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*opened*outside*pyscribe-store-guard-probe*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_font_is_read_wherever_it_was_installed(pytester: pytest.Pytester) -> None:
    """A program may install its fonts in its own folder; libraries that draw text read them.

    macOS keeps fonts in folders such as /Network/Library/Fonts, which they list.
    """
    copy_the_conftest_into(pytester.path)
    fonts = Path(Path.cwd().anchor) / "pyscribe-store-guard-probe" / "Fonts"
    pytester.makepyfile(
        test_fonts=f"""
        import os
        import pytest
        from pathlib import Path


        def test_reads_a_font():
            with pytest.raises(FileNotFoundError):
                Path({str(fonts / "Fixture-Bold.ttf")!r}).read_bytes()


        def test_lists_fonts():
            for folder in ({str(fonts)!r}, {str(fonts / "Supplemental")!r}):
                with pytest.raises(FileNotFoundError):
                    os.listdir(folder)
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.OK


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_the_folders_above_the_repository_may_be_listed_but_no_other(
    pytester: pytest.Pytester,
) -> None:
    """Coverage.py lists them to learn how a path is spelled; one beside them may be a store."""
    copy_the_conftest_into(pytester.path)
    root = Path(Path(__file__).anchor)
    beside = root / "pyscribe-store-guard-probe"
    pytester.makepyfile(
        test_listing=f"""
        import os
        import pytest


        def test_lists_the_drive_the_repository_is_on():
            assert os.listdir({str(root)!r})


        def test_lists_a_folder_beside_it():
            with pytest.raises(FileNotFoundError):
                os.listdir({str(beside)!r})
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*test_lists_a_folder_beside_it*StoreGuard*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_test_given_a_text_too_long_for_its_id_is_refused(pytester: pytest.Pytester) -> None:
    """Older pytest spells a parameter out in the id it keeps in an environment variable."""
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_long="""
        import pytest


        @pytest.mark.parametrize("text", ["x" * 2000])
        def test_with_a_long_value(text):
            assert text
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*Build the long texts*test_with_a_long_value*"])


def test_property_tests_draw_the_same_examples_in_every_gate_run() -> None:
    """A failure then reproduces; `nox -s properties` draws fresh ones before a release."""
    current = settings.default
    assert current is not None
    assert current.derandomize
    assert current.database is None
    assert os.environ.get(HYPOTHESIS_PROFILE_VARIABLE, "gate") == "gate"


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_store_reached_through_a_link_in_tmp_path_fails_the_run(
    pytester: pytest.Pytester,
) -> None:
    tests = pytester.mkdir("tests")  # the conftest takes the folder above it for the repository
    copy_the_conftest_into(tests)
    store = pytester.mkdir("recordings")
    (tests / "test_link.py").write_text(
        textwrap.dedent(
            f"""
            import os
            import sys
            from pathlib import Path


            def test_writes_through_a_link(tmp_path):
                link = tmp_path / "link"
                if sys.platform == "win32":
                    import _winapi

                    _winapi.CreateJunction({str(store)!r}, str(link))
                else:
                    os.symlink({str(store)!r}, link)
                (link / "kept").write_text("x")
            """
        ),
        encoding="utf-8",
    )

    result = pytester.runpytest_subprocess("tests", timeout=SESSION_WAIT_S)

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*opened*kept*outside*"])
    assert not (store / "kept").exists()
