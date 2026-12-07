"""The temporary home every test runs against, and how the test run is set up (see conftest.py)."""

import gc
import os
import shutil
import tempfile
from pathlib import Path

import platformdirs
import pytest
from conftest import MODELS_CACHE_VARIABLE
from fakes import WAIT_S

from pyscribe.engine.models import models_dir
from pyscribe.engine.process import TELEMETRY_OFF
from pyscribe.storage.settings import Settings, default_settings_path
from pyscribe.summary.claude_cli import ClaudeCli, SummaryError

CONFTEST = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")


def _unused_home() -> Path:
    return Path(os.environ["HOME"]).parent


def test_default_stores_point_into_the_unused_home() -> None:
    home = _unused_home()
    assert home.name.startswith("pyscribe-unused-home-")
    assert home.parent == Path(tempfile.gettempdir())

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
        ClaudeCli(timeout_s=WAIT_S).summarize(
            "[00:00:01] Speaker 1: Hallo", "haiku", language="German"
        )


def test_a_test_writing_into_the_default_home_fails_the_run(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(
        test_careless="""
        import platformdirs


        def test_saves_settings_in_the_default_place():
            folder = platformdirs.user_config_path("PyScribe")
            folder.mkdir(parents=True)
            (folder / "settings.json").write_text("{}")
        """
    )

    result = pytester.runpytest_subprocess()

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*wrote into the default home*settings.json*"])


def test_the_models_tests_keep_their_downloads_in_the_folder_they_are_given(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(
        test_cache="""
        import os


        def test_downloads_land_in_the_given_folder():
            assert os.environ["HF_HOME"] == os.environ["PYSCRIBE_TEST_MODELS_CACHE"]
            assert os.environ["HOME"] != os.environ["HF_HOME"]
        """
    )
    monkeypatch.setenv(MODELS_CACHE_VARIABLE, str(tmp_path / "downloads"))

    result = pytester.runpytest_subprocess()

    assert result.ret == pytest.ExitCode.OK


def test_tests_that_need_downloads_or_audio_devices_run_only_when_named(
    pytester: pytest.Pytester,
) -> None:
    """`nox -s models` and `nox -s audio` name their folders; other runs need not import them."""
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(test_unit="def test_unit():\n    pass\n")
    for folder in ("models", "devices"):
        (pytester.path / folder).mkdir()
        (pytester.path / folder / f"test_{folder}.py").write_text("def test_it():\n    pass\n")

    plain = pytester.runpytest_subprocess()
    named = pytester.runpytest_subprocess("models", "devices")

    plain.assert_outcomes(passed=1)
    named.assert_outcomes(passed=2)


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

    result = pytester.runpytest_subprocess()

    result.assert_outcomes(passed=1)


def test_what_collection_built_is_left_out_of_garbage_collection() -> None:
    """Frozen objects are no longer walked by garbage collection.

    NiceGUI's user fixture collects twice per test; walking every module and collected test each
    time cost minutes per run.
    """
    assert gc.get_freeze_count() > len(gc.get_objects())
