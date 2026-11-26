from pathlib import Path

import pytest

from pyscribe.storage.instance import AlreadyRunningError, hold_instance_lock


def test_a_second_instance_with_the_same_settings_is_refused(tmp_path: Path) -> None:
    settings = tmp_path / "PyScribe" / "settings.json"

    first = hold_instance_lock(settings)
    with pytest.raises(AlreadyRunningError, match="already running"):
        hold_instance_lock(settings)
    other_profile = hold_instance_lock(tmp_path / "other.json")

    first.close()  # the first instance exits (the OS also releases the lock if it crashes)
    hold_instance_lock(settings).close()
    other_profile.close()
