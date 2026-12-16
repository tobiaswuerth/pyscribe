from dataclasses import replace

from fakes import make_device

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import DeviceKind, RecorderState
from pyscribe.ui.control.device_notices import DeviceChanges, DeviceNotice

MIC = make_device("Mic A")
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT)
LISTED = [MIC, SPEAKERS]
RECORDING = RecorderStatus(RecorderState.RECORDING, devices=frozenset({MIC.id, SPEAKERS.id}))


def test_a_recording_that_goes_well_says_nothing() -> None:
    changes = DeviceChanges()

    assert changes.changes(RECORDING, LISTED) == []
    assert changes.changes(RECORDING, LISTED) == []


def test_a_device_lost_is_told_once() -> None:
    changes = DeviceChanges()
    lost = replace(RECORDING, lost=frozenset({MIC.id}))

    [notice] = changes.changes(lost, LISTED)

    assert notice.kind == "warning"
    assert notice.timeout_ms == 10000
    assert notice.text.startswith("Mic A disconnected during the recording.")
    assert changes.changes(lost, LISTED) == []


def test_a_lost_device_that_is_not_listed_is_not_named() -> None:
    lost = replace(RECORDING, lost=frozenset({"input:gone"}))

    assert DeviceChanges().changes(lost, LISTED) == []


def test_a_device_that_is_back_is_told_as_recorded_again() -> None:
    changes = DeviceChanges()
    changes.changes(replace(RECORDING, lost=frozenset({MIC.id})), LISTED)

    assert changes.changes(RECORDING, LISTED) == [
        DeviceNotice("Mic A is back and recorded again.", "positive", 5000)
    ]


def test_a_lost_device_removed_from_the_recording_is_not_told_as_back() -> None:
    changes = DeviceChanges()
    changes.changes(replace(RECORDING, lost=frozenset({MIC.id})), LISTED)
    removed = replace(RECORDING, devices=frozenset({SPEAKERS.id}))

    assert changes.changes(removed, LISTED) == []


def test_a_reason_for_a_lost_device_stays_until_closed_and_is_told_when_it_changes() -> None:
    changes = DeviceChanges()
    first = replace(RECORDING, lost=frozenset({MIC.id}), lost_reasons={MIC.id: "Busy"})
    changes.changes(replace(first, lost_reasons={}), LISTED)

    [notice] = changes.changes(first, LISTED)

    assert notice == DeviceNotice("Busy", "warning", 0, closable=True)
    assert changes.changes(first, LISTED) == []
    other = replace(first, lost_reasons={MIC.id: "In use by a call"})
    assert [n.text for n in changes.changes(other, LISTED)] == ["In use by a call"]


def test_a_silent_output_is_told_once_with_a_hint() -> None:
    changes = DeviceChanges()
    silent = replace(RECORDING, silent=frozenset({SPEAKERS.id}))

    [notice] = changes.changes(silent, LISTED)

    assert notice.kind == "warning"
    assert (notice.timeout_ms, notice.closable) == (15000, True)
    assert notice.text.startswith("Nothing has played on Speakers B for a minute.")
    assert changes.changes(silent, LISTED) == []
    changes.changes(RECORDING, LISTED)
    assert len(changes.changes(silent, LISTED)) == 1


def test_a_recorder_error_stays_until_closed_and_is_told_once() -> None:
    changes = DeviceChanges()
    failed = replace(RECORDING, error="The disk is full")

    assert changes.changes(failed, LISTED) == [
        DeviceNotice("The disk is full", "negative", 0, closable=True)
    ]
    assert changes.changes(failed, LISTED) == []
    assert [n.text for n in changes.changes(replace(failed, error="Another"), LISTED)] == [
        "Another"
    ]
