from fakes import make_device

from pyscribe.domain.devices import DeviceKind, distinct_ids


def test_devices_without_a_twin_keep_their_ids_and_names() -> None:
    found = [(make_device("Mic A"), 0), (make_device("Mic B"), 1)]

    assert distinct_ids(found) == found


def test_later_devices_of_the_same_kind_and_name_are_numbered() -> None:
    found = [(make_device("USB Mic"), i) for i in range(3)]

    result = distinct_ids(found)

    assert [(d.id, d.name, handle) for d, handle in result] == [
        ("input:USB Mic", "USB Mic", 0),
        ("input:USB Mic (2)", "USB Mic (2)", 1),
        ("input:USB Mic (3)", "USB Mic (3)", 2),
    ]


def test_a_microphone_and_a_speaker_with_the_same_name_are_not_twins() -> None:
    found = [
        (make_device("Headset", DeviceKind.INPUT), 0),
        (make_device("Headset", DeviceKind.OUTPUT), 1),
    ]

    assert [d.id for d, _ in distinct_ids(found)] == ["input:Headset", "output:Headset"]


def test_a_number_that_a_real_device_already_has_is_not_given_twice() -> None:
    found = [
        (make_device("USB Mic"), 0),
        (make_device("USB Mic (2)"), 1),
        (make_device("USB Mic"), 2),
    ]

    assert [d.id for d, _ in distinct_ids(found)] == [
        "input:USB Mic",
        "input:USB Mic (2)",
        "input:USB Mic (3)",
    ]
