"""What a built wheel may hold."""

from tools.wheel import wheel_problems


def test_a_wheel_holds_only_the_package_and_its_typing_marker() -> None:
    good = [
        "pyscribe/__init__.py",
        "pyscribe/py.typed",
        "pyscribe_app-2.0.0.dist-info/METADATA",
    ]
    assert wheel_problems(good) == []
    assert wheel_problems(["pyscribe/__init__.py", "tools/checks.py", "tests/a.py"]) == [
        "The wheel holds files outside the package: ['tools/checks.py', 'tests/a.py']",
        "The wheel lacks pyscribe/py.typed, which the 'Typing :: Typed' classifier promises.",
    ]
