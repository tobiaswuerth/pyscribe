from collections.abc import Iterable

WHEEL_PREFIXES = ("pyscribe/", "pyscribe_app-")
WHEEL_REQUIRED = "pyscribe/py.typed"


def wheel_problems(names: Iterable[str]) -> list[str]:
    files = list(names)
    stray = [name for name in files if not name.startswith(WHEEL_PREFIXES)]
    problems = [f"The wheel holds files outside the package: {stray}"] if stray else []
    if WHEEL_REQUIRED not in files:
        problems.append(
            f"The wheel lacks {WHEEL_REQUIRED}, which the 'Typing :: Typed' classifier promises."
        )
    return problems
