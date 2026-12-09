"""The same function body written twice is found, whatever its local names."""

from pathlib import Path

from sample_repo import TWIN, write_repo

from tools.twins import twin_functions, twins


def test_the_same_body_twice_is_reported_but_short_bodies_and_docstrings_are_not() -> None:
    sources = {
        "a.py": TWIN.format(name="first"),
        "b.py": 'def second(a):\n    """Doc."""\n' + TWIN.format(name="x").split("\n", 1)[1],
        "c.py": "def short(a):\n    return a\n\n\ndef also_short(a):\n    return a\n",
        "d.py": "async def other(a):\n    b = a - 1\n    c = b * 2\n    return c\n",
    }

    assert twin_functions(sources) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 second"
    ]


def test_twins_of_a_repository_are_found_in_its_python_files(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path, {"a.py": TWIN.format(name="one"), "b.py": TWIN.format(name="two"), "c.pyi": ""}
    )

    assert len(twins(root)) == 1


def _twin_places(**sources: str) -> list[str]:
    return twin_functions({f"{name}.py": text for name, text in sources.items()})


def test_twins_are_listed_by_file_name_whatever_the_order_they_were_read_in() -> None:
    other = TWIN.format(name="second")

    assert _twin_places(b=other, a=TWIN.format(name="first")) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 second"
    ]


def test_a_copy_with_renamed_variables_is_still_a_twin() -> None:
    renamed = "def other(x):\n    y = x + 1\n    z = y * 2\n    return z\n"

    assert _twin_places(a=TWIN.format(name="first"), b=renamed) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 other"
    ]


def test_renamed_loop_with_except_and_comprehension_variables_is_still_a_twin() -> None:
    body = (
        "def {name}({a}):\n"
        "    {t} = []\n"
        "    for {i} in {a}:\n"
        "        try:\n"
        "            {t}.append(parse({i}))\n"
        "        except ValueError as {e}:\n"
        "            log({e}, [{k} for {k} in {t}])\n"
        "    return {t}\n"
    )
    first = body.format(name="f", a="items", t="out", i="item", e="error", k="key")
    second = body.format(name="g", a="rows", t="res", i="row", e="exc", k="cell")

    assert len(_twin_places(a=first, b=second)) == 1


def test_catching_an_error_without_naming_it_is_part_of_the_body() -> None:
    body = (
        "def {name}(a):\n"
        "    try:\n"
        "        b = parse(a)\n"
        "    except ValueError{alias}:\n"
        "        b = None\n"
        "    return b\n"
    )
    unnamed = body.format(name="f", alias="")

    assert len(_twin_places(a=unnamed, b=body.format(name="g", alias=""))) == 1
    assert _twin_places(a=unnamed, b=body.format(name="g", alias=" as error")) == []


def test_bodies_that_differ_in_what_they_call_or_how_names_relate_are_not_twins() -> None:
    sources = {
        "first": "def f(a, b):\n    c = a - b\n    d = c * 2\n    return d\n",
        "swapped": "def g(b, a):\n    c = a - b\n    d = c * 2\n    return d\n",
        "other_number": "def h(a, b):\n    c = a - b\n    d = c * 3\n    return d\n",
        "calls_load": "def i(a):\n    b = load(a)\n    c = b.size\n    return c\n",
        "calls_store": "def j(a):\n    b = store(a)\n    c = b.size\n    return c\n",
        "other_attribute": "def k(a):\n    b = load(a)\n    c = b.length\n    return c\n",
        "global_a": "def m(a):\n    b = a - LIMIT\n    c = b * 2\n    return c\n",
        "global_b": "def n(a):\n    b = a - OTHER\n    c = b * 2\n    return c\n",
    }

    assert _twin_places(**sources) == []


def test_a_function_nested_in_a_twin_does_not_change_how_the_outer_one_compares() -> None:
    outer = (
        "def {name}(a):\n"
        "    {kind} {helper}(b):\n"
        "        c = b + a\n"
        "        return c\n"
        "    d = {helper}(a)\n"
        "    return d\n"
    )
    first = outer.format(name="one", kind="def", helper="inner")
    second = outer.format(name="two", kind="def", helper="helper")
    third = outer.format(name="three", kind="async def", helper="helper")

    assert _twin_places(a=first, b=second) == [
        "Same body written twice; keep one function and call it: a.py:1 one, b.py:1 two"
    ]
    assert _twin_places(a=second, b=third) == []
    fourth = outer.format(name="four", kind="async def", helper="other")
    assert _twin_places(a=third, b=fourth) == [
        "Same body written twice; keep one function and call it: a.py:1 three, b.py:1 four"
    ]


def test_varargs_keyword_only_and_positional_only_parameters_are_local_names() -> None:
    body = (
        "def {name}({signature}):\n"
        "    total = {p} + {v}[0] + {k} + {w}['x']\n"
        "    twice = total + {p}\n"
        "    return twice\n"
    )
    first = body.format(name="f", signature="p, /, *v, k, **w", p="p", v="v", k="k", w="w")
    second = body.format(name="g", signature="q, /, *r, s, **t", p="q", v="r", k="s", w="t")

    assert len(_twin_places(a=first, b=second)) == 1
