from pathlib import Path

from sample_repo import write_repo

from tools.strays import stray_strings, strays


def test_a_string_after_another_or_after_code_is_reported() -> None:
    source = (
        '"""Module."""\n\nLIMIT = 3\n"""Of LIMIT."""\n"""Of nothing."""\n\n\n'
        'def f():\n    """Of f."""\n    x = 1\n    print(x)\n    "Of nothing either."\n'
        'if x:\n    "Of the if, which takes none."\n    y = 2\n'
    )

    assert stray_strings({"a.py": source}) == [
        f"a.py:{line} this string documents nothing: put it under what it describes, or delete it"
        for line in (5, 12, 14)
    ]


def test_a_string_in_an_else_or_finally_block_is_reported_as_in_any_other() -> None:
    blocks = (
        "if x:\n    pass\nelif y:\n    pass\nelse:\n    'stray'\n",
        "for i in x:\n    pass\nelse:\n    'stray'\n",
        "while x:\n    pass\nelse:\n    'stray'\n",
        "try:\n    pass\nexcept E:\n    pass\nelse:\n    'stray'\nfinally:\n    'stray'\n",
        "try:\n    pass\nfinally:\n    LIMIT = 3\n    'Of LIMIT.'\n    'stray'\n",
    )

    found = [stray_strings({"a.py": block}) for block in blocks]

    assert [[problem.split(" ", 1)[0] for problem in problems] for problems in found] == [
        ["a.py:6"],
        ["a.py:4"],
        ["a.py:4"],
        ["a.py:6", "a.py:8"],
        ["a.py:6"],
    ]


def test_an_f_string_is_reported_wherever_it_stands_for_it_documents_nothing() -> None:
    source = 'def f():\n    f"{x} is no docstring"\n\n\nX = 1\nf"Of {X}?"\n"a" f"{X}"\n'

    assert [problem.split(" ", 1)[0] for problem in stray_strings({"a.py": source})] == [
        "a.py:2",
        "a.py:6",
        "a.py:7",
    ]


def test_a_deeply_nested_expression_is_read_too() -> None:
    source = "x = 1" + " + 1" * 1200 + "\ny()\n'Of nothing.'\n"

    assert [problem.split(" ", 1)[0] for problem in stray_strings({"a.py": source})] == ["a.py:3"]


def test_in_a_function_only_an_attribute_takes_a_docstring() -> None:
    source = (
        "class C:\n    def f(self):\n        self.size = 1\n        'Of size.'\n"
        "        if self.size:\n            self.kept: int = 2\n            'Of kept.'\n"
        "            limit = 3\n            'Of nothing.'\n"
        "        class Local:\n            size = 1\n            'Of size.'\n"
        "        both = self.both = 4\n        'Of both, one of which takes none.'\n"
        "        type T = int\n        'Of nothing.'\n"
        "        most: int = 3\n        'Of nothing.'\n"
    )

    assert [problem.split(" ", 1)[0] for problem in stray_strings({"a.py": source})] == [
        "a.py:9",
        "a.py:14",
        "a.py:16",
        "a.py:18",
    ]


def test_docstrings_of_modules_classes_functions_and_assignments_are_in_place() -> None:
    source = (
        '"""Module."""\n\n\nclass C:\n    """Of C."""\n\n    size: int = 1\n    """Of size."""\n'
        '\n\nasync def g():\n    """Of g."""\n\n\ntype T = int\n"""Of T."""\n'
        "h = lambda: 1\n\n\ndef k():\n    print()\n    ...\n"
    )

    assert stray_strings({"a.py": source}) == []


def test_strays_of_a_repository_are_found_in_its_python_files(tmp_path: Path) -> None:
    stray = 'X = 1\n"""X."""\n"""Y."""\n'
    root = write_repo(tmp_path, {"a.py": stray, "b.pyi": stray})
    (root / "c.py").write_bytes(b"\xef\xbb\xbf" + stray.encode())

    assert [problem.split(" ", 1)[0] for problem in strays(root)] == ["a.py:3", "c.py:3"]
