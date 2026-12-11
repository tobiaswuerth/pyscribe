"""Code that writes another object's private attribute reaches into its internals."""

from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.patches import patches

ALLOWED = "tools/allowed_patches.toml"


def _test_file(body: str) -> str:
    lines = "".join(f"    {line}\n" for line in body.splitlines())
    return f"def test_it(job, env):\n{lines}"


@pytest.mark.parametrize(
    ("body", "target"),
    [
        ("job._process = env", "job._process"),
        ("del job._process", "job._process"),
        ("job._count += 1", "job._count"),
        ("job._count: int = 1", "job._count"),
        ("job._a, b = env", "job._a"),
        ("env.job.__hidden = 1", "env.job.__hidden"),
        ("[job._x for job._x in env]", "job._x"),
        ('setattr(job, "_process", env)', "job._process"),
        ('delattr(job, "_process")', "job._process"),
        ('object.__setattr__(job, "_process", env)', "job._process"),
        ('object.__delattr__(job, "_process")', "job._process"),
        ('job.__dict__["_process"] = env', "job._process"),
        ('del job.__dict__["_process"]', "job._process"),
        ('vars(job)["_process"] = env', "job._process"),
    ],
)
def test_writing_another_objects_private_attribute_is_refused(
    tmp_path: Path, body: str, target: str
) -> None:
    root = write_repo(tmp_path, {"tests/test_m.py": _test_file(body)})

    problems = patches(root)

    assert len(problems) == 1
    assert problems[0].startswith(f"tests/test_m.py:2: `{target}` ")
    assert ALLOWED in problems[0]


@pytest.mark.parametrize(
    "body",
    [
        "job.process = env",
        "print(job._process)",
        "env.__class__ = type(job)",
        "env.table[job._index] = 1",
        'setattr(job, "process", env)',
        "setattr(job, env.name, env)",
        'print(job.__dict__["_process"])',
        'env.table["_process"] = 1',
    ],
)
def test_public_attributes_reads_and_special_names_may_be_written(
    tmp_path: Path, body: str
) -> None:
    root = write_repo(tmp_path, {"tests/test_m.py": _test_file(body)})

    assert patches(root) == []


def test_an_object_may_write_its_own_private_state(tmp_path: Path) -> None:
    source = (
        "class Job:\n"
        "    def __init__(self):\n"
        "        self._process = None\n"
        "        del self._process\n"
        '        object.__setattr__(self, "_frozen", True)\n'
        '        setattr(self, "_count", 0)\n'
        "\n"
        "    @classmethod\n"
        "    def reset(cls):\n"
        "        cls._count = 0\n"
    )
    root = write_repo(tmp_path, {"src/pyscribe/m.py": source})

    assert patches(root) == []


def _allowed(path: str, target: str, count: int = 1) -> str:
    counted = "" if count == 1 else f"count = {count}\n"
    return (
        f'[[allowed]]\npath = "{path}"\ntarget = "{target}"\n{counted}'
        'reason = "The library builds it in a constructor the test cannot run."\n'
    )


def test_a_write_listed_with_its_reason_is_allowed(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file("job._process = env\njob._process = None"),
            ALLOWED: _allowed("tests/test_m.py", "job._process", count=2),
        },
    )

    assert patches(root) == []


def test_a_listed_write_counts_only_in_its_own_file(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file("job._process = env"),
            "tests/test_n.py": _test_file("job._process = env"),
            ALLOWED: _allowed("tests/test_m.py", "job._process"),
        },
    )

    assert [p.split(":")[0] for p in patches(root)] == ["tests/test_n.py"]


def test_writes_beyond_the_listed_count_are_refused(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file("job._process = env\njob._process = None"),
            ALLOWED: _allowed("tests/test_m.py", "job._process"),
        },
    )

    problems = patches(root)

    assert len(problems) == 1
    assert problems[0].startswith("tests/test_m.py:2: `job._process` x2 ")


def test_an_entry_that_no_longer_matches_the_code_is_reported(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_m.py": _test_file("print(job)"),
            ALLOWED: _allowed("tests/test_m.py", "job._process"),
        },
    )

    assert patches(root) == [
        f"{ALLOWED}: tests/test_m.py writes `job._process` 0 times, not 1; update the entry."
    ]


def test_an_entry_without_a_reason_is_refused(tmp_path: Path) -> None:
    entry = '[[allowed]]\npath = "tests/test_m.py"\ntarget = "job._process"\nreason = " "\n'
    root = write_repo(
        tmp_path, {"tests/test_m.py": _test_file("job._process = env"), ALLOWED: entry}
    )

    with pytest.raises(ValueError, match="give each allowed write a reason"):
        patches(root)
