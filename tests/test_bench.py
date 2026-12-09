import bench
import pytest
from fleurs import Clip


@pytest.mark.parametrize("count", ["0", "-3", "many"])
def test_the_benchmark_needs_at_least_one_clip(
    capsys: pytest.CaptureFixture[str], count: str
) -> None:
    def fetch_clips(*_args: object) -> list[Clip]:
        pytest.fail("the clips were fetched")

    with pytest.raises(SystemExit) as exited:
        bench.main(["--clips", count], fetch_clips=fetch_clips)

    assert exited.value.code == 2
    assert "--clips: must be a whole number of at least 1" in capsys.readouterr().err
