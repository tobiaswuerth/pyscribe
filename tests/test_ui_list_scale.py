from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import override

import pytest
from ui_harness import Env, add_run, echo_play, page_env, reload_folder, settle

from pyscribe.domain.search import Hit
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.views import RunView

ROWS = 60
COMPARISONS_PER_ROW = 30


class _Counted(str):
    __slots__ = ()
    comparisons = 0

    @override
    def __eq__(self, other: object) -> bool:
        type(self).comparisons += 1
        return str.__eq__(self, other)

    @override
    def __hash__(self) -> int:
        return str.__hash__(self)


class _FindsAll(RunSearch):
    @override
    def find(self, query: str, views: Sequence[RunView]) -> list[Hit]:
        return [Hit(_Counted(view.id), 0, 0, None) for view in views]


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, search=_FindsAll):
        yield e


async def test_rebuilding_a_list_where_all_rows_are_found_and_marked_compares_ids_in_linear_time(
    env: Env,
) -> None:
    ids = [add_run(env, 1 + number % 28).id for number in range(ROWS)]
    reload_folder(env.user)
    await settle(env)
    await env.page.listing.search("meeting")
    state = env.page.w.state
    state.marked = [_Counted(run_id) for run_id in ids]
    _Counted.comparisons = 0

    _ = env.page.run_list.entries.refresh()
    await settle(env)

    assert _Counted.comparisons <= COMPARISONS_PER_ROW * ROWS
