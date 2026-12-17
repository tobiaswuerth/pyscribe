from nicegui import ui
from ui_harness import Env, add_run, element_of, select_run, settle

from pyscribe.domain.cuts import Cut
from pyscribe.ui.view.wave_script import MOVE, PRESS, RELEASE

SLOP = 0.001
"""Four pixels of a lane 4000 pixels wide."""


async def editing(env: Env, cuts: tuple[Cut, ...] = ()) -> str:
    info = add_run(env, 1, audio=10)
    if cuts:
        env.store.save_info(info.model_copy(update={"cuts": cuts}))
    await select_run(env, info.id)
    env.user.find(marker=f"edit-audio:{info.id}").click()
    await settle(env)
    return info.id


def lane(env: Env, run_id: str, event: str, args: object) -> None:
    env.user.find(marker=f"lane:{run_id}").trigger(event, args)


async def dragged(env: Env, run_id: str, start: float, end: float) -> None:
    lane(env, run_id, PRESS, [start, False, SLOP])
    lane(env, run_id, MOVE, end)
    lane(env, run_id, RELEASE, end)
    await settle(env)


async def clicked(env: Env, run_id: str, at: float, *, shift: bool = False) -> None:
    lane(env, run_id, PRESS, [at, shift, SLOP])
    lane(env, run_id, RELEASE, at)
    await settle(env)


def readout(env: Env, run_id: str) -> str:
    return str(element_of(env.user, f"readout:{run_id}", ui.label).text)


async def pressed(env: Env, marker: str) -> None:
    env.user.find(marker=marker).click()
    await settle(env)


def parts(env: Env, marker: str) -> list[tuple[str, str]]:
    box = element_of(env.user, marker, ui.element)
    return [
        (next(c for c in e.classes if c in {"selected", "excluded"}), e.style["left"])
        for e in box.descendants()
        if "ps-part" in e.classes
    ]
