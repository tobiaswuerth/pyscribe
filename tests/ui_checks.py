from collections.abc import Callable

from nicegui import ui
from nicegui.testing.user import User
from samples import MIC, NOW
from ui_harness import Env, add_run, element_of, marked, select_run, settle, until

from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RecordingState, RunInfo


def old_runs(env: Env, count: int) -> list[str]:
    ids = []
    for day in range(count):
        created = NOW.replace(day=1 + day)
        run_id, _ = env.store.folders.create(created)
        env.store.save_info(
            RunInfo(
                id=run_id,
                created=created,
                duration_s=60,
                state=RecordingState.COMPLETE,
                tracks=(),
            )
        )
        ids.append(run_id)
    return ids


async def open_settings(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle(env)


async def choose_remote(env: Env) -> None:
    await open_settings(env)
    env.user.find(marker="backend").click()
    env.user.find("Remote worker").click()
    await settle(env)


async def titled_and_shown(env: Env) -> tuple[ui.input, RunInfo]:
    info = add_run(env, 1, notes=RunNotes(title="Budget review"))
    await select_run(env, info.id)
    return element_of(env.user, f"title:{info.id}", ui.input), info


def button_of(env: Env, marker: str) -> ui.button:
    return marked(env.user, marker, ui.button)


def hint(user: User, marker: str) -> str:
    target = f"#{element_of(user, marker, ui.button).html_id}"
    [tooltip] = [
        element
        for element in user.find(kind=ui.tooltip).elements
        if element.props["target"] == target
    ]
    return str(tooltip.text)


def list_dots(env: Env, run_id: str) -> list[str]:
    [mini] = [e for e in env.page.run_list.items[run_id].descendants() if "ps-mini" in e.classes]
    return [" ".join(e.classes) for e in mini.descendants() if e.tag == "i"]


async def recorded_again(env: Env) -> str:
    env.user.find(marker="start").click()
    await settle(env)
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await until(
        env, lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.DONE
    )
    return run_id


def record_dismissal(dismissed: list[ui.element]) -> Callable[[ui.element], None]:
    # A browser removes a notification once it is dismissed; the simulated one does not.
    def dismiss(notification: ui.element) -> None:
        dismissed.append(notification)

    return dismiss
