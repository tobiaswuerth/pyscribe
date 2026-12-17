from collections.abc import Callable
from typing import NamedTuple

from nicegui import ui

from pyscribe.domain.jobs import JobStatus
from pyscribe.ui.control.stages import DELETE_AUDIO, EXPORT, STEP_NAMES, TRANSCRIBE, StageState
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.step_actions import StepActions
from pyscribe.ui.view.step_text import StepText

_DOT_ICONS: dict[StageState, str] = {"done": "check"}


class StepLabels(NamedTuple):
    name: ui.label
    details: list[ui.label]


def _dot(state: StageState) -> None:
    with ui.element("span").classes(f"ps-dot {state}"):
        icon = _DOT_ICONS.get(state)
        if icon:
            ui.icon(icon)


def _line(states: tuple[StageState, ...], number: int) -> None:
    with ui.element("div").classes("ps-step-line"):
        before = "none" if number == 0 else "done" if states[number] == "done" else ""
        ui.element("b").classes(before)
        _dot(states[number])
        last = number == len(states) - 1
        after = "none" if last else "done" if states[number + 1] == "done" else ""
        ui.element("b").classes(after)


def _texts(text: StepText, state: StageState) -> StepLabels:
    name = ui.label(text.name).classes(f"ps-step-name {state}")
    shown: list[ui.label] = []
    with ui.element("div").classes("ps-step-detail"):
        for number, (icon, words) in enumerate(text.detail):
            if number:
                ui.label("\u00b7").classes("inline px-1")
            with ui.element("span"):
                if icon:
                    ui.icon(icon).classes("text-sm")
                shown.append(ui.label(words).classes("inline"))
    return StepLabels(name, shown)


def steps(
    view: RunView,
    states: tuple[StageState, ...],
    texts: tuple[StepText, ...],
    actions: StepActions,
    progress: Callable[[JobStatus, StepLabels], None],
) -> list[StepLabels]:
    labels: list[StepLabels] = []
    buttons = (
        None,
        actions.transcript,
        actions.summary,
        actions.export if states[EXPORT] != "pending" else None,
        actions.delete_audio if states[DELETE_AUDIO] in {"next", "ready"} else None,
    )
    with ui.element("div").classes("ps-steps px-3 pt-5 pb-4").mark(f"steps:{view.id}"):
        for number, (state, text, button) in enumerate(zip(states, texts, buttons, strict=True)):
            step = ui.column().classes("ps-step items-stretch gap-0")
            with step.mark(f"step:{STEP_NAMES[number]}"):
                _line(states, number)
                shown = _texts(text, state)
                labels.append(shown)
                running = number == TRANSCRIBE and state == "running"
                if running and shown.details and view.status is not None:
                    progress(view.status, shown)
                with ui.row().classes("justify-center pt-3 min-h-[40px]"):
                    if button is not None:
                        button(view, state)
    return labels
