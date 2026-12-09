"""Helpers the tests of actions on several recordings share."""

from nicegui import ui
from ui_harness import (
    NOW,
    Env,
    add_run,
    done_status,
    element_of,
    long_transcript,
    settle,
)

from pyscribe.domain.notes import RunNotes, Summary

CTRL = {"ctrlKey": True}


SUMMARY = Summary(markdown="## Summary\n\nKurz.", model="haiku", created=NOW)


async def select_all(env: Env, run_ids: list[str]) -> None:
    """List the recordings again and select them all: one with a click, the rest with Ctrl."""
    env.user.find(marker="refresh-runs").click()
    await settle()
    first, *rest = run_ids
    env.user.find(marker=f"run:{first}").click()
    for run_id in rest:
        env.user.find(marker=f"run:{run_id}").trigger("click", CTRL)
    await settle()


def button(env: Env, marker: str) -> ui.button:
    return element_of(env.user, marker, ui.button)


async def press(env: Env, marker: str) -> None:
    env.user.find(marker=marker).click()
    await settle()


async def confirm(env: Env) -> None:
    await press(env, "confirm")


def transcribed(env: Env, day: int, **notes: str) -> str:
    return add_run(
        env,
        day,
        audio=100,
        transcript=long_transcript(),
        status=done_status(),
        notes=RunNotes(title=notes.get("title")),
    ).id
