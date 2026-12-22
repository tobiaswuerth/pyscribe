from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    labels_in,
    long_transcript,
    marked,
    markers_from,
    page_env,
    select_run,
    settle,
    until,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.engine.api import EngineEvent, EngineRequest


@pytest.fixture
def requests() -> list[EngineRequest]:
    return []


@pytest.fixture
async def env(tmp_path: Path, requests: list[EngineRequest]) -> AsyncIterator[Env]:
    def play(request: EngineRequest) -> list[EngineEvent]:
        requests.append(request)
        return list(echo_play(request))

    async for e in page_env(tmp_path, play):
        yield e


def _offered(env: Env, run_id: str) -> list[tuple[str, str]]:
    prefix = f"transcribe-with:{run_id}:"
    offered = (m.removeprefix(prefix).split(":") for m in markers_from(env.user, prefix))
    return [(language, model) for language, model in offered]


async def test_every_model_is_offered_the_set_language_first(env: Env) -> None:
    run_id = add_run(env, 1, audio=10).id
    await select_run(env, run_id)

    menu = element_of(env.user, f"transcribe-menu:{run_id}", ui.button).descendants()

    assert [e.text for e in menu if isinstance(e, ui.label) and "ps-label" in e.classes] == [
        "German",
        "English",
    ]
    assert _offered(env, run_id) == [
        ("de", "german-turbo"),
        ("de", "swiss-german"),
        ("de", "parakeet-cpu"),
        ("de", "multilingual-large-v3"),
        ("en", "english-distil"),
        ("en", "english-parakeet"),
        ("en", "multilingual-large-v3"),
    ]
    env.controller.transcription.set_language("en")
    await select_run(env, add_run(env, 2, audio=10).id)
    await select_run(env, run_id)
    assert _offered(env, run_id)[0] == ("en", "english-distil")


def _defaults(env: Env) -> list[str]:
    return [
        marker
        for marker in markers_from(env.user, "transcribe-with:")
        if "default" in labels_in(env.user, marker)
    ]


async def test_only_the_model_the_settings_choose_is_named_the_default(env: Env) -> None:
    run_id = add_run(env, 1, audio=10).id
    await select_run(env, run_id)
    assert _defaults(env) == [f"transcribe-with:{run_id}:de:german-turbo"]

    env.controller.transcription.set_model("multilingual-large-v3")
    other = add_run(env, 2, audio=10).id
    await select_run(env, other)

    assert _defaults(env) == [f"transcribe-with:{other}:de:multilingual-large-v3"]


async def test_a_refused_choice_closes_the_whole_menu(env: Env) -> None:
    done = add_run(env, 1, audio=10, transcript=long_transcript(), status=done_status())
    await select_run(env, done.id)
    menu = element_of(env.user, f"transcript-menu:{done.id}", ui.button)
    [outer, _models] = [e for e in menu.descendants() if isinstance(e, ui.menu)]

    def refuse() -> None:
        msg = "The save folder is being changed; try again in a moment."
        raise InvalidTransitionError(msg)

    env.jobs.switches.before_enqueue = refuse
    outer.open()

    env.user.find(marker=f"transcribe-with:{done.id}:en:english-distil").click()

    await until(env, lambda: env.user.notify.contains("try again in a moment"))
    assert not outer.value


async def test_an_english_meeting_is_transcribed_in_english_this_once(
    env: Env, requests: list[EngineRequest]
) -> None:
    run_id = add_run(env, 1, audio=10).id
    before = env.controller.settings
    await select_run(env, run_id)

    env.user.find(marker=f"transcribe-menu:{run_id}").click()
    await settle(env)
    env.user.find(marker=f"transcribe-with:{run_id}:en:english-distil").click()
    await settle(env)

    await until(
        env,
        lambda: (
            (s := env.jobs.watch.status(run_id)) is not None
            and (s.state, s.model) == (JobState.DONE, "english-distil")
        ),
    )
    assert [(r.options.language, r.options.model) for r in requests] == [("en", "english-distil")]
    assert env.controller.settings == before


async def test_transcribe_itself_still_takes_the_default_at_one_press(
    env: Env, requests: list[EngineRequest]
) -> None:
    run_id = add_run(env, 1, audio=10).id
    await select_run(env, run_id)

    env.user.find(marker=f"transcribe:{run_id}").click()
    await until(env, lambda: len(requests) == 1)

    [request] = requests
    assert (request.options.language, request.options.model) == ("de", "german-turbo")
    await until(env, lambda: has_marker(env.user, f"transcript-menu:{run_id}"))
    assert len(_offered(env, run_id)) == 7
    assert not marked(env.user, f"transcribe-models:{run_id}", ui.menu).value
