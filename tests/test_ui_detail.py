import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from samples import MIC
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    hides,
    item_text,
    label_texts,
    labels_in,
    long_transcript,
    marked,
    page_env,
    reload_folder,
    sees,
    select_run,
    settle,
    start_recording,
    transcribed_recording,
    until,
)

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.ui.formatting import transcript_html


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_missing_transcript_is_explained_instead_of_copied(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)
    (env.store.folders.run_dir(run_id) / "transcript.json").unlink()  # e.g. deleted in Explorer

    user.find(marker=f"run:{run_id}").click()
    await settle(env)

    await sees(user, "transcript file is missing")
    await hides(user, marker=f"copy:{run_id}")


async def test_a_transcript_that_vanished_is_not_copied(env: Env) -> None:
    run_id = await transcribed_recording(env)
    (env.store.folders.run_dir(run_id) / "transcript.json").unlink()

    env.user.find(marker=f"copy:{run_id}").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("missing or unreadable"))
    assert env.clipboard.texts == []


async def test_cancelled_dialogs_change_nothing(env: Env, tmp_path: Path) -> None:
    env.user.find(marker="settings").click()
    await settle(env)
    env.user.find(marker="browse").click()
    await settle(env)
    env.user.find(marker="add-file").click()
    await settle(env)

    assert env.controller.folder.path == tmp_path / "runs"
    assert env.store.listing.runs() == []


MISSING_TRANSCRIPT = "The transcript file is missing or unreadable."


SIZE_LABEL = re.compile(r"\d+(\.\d)? (B|kB|MB)")


async def test_the_transcript_is_shown_when_it_exists_or_the_job_is_done(env: Env) -> None:
    user = env.user
    plain = add_run(env, 1)
    stored = add_run(env, 2, transcript=long_transcript())
    lost = add_run(env, 3, status=done_status())

    await select_run(env, plain.id)
    assert not has_marker(user, f"text:{plain.id}")
    assert MISSING_TRANSCRIPT not in label_texts(user)
    assert "Transcript" not in label_texts(user)

    await select_run(env, stored.id)
    assert element_of(user, f"text:{stored.id}", ui.html).content == transcript_html(
        long_transcript()
    )
    assert MISSING_TRANSCRIPT not in label_texts(user)

    await select_run(env, lost.id)
    assert MISSING_TRANSCRIPT in label_texts(user)
    assert not has_marker(user, f"text:{lost.id}")


async def test_a_reload_leaves_the_transcript_being_read_as_it_is(env: Env) -> None:
    stored = add_run(env, 2, transcript=long_transcript())
    await select_run(env, stored.id)
    shown = element_of(env.user, f"text:{stored.id}", ui.html)

    reload_folder(env.user)
    await settle(env)

    assert element_of(env.user, f"text:{stored.id}", ui.html) is shown


async def test_details_that_cannot_be_read_leave_the_transcript_unreadable(env: Env) -> None:
    user = env.user
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())

    env.store.switches.size_error = OSError(f"cannot read {info.id}")
    await select_run(env, info.id)

    assert user.notify.contains(f"cannot read {info.id}")
    assert MISSING_TRANSCRIPT in label_texts(user)
    assert not has_marker(user, f"text:{info.id}")


async def test_a_transcribed_recording_is_described_by_its_steps_and_meta_line(env: Env) -> None:
    user = env.user
    info = add_run(env, 1, audio=2500, transcript=long_transcript(), status=done_status())

    await select_run(env, info.id)

    assert {"Transcribed", "2", "1,202 words"} <= set(labels_in(user, "step:transcribe"))
    assert "2.5 kB" in labels_in(user, f"meta:{info.id}")


async def test_an_untranscribed_recording_has_no_word_counts(env: Env) -> None:
    user = env.user
    info = add_run(env, 1, audio=1000)

    await select_run(env, info.id)

    assert "Recorded" in labels_in(user, "step:record")
    assert "1.0 kB" in labels_in(user, f"meta:{info.id}")
    assert not [label for label in label_texts(user) if label.endswith(("word", "words"))]
    assert not has_marker(user, f"counts:{info.id}")


async def test_the_meta_line_omits_the_size_of_deleted_audio(env: Env) -> None:
    user = env.user
    info = add_run(env, 1, transcript=long_transcript(), status=done_status(), audio_deleted=True)

    await select_run(env, info.id)

    assert {"Transcribed", "2", "1,202 words"} <= set(labels_in(user, "step:transcribe"))
    assert not [label for label in label_texts(user) if SIZE_LABEL.fullmatch(label)]


async def test_the_transcribe_button_says_again_only_after_a_transcription(env: Env) -> None:
    user = env.user
    fresh = add_run(env, 1, audio=10)
    done = add_run(env, 2, audio=10, transcript=long_transcript(), status=done_status())
    failed = add_run(env, 3, audio=10, status=JobStatus(state=JobState.FAILED, error="x"))

    for info in (fresh, failed):
        await select_run(env, info.id)
        assert element_of(user, f"transcribe:{info.id}", ui.button).text == "Transcribe"
        assert not has_marker(user, f"transcript-menu:{info.id}")

    await select_run(env, done.id)
    user.find(marker=f"transcript-menu:{done.id}").click()
    await settle(env)
    assert (
        item_text(element_of(user, f"transcribe-again:{done.id}", ui.menu_item))
        == "Transcribe again"
    )


async def test_the_models_to_transcribe_again_with_open_on_hover(env: Env) -> None:
    done = add_run(env, 2, audio=10, transcript=long_transcript(), status=done_status())
    await select_run(env, done.id)
    env.user.find(marker=f"transcript-menu:{done.id}").click()
    await settle(env)

    env.user.find(marker=f"transcribe-again:{done.id}").trigger("mouseenter")
    await settle(env)
    assert marked(env.user, f"transcribe-models:{done.id}", ui.menu).value
    env.user.find(marker=f"copy:{done.id}").trigger("mouseenter")
    await settle(env)
    assert not marked(env.user, f"transcribe-models:{done.id}", ui.menu).value


async def test_a_single_word_and_a_single_speaker_are_not_plural(env: Env) -> None:
    one = Transcript(
        utterances=(Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo"),),
        model="m",
        language="de",
    )
    info = add_run(env, 1, transcript=one, status=done_status())

    await select_run(env, info.id)

    assert "1 word" in labels_in(env.user, "step:transcribe")
    assert element_of(env.user, f"counts:{info.id}", ui.label).props["title"] == "1 speaker"


async def test_the_audio_size_is_not_shown_while_it_is_still_growing(env: Env) -> None:
    user = env.user
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    await env.page.listing.refresh()
    assert has_marker(user, f"title:{run_id}")
    assert not [label for label in label_texts(user) if SIZE_LABEL.fullmatch(label)]

    user.find(marker="stop").click()
    await settle(env)

    await until(env, lambda: any(SIZE_LABEL.fullmatch(label) for label in label_texts(user)))


async def test_a_refused_copy_is_not_reported_as_done(env: Env) -> None:
    run_id = await transcribed_recording(env)
    env.clipboard.allowed = False

    env.user.find(marker=f"copy:{run_id}").click()

    await until(env, lambda: env.user.notify.contains("could not be copied"))
    assert not env.user.notify.contains("copied to the clipboard")


async def test_a_recording_with_audio_plays_as_one_stream_until_its_audio_is_deleted(
    env: Env,
) -> None:
    kept = add_run(env, 3, audio=10)
    deleted = add_run(env, 4, audio_deleted=True)

    await select_run(env, kept.id)
    [player] = [
        e
        for e in element_of(env.user, f"player:{kept.id}", ui.row).descendants()
        if isinstance(e, ui.audio)
    ]
    assert player.props["src"] == f"/playback/{kept.id}"
    assert player.props["preload"] == "none"

    await select_run(env, deleted.id)
    await hides(env.user, marker=f"player:{kept.id}")
    assert not has_marker(env.user, f"player:{deleted.id}")


async def test_a_recording_whose_files_are_gone_offers_nothing_to_play(env: Env) -> None:
    gone = add_run(env, 5)

    await select_run(env, gone.id)

    assert not has_marker(env.user, f"player:{gone.id}")
