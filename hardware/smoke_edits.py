from smoke_flows import notes_folder
from smoke_support import CPU, DURATION_TOLERANCE_S, Smoke, fail, wait_done

from pyscribe.domain.cuts import Cut
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine.audio_io import decoded_duration
from pyscribe.ui.control.controller import AppController

SET_MODEL = TranscriptionOptions(model="multilingual-large-v3", device=ComputeDevice.CPU)
OWN_NOTES = "Anna: the budget is 40k"
SUMMARY_DEADLINE_S = 60.0


def _check_transcription(
    smoke: Smoke, controller: AppController, run_id: str, left_out: Cut
) -> None:
    controller.actions.transcribe(run_id, model=CPU.model, language=CPU.language)
    wait_done(smoke, run_id)
    transcript = controller.runs.transcript(run_id)
    if transcript is None or transcript.model != CPU.model:
        fail(f"the model chosen for this once did not write the transcript: {transcript}")
    if transcript.utterances[0].start < left_out.end_s - DURATION_TOLERANCE_S:
        fail(f"a part left out was transcribed: {transcript.utterances[0]}")


def _check_automatic_summary(smoke: Smoke, controller: AppController, run_id: str) -> None:
    def written() -> bool:
        return controller.runs.notes(run_id).summary is not None

    def problem() -> str | None:
        return controller.automatic.problem(run_id, None)

    smoke.wait_for(
        lambda: written() or problem() is not None, SUMMARY_DEADLINE_S, "the automatic summary"
    )
    if not written():
        fail(f"the automatic summary was not written: {problem()}")


def _check_texts(controller: AppController, run_id: str) -> None:
    controller.actions.set_user_notes(run_id, OWN_NOTES)
    if controller.runs.notes(run_id).user_notes != OWN_NOTES:
        fail("the user's own notes were not kept")
    text = controller.notes.text(run_id)
    if "Übersicht" not in text:
        fail(f"the text lacks the summary: {text}")


def _check_saved_audio(
    smoke: Smoke, controller: AppController, info: RunInfo, left_out: Cut
) -> None:
    controller.playback.envelope(info.id)
    controller.playback.mp3(info.id)
    lasts_s = decoded_duration(controller.audio_export.save(info.id, notes_folder(smoke)))
    kept_s = info.duration_s - left_out.end_s
    if abs(lasts_s - kept_s) > DURATION_TOLERANCE_S:
        fail(f"the saved audio lasts {lasts_s:.1f} s, not the {kept_s:.1f} s that are kept")


def step_edited(smoke: Smoke) -> None:
    controller = smoke.controller(SET_MODEL, auto_transcribe=False)
    info = controller.actions.import_file(smoke.dialog("de")).info
    left_out = Cut(start_s=0.0, end_s=info.duration_s / 3)
    controller.cuts.save(info.id, (left_out,), before=())
    controller.automatic.set_summaries(enabled=True)
    controller.automatic.start()
    try:
        _check_transcription(smoke, controller, info.id, left_out)
        _check_automatic_summary(smoke, controller, info.id)
    finally:
        controller.automatic.stop()
    _check_texts(controller, info.id)
    _check_saved_audio(smoke, controller, info, left_out)
    controller.cleanup.choose("transcript")
    if smoke.store.audio.size(info.id):
        fail("the rule left the audio of a transcribed recording")
    controller.actions.delete_run(info.id)
