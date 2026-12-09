"""Smoke steps for the app's user flows, and for starting the app itself."""

import subprocess
import sys
import threading
from pathlib import Path

import httpx2
from smoke_support import CPU, Smoke, fail, free_port, wait_done, wait_for

from pyscribe.domain.devices import DeviceKind
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController


def notes_folder(smoke: Smoke) -> Path:
    """Return a folder for saved notes, as a user's Obsidian vault would be."""
    folder = smoke.root / "vault"
    folder.mkdir(exist_ok=True)
    return folder


def check_entry_life(smoke: Smoke, controller: AppController, run_id: str) -> None:
    """Rename, summarize, export, save and archive the note, delete audio and entry, as offered."""
    _check_notes(smoke, controller, run_id)
    _check_archive_and_delete(smoke, controller, run_id)


def _check_notes(smoke: Smoke, controller: AppController, run_id: str) -> None:
    """Rename and summarize the entry, then export its note and save it as a file."""
    controller.actions.set_title(run_id, "Meeting 1")
    notes = controller.summaries.summarize(run_id)
    if notes.title != "Meeting 1" or notes.summary is None:
        fail(f"summarizing lost the title or wrote no summary: {notes}")
    note = controller.notes.markdown(run_id)
    if "Meeting 1" not in note or "Übersicht" not in note:
        fail("the exported note lacks the title or the summary")
    view = controller.runs.view(run_id)
    counts = view.status.counts if view is not None and view.status is not None else None
    if counts is None or not counts.words or not counts.speakers:
        fail(f"the list would show no words or speakers for the transcribed entry: {counts}")
    controller.notes.set_folder(notes_folder(smoke))
    saved = controller.notes.save(run_id)
    if "Meeting 1" not in saved.name or "Übersicht" not in saved.read_text(encoding="utf-8"):
        fail(f"the saved note {saved.name} lacks the title or the summary")
    _check_more(smoke, controller, run_id)


def _check_more(smoke: Smoke, controller: AppController, run_id: str) -> None:
    """Search the entry, summarize it with another tool, and save its note in a second folder."""
    for query in ("meting 1", "ubersicht"):  # a typo in the title; the summary without accents
        if [hit.id for hit in controller.search.find(query, controller.runs.views())] != [run_id]:
            fail(f"searching {query!r} did not find the entry")
    controller.summaries.set_tool("pi")
    summary = controller.summaries.summarize(run_id).summary
    controller.summaries.set_tool("claude")
    if summary is None or summary.model != "Pi":
        fail(f"the summary was not written by the tool chosen: {summary}")
    second = notes_folder(smoke) / "Project B"
    second.mkdir(exist_ok=True)
    controller.notes.save(run_id, folder=second)
    if controller.notes.folders[:2] != (second.resolve(), notes_folder(smoke).resolve()):
        fail(f"the folder saved in last is not offered first: {controller.notes.folders}")
    controller.notes.forget_folder(second.resolve())


def _check_archive_and_delete(smoke: Smoke, controller: AppController, run_id: str) -> None:
    """Archive the entry and take it back, delete its audio, then the entry."""
    for archived in (True, False):
        controller.several.set_archived([run_id], archived=archived)
        if (view := controller.runs.view(run_id)) is None or view.archived is not archived:
            fail(f"archiving set to {archived} did not stick")
    controller.actions.delete_audio(run_id)
    if smoke.store.audio.size(run_id) or smoke.store.load_transcript(run_id) is None:
        fail("deleting the audio must free it and keep the transcript")
    controller.actions.delete_run(run_id)
    if any(view.id == run_id for view in controller.runs.views()):
        fail("the deleted entry is still listed")


def step_flows(smoke: Smoke) -> None:
    """Import a file, transcribe it automatically on the CPU, then rename, summarize, delete."""
    controller = smoke.controller(CPU)
    saved = controller.actions.import_file(smoke.dialog("de"))
    if saved.problem:
        fail(f"the import was not queued: {saved.problem}")
    wait_done(smoke, saved.info.id)
    if controller.runs.details(saved.info.id).words == 0:
        fail("the imported file was transcribed to no words")
    check_entry_life(smoke, controller, saved.info.id)


def step_several(smoke: Smoke) -> None:
    """Import two files, then transcribe, save, archive and delete them together, as selected."""
    controller = smoke.controller(CPU, auto_transcribe=False)
    run_ids = [controller.actions.import_file(smoke.dialog("de")).info.id for _ in range(2)]
    queued = controller.several.transcribe(run_ids)
    if queued.done != tuple(run_ids):
        fail(f"transcribing several left some out: {queued}")
    for run_id in run_ids:
        wait_done(smoke, run_id)
    controller.notes.set_folder(notes_folder(smoke))
    for outcome in (
        controller.notes.save_all(run_ids),
        controller.several.set_archived(run_ids, archived=True),
        controller.several.delete_audio(run_ids),
        controller.several.delete(run_ids),
    ):
        if outcome.done != tuple(run_ids):
            fail(f"an action on several left some out: {outcome}")


def step_recorded(smoke: Smoke) -> None:
    """Record a microphone and a speaker through the controller; Stop transcribes by itself."""
    controller = smoke.controller(CPU)
    controller.devices.refresh()
    chosen = [
        device
        for kind in (DeviceKind.INPUT, DeviceKind.OUTPUT)
        if (device := next(iter(controller.devices.of_kind(kind)), None))
    ]
    for device in chosen:
        controller.devices.toggle(device.id)
    controller.recording.start()
    threading.Event().wait(1.5)
    lanes = {lane.device_id: lane for lane in controller.recording.lanes(width=240, span_s=60)}
    microphones = [device.id for device in chosen if device.kind is DeviceKind.INPUT]
    # A speaker's loopback delivers nothing while nothing plays: its silence comes seconds later.
    if set(lanes) != {device.id for device in chosen} or not all(
        lanes[microphone].peaks for microphone in microphones
    ):
        fail(f"the recording shows no lane per device, or a microphone's is empty: {lanes}")
    controller.recording.pause_or_resume()
    controller.recording.pause_or_resume()
    threading.Event().wait(1.5)
    saved = controller.recording.stop()
    if saved.problem:
        fail(f"the recording was not queued for transcription: {saved.problem}")
    wait_done(smoke, saved.info.id)
    controller.actions.delete_run(saved.info.id)


def launch_app(argv: list[str]) -> subprocess.Popen[str]:
    # A real process: NiceGUI's ui.run deliberately does nothing inside multiprocessing children.
    return subprocess.Popen(  # noqa: S603 - fixed argv
        [sys.executable, "-m", "pyscribe", *argv], stderr=subprocess.PIPE, text=True
    )


def step_app(smoke: Smoke) -> None:
    settings = smoke.root / "settings.json"
    SettingsStore(settings).save(Settings(save_dir=smoke.root / "app-runs"))
    port = free_port()
    argv = ["--mode", "server", "--port", str(port), "--settings", str(settings)]
    process = launch_app(argv)

    def page_built() -> bool:
        try:
            page = httpx2.get(f"http://127.0.0.1:{port}/", timeout=2)
        except httpx2.HTTPError:
            return False
        return page.is_success and all(s in page.text for s in ("Microphones", "Recordings"))

    try:
        wait_for(page_built, 60, "the app page with its device rows and recordings")
        second = launch_app(argv)
        _, error = second.communicate(timeout=60)
        if second.returncode != 1 or "already running" not in error:
            msg = f"a second app on the same settings was not refused: {second.returncode} {error}"
            raise RuntimeError(msg)
    finally:
        process.terminate()
        process.communicate(timeout=10)
