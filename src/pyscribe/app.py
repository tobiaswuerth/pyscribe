"""Composition root: builds the services and opens the PyScribe window."""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from nicegui import app, ui

from pyscribe import __version__
from pyscribe.audio.importer import recover_interrupted
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.instance import AlreadyRunningError, hold_instance_lock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import SettingsError, SettingsStore, default_settings_path
from pyscribe.ui.controller import AppController, Services
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.page import Page
from pyscribe.ui.security import protect

if TYPE_CHECKING:
    from pyscribe.ui.ports import Dialogs

logger = logging.getLogger(__name__)


def local_now() -> datetime:
    return datetime.now().astimezone()


def create_controller(settings_path: Path) -> AppController:
    settings_store = SettingsStore(settings_path)
    store = RunStore(settings_store.load().save_dir)
    backend = default_backend()
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend),
        recorder=Recorder(backend, store, wall_clock=local_now),
        store=store,
        jobs=JobManager(store, now=local_now),
        settings_store=settings_store,
        now=local_now,
    )
    controller = AppController(services)
    for run_id in recover_interrupted(store):
        logger.warning("Recording %s was interrupted; its audio up to the crash was kept.", run_id)
    services.jobs.load_existing()
    services.jobs.start()
    controller.refresh_devices()
    return controller


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Record audio devices and transcribe them.")
    parser.add_argument("--version", action="version", version=f"pyscribe {__version__}")
    parser.add_argument("--settings", type=Path, default=default_settings_path())
    parser.add_argument(
        "--mode",
        choices=["window", "browser", "server"],
        default="window",
        help="window: desktop window (default); browser: open in the web browser; "
        "server: serve on localhost without opening anything.",
    )
    parser.add_argument("--port", type=int, default=None, help="Port for browser/server mode.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        lock = hold_instance_lock(args.settings)
    except AlreadyRunningError as error:
        parser.exit(1, f"{error}\n")
    with lock:
        try:
            controller = create_controller(args.settings)
        except SettingsError as error:
            parser.exit(1, f"{error}\n")
        _serve(controller, args.mode, args.port)


def _serve(controller: AppController, mode: str, port: int | None) -> None:
    app.on_shutdown(controller.shutdown)
    protect(app)
    native = mode == "window"
    dialogs: Dialogs = NativeDialogs() if native else TypedPathDialogs()

    def root() -> None:
        Page(controller, dialogs, BrowserClipboard()).render()

    ui.run(
        root,
        title="PyScribe",
        host="127.0.0.1",
        port=port,
        native=native,
        show=mode != "server",
        window_size=(1280, 900) if native else None,
        dark=None,
        reload=False,
        show_welcome_message=False,
        favicon="🎙️",
    )
