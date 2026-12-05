"""Composition root: builds the services and opens the PyScribe window."""

import argparse
import logging
import socket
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
from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.ui.controller import AppController, Services
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.page import Page
from pyscribe.ui.security import protect

if TYPE_CHECKING:
    from pyscribe.ui.ports import Dialogs

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8080
MAX_PORT = 65535
HOST = "127.0.0.1"
SERVING = "PyScribe serves http://{host}:{port} (Ctrl+C stops it)"
PORT_BUSY = "Port {port} is already in use. Choose another one with --port.\n"


def local_now() -> datetime:
    return datetime.now().astimezone()


def port_number(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= MAX_PORT:
        msg = f"must be a number from 1 to {MAX_PORT}"
        raise argparse.ArgumentTypeError(msg)
    return port


def port_is_free(port: int) -> bool:
    try:
        socket.create_server((HOST, port)).close()
    except OSError:
        return False
    return True


def create_controller(settings_path: Path) -> AppController:
    settings_store = SettingsStore(settings_path)
    settings = settings_store.load()
    store = RunStore(settings.save_dir)
    backend = default_backend()
    summarizer = ClaudeCli()
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend),
        recorder=Recorder(backend, store, wall_clock=local_now),
        store=store,
        jobs=JobManager(store, now=local_now),
        settings_store=settings_store,
        now=local_now,
        summarizer=summarizer,
        stop_summaries=summarizer.shutdown,
    )
    controller = AppController(services, settings)
    for run_id in recover_interrupted(store):
        logger.warning("Recording %s was interrupted; its audio up to the crash was kept.", run_id)
    services.jobs.load_existing()
    services.jobs.start()
    try:
        controller.refresh_devices()
    except OSError as error:  # the window shows it, and its refresh button tries again
        logger.warning("Could not list the audio devices: %s", error)
    return controller


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pyscribe", description="Record audio devices and transcribe them."
    )
    parser.add_argument("--version", action="version", version=f"pyscribe {__version__}")
    parser.add_argument(
        "--settings",
        type=Path,
        default=default_settings_path(),
        help="Settings file to use (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=["window", "browser", "server"],
        default="window",
        help="window: desktop window (default); browser: open in the web browser; "
        "server: serve on localhost without opening anything.",
    )
    parser.add_argument(
        "--port",
        type=port_number,
        default=None,
        help=f"Port for --mode browser and --mode server (default: {DEFAULT_PORT})",
    )
    args = parser.parse_args(argv)
    if args.port is not None and args.mode == "window":
        parser.error("--port only applies with --mode browser or --mode server.")
    port = None if args.mode == "window" else args.port or DEFAULT_PORT
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        lock = hold_instance_lock(args.settings)
    except AlreadyRunningError as error:
        parser.exit(1, f"{error}\n")
    with lock:
        if port is not None and not port_is_free(port):
            parser.exit(1, PORT_BUSY.format(port=port))
        try:
            controller = create_controller(args.settings)
        except SettingsError as error:
            parser.exit(1, f"{error}\n")
        _serve(controller, args.mode, port)


def _serve(controller: AppController, mode: str, port: int | None) -> None:
    app.on_shutdown(controller.shutdown)
    protect(app)
    native = mode == "window"
    if port is not None:
        logger.info(SERVING.format(host=HOST, port=port))
    dialogs: Dialogs = NativeDialogs() if native else TypedPathDialogs()

    async def root() -> None:
        await Page(controller, dialogs, BrowserClipboard()).render()

    ui.run(
        root,
        title="PyScribe",
        host=HOST,
        port=port,
        native=native,
        show=mode != "server",
        window_size=(1280, 900) if native else None,
        dark=None,
        reload=False,
        show_welcome_message=False,
        favicon="🎙️",
    )
