import argparse
import logging
import socket
import sys
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Protocol, TypedDict, Unpack

import platformdirs
from nicegui import app, ui
from nicegui.events import NativeEventArguments

from pyscribe import __version__
from pyscribe.audio.backend import AudioBackend, Clock, MonotonicClock
from pyscribe.audio.importer import recover_interrupted
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.permission import MicrophonePermission, default_microphone_permission
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.engine.hardware import default_device, on_apple_silicon
from pyscribe.engine.hub import HuggingFace
from pyscribe.engine.process import EngineHost, watch_parent
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.workers import WorkerRunner, worker_runner
from pyscribe.releases import newest_version
from pyscribe.storage.instance import AlreadyRunningError, FolderLock, hold_instance_lock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import SettingsError, SettingsStore, default_settings_path
from pyscribe.summary.summarizers import Summarizers
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.window import WindowKeeper
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs, NativePlacing
from pyscribe.ui.playback import PLAYBACK_PATH, playback_reply
from pyscribe.ui.ports import Clipboard, Dialogs, WindowPlacing
from pyscribe.ui.security import Endpoint, endpoint, protect
from pyscribe.ui.view.page import Page

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8080
MAX_PORT = 65535
HOST = "127.0.0.1"
ICON = Path(__file__).parent / "ui" / "assets" / "pyscribe.ico"
WINDOW_ICON = ICON.with_suffix(".png")
LOG_FILE = "pyscribe.log"
LOG_BYTES = 1_000_000
LOG_BACKUPS = 3
LOG_HANDLER = "pyscribe-log-file"
LOG_FORMAT = "%(asctime)s %(processName)s %(levelname)s %(name)s: %(message)s"
SERVING = "PyScribe serves http://{host}:{port} (Ctrl+C stops it)"
PORT_BUSY = "Port {port} is already in use. Choose another one with --port.\n"


def default_log_path() -> Path:
    return platformdirs.user_log_path("PyScribe", appauthor=False) / LOG_FILE


def configure_logging(log_file: Path) -> None:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    logging.captureWarnings(capture=True)
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # one line per poll of a worker
    root = logging.getLogger()
    for old in [h for h in root.handlers if h.get_name() == LOG_HANDLER]:
        root.removeHandler(old)  # main ran before in this process
        old.close()
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_file, maxBytes=LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
        )
    except OSError as error:
        logger.warning("Messages are not written to %s: %s", log_file, error)
        return
    handler.set_name(LOG_HANDLER)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root.addHandler(handler)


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


def settings_file(text: str) -> Path:
    if "\x00" in text:
        msg = "cannot hold a NUL character"
        raise argparse.ArgumentTypeError(msg)
    path = Path(text)
    if not path.name:
        msg = "must name a file, such as settings.json"
        raise argparse.ArgumentTypeError(msg)
    return path


def port_is_free(port: int) -> bool:
    try:
        socket.create_server((HOST, port)).close()
    except OSError:
        return False
    return True


Root = Callable[[], Coroutine[object, None, None]]


class Rendering(Protocol):
    async def render(self) -> None: ...


class UiOptions(TypedDict):
    title: str
    host: str
    port: int | None
    native: bool
    show: bool
    window_size: tuple[int, int] | None
    dark: bool | None
    reload: bool
    show_welcome_message: bool
    favicon: str


class RunUi(Protocol):
    def __call__(self, root: Root, /, **options: Unpack[UiOptions]) -> None: ...


_PROTECT_APP = partial(protect, app)
WindowHandler = Callable[[NativeEventArguments], None]


def _set_window_icon(path: str) -> None:
    app.native.start_args["icon"] = path


def _open_maximized() -> None:
    app.native.window_args["maximized"] = True


def _end_window_with_app() -> None:
    # pywebview runs `func` in a thread of the window's process, which a killed app cannot end.
    app.native.start_args["func"] = watch_parent


@dataclass(frozen=True)
class Outside:
    backend: Callable[[], AudioBackend] = default_backend
    device: Callable[[], ComputeDevice] = default_device
    port_is_free: Callable[[int], bool] = port_is_free
    page: Callable[[AppController, Dialogs, Clipboard, WindowPlacing | None], Rendering] = Page
    run: RunUi = ui.run
    on_shutdown: Callable[[Callable[[], None]], None] = app.on_shutdown
    protect: Callable[[], None] = _PROTECT_APP
    clock: Callable[[], Clock] = MonotonicClock
    platform: str = sys.platform
    window_icon: Callable[[str], None] = _set_window_icon
    worker_runner: WorkerRunner = worker_runner
    microphones: Callable[[], MicrophonePermission | None] = default_microphone_permission
    route: Callable[[str, Endpoint], None] = app.add_api_route
    on_window: Callable[[str, WindowHandler], None] = app.native.on
    open_maximized: Callable[[], None] = _open_maximized
    end_window_with_app: Callable[[], None] = _end_window_with_app


def create_controller(settings_path: Path, outside: Outside) -> AppController:
    # Raises AlreadyRunningError if another PyScribe records into their save folder.
    settings_store = SettingsStore(settings_path, default_device=outside.device())
    settings = settings_store.load()
    try:
        folder_lock = FolderLock(settings.save_dir)
    except (OSError, ValueError) as error:  # ValueError: a name with a NUL, which no system takes
        msg = (
            f"PyScribe cannot use its save folder {settings.save_dir} ({error}). Reconnect its "
            f'drive, or set "save_dir" in {settings_path} to another folder.'
        )
        raise OSError(msg) from error
    store = RunStore(settings.save_dir)
    backend = outside.backend()
    clock = outside.clock()
    summarizer = Summarizers()
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=Recorder(backend, RunFiles(store, wall_clock=local_now, clock=clock)),
        store=store,
        jobs=JobManager(store, now=local_now, clock=clock.now),
        settings_store=settings_store,
        now=local_now,
        summarizer=summarizer,
        stop_summaries=summarizer.shutdown,
        folder_lock=folder_lock,
        engine=EngineHost(),
        hub=HuggingFace(),
        clock=clock.now,
        apple_silicon=on_apple_silicon(),
        worker_runner=outside.worker_runner,
        microphones=outside.microphones(),
        newest_version=newest_version,
    )
    controller = AppController(services, settings)
    for run_id in recover_interrupted(store):
        logger.warning("Recording %s was interrupted; its audio up to the crash was kept.", run_id)
    controller.automatic.start()
    services.jobs.load_existing(services.worker_runner(settings.transcription))
    controller.cleanup.start()  # after the job states: they tell which audio a job may need
    services.jobs.start()
    try:
        controller.devices.refresh()
    except OSError as error:  # the window shows it, and its refresh button tries again
        logger.warning("Could not list the audio devices: %s", error)
    return controller


def main(argv: list[str] | None = None, *, outside: Outside = Outside()) -> None:
    parser = argparse.ArgumentParser(
        prog="pyscribe", description="Record audio devices and transcribe them."
    )
    parser.add_argument("--version", action="version", version=f"pyscribe {__version__}")
    parser.add_argument(
        "--settings",
        type=settings_file,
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
    configure_logging(default_log_path())
    try:
        lock = hold_instance_lock(args.settings)
    except (AlreadyRunningError, OSError) as error:
        parser.exit(1, f"{error}\n")
    with lock:
        if port is not None and not outside.port_is_free(port):
            parser.exit(1, PORT_BUSY.format(port=port))
        try:
            controller = create_controller(args.settings, outside)
        except (SettingsError, AlreadyRunningError, OSError) as error:
            parser.exit(1, f"{error}\n")
        _serve(controller, args.mode, port, outside)


def _follow(window: WindowKeeper, outside: Outside) -> tuple[int, int]:
    def resized(event: NativeEventArguments) -> None:
        window.resized(int(event.args["width"]), int(event.args["height"]))

    outside.on_window("resized", resized)
    outside.on_window("maximized", lambda _event: window.maximized())
    outside.on_window("minimized", lambda _event: window.minimized())
    outside.on_window("restored", lambda _event: window.restored())
    start = window.state
    if start.maximized:
        outside.open_maximized()
    return start.width, start.height


def _serve(controller: AppController, mode: str, port: int | None, outside: Outside) -> None:
    outside.on_shutdown(controller.shutdown)
    outside.protect()
    native = mode == "window"
    if port is not None:
        logger.info(SERVING.format(host=HOST, port=port))
    dialogs: Dialogs = NativeDialogs() if native else TypedPathDialogs()
    placing = NativePlacing() if native else None
    if native:
        outside.end_window_with_app()
    if native and outside.platform != "win32":
        # NiceGUI gives a Windows window the favicon; pywebview needs it elsewhere.
        outside.window_icon(str(WINDOW_ICON))

    async def root() -> None:
        await outside.page(controller, dialogs, BrowserClipboard(), placing).render()

    outside.route(PLAYBACK_PATH, endpoint(playback_reply(controller.playback)))

    options = UiOptions(
        title="PyScribe",
        host=HOST,
        port=port,
        native=native,
        show=mode != "server",
        window_size=_follow(controller.window, outside) if native else None,
        dark=None,
        reload=False,
        show_welcome_message=False,
        favicon=str(ICON),
    )
    outside.run(root, **options)
