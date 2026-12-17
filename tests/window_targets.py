import multiprocessing as mp
import os
import threading
from collections.abc import Callable

from hang_guards import Sending, hang

SPAWN = mp.get_context("spawn")


def closed_window(func: Callable[[], None]) -> None:
    # As pywebview's webview.start(func=...): func in a thread of its own, then the window's loop,
    # here one whose window was closed at once.
    threading.Thread(target=func).start()


def open_window(func: Callable[[], None], up: Sending[int]) -> None:
    closed_window(func)
    up.send(os.getpid())  # only now: a process killed while it starts takes its child with it
    hang()


def app_with_a_window(func: Callable[[], None], up: Sending[int]) -> None:
    # As NiceGUI opens its window: a daemon process of the spawn context.
    SPAWN.Process(target=open_window, args=(func, up), daemon=True).start()
    hang()
