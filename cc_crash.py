"""Crash logs of the CC games: <your folder>\\CC Games\\logs\\<Game>.log. Plain text on this PC; nothing is ever sent.

    import cc_crash
    if __name__ == "__main__":
        cc_crash.run(main, "Drift Tag", VERSION)

run() writes down what stopped the game, also from other threads and from crashes inside SDL or a driver, and then lets it
stop the way it would have. An error the game survives can be noted with cc_crash.note(error).
Tests don't write logs: --selftest or --smoke on the command line, or CC_NO_LOG=1, turns it off.
Games in another language: same folder, same file name, a line "=== date  Name version ===" above the error, newest last."""
import faulthandler
import os
import platform
import re
import sys
import threading
import time
import traceback

BIGGEST = 512 * 1024
HOME = os.path.expanduser("~")
_game, _native, _last = ["Game", ""], None, None


def folder():
    """Where the launcher puts the games, and in it: logs."""
    return os.path.join(os.environ.get("CC_LIBRARY") or os.path.join(HOME, "CC Games"), "logs")


def path():
    return os.path.join(folder(), "%s.log" % _game[0])


def _off():
    return bool(os.environ.get("CC_NO_LOG")) or any(a in ("--selftest", "--smoke") for a in sys.argv[1:])


def _private(text):
    """The name of the Windows account stays out of it."""
    for form in (HOME.replace("\\", "\\\\"), HOME, HOME.replace("\\", "/")):
        text = re.sub(re.escape(form), "~", text, flags=re.I)
    return text


def _tidy():
    """Old entries: only the newest ones stay, and crashes below Python, which write their lines themselves, lose the
    account name here, at the next start."""
    if not os.path.exists(path()):
        return
    with open(path(), "rb") as f:
        old = f.read()
    text = old if len(old) <= BIGGEST else old[-BIGGEST // 2:]
    new = _private(text.decode("utf-8", "replace")).encode("utf-8")
    if new != old:
        with open(path(), "wb") as f:
            f.write(new)


def note(error, where=""):
    """Writes an error down. Never raises one itself."""
    global _last
    if _off() or error is _last or isinstance(error, (SystemExit, KeyboardInterrupt)):
        return
    _last = error
    try:
        os.makedirs(folder(), exist_ok=True)
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        with open(path(), "a", encoding="utf-8", errors="replace") as f:
            f.write("\n=== %s  %s %s ===\n%s, Python %s%s\n%s" % (time.strftime("%Y-%m-%d %H:%M:%S"), *_game, platform.platform(), platform.python_version(), where and ", " + where, _private(text)))
    except Exception:
        pass


def install(name, version=""):
    """Call it once, first thing."""
    global _native
    _game[:] = name, str(version)
    if _off():
        return
    before, before_thread = sys.excepthook, threading.excepthook

    def hook(kind, error, tb):
        note(error)
        before(kind, error, tb)

    def thread_hook(a):
        if a.exc_value is not None:
            note(a.exc_value, "in thread %s" % (a.thread.name if a.thread else "?"))
        if sys.stderr is not None:
            before_thread(a)
    sys.excepthook, threading.excepthook = hook, thread_hook
    try:                                                          # crashes below Python: SDL, the graphics driver
        os.makedirs(folder(), exist_ok=True)
        _tidy()
        _native = open(path(), "a", encoding="utf-8")
        faulthandler.enable(_native, all_threads=True)
    except Exception:
        pass


def run(main, name, version=""):
    """main(), with whatever stops it written down."""
    install(name, version)
    try:
        return main()
    except Exception as e:
        note(e)
        raise
