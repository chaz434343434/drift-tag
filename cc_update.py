"""Keeps a packaged game up to date from its GitHub releases. Same file in every CC game.

release.py puts two files in each release: the exe, and latest.json (version, file, size, sha256).
start() looks for a newer one in the background and downloads it beside the exe. The files are only
swapped when the game closes, because a running PyInstaller exe still reads from its own file.
From source (not packaged) this does nothing: there you have git.
"""
import atexit
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

from cc_version import EXE, REPO, VERSION

BASE = os.environ.get("CC_UPDATE_BASE") or "https://github.com/%s/releases" % REPO   # tests use a local server
MAX_SIZE = 500 * 2 ** 20

state = "idle"         # idle | checking | newest | downloading | ready | failed
found = ""             # the version that is ready
problem = ""
progress = 0.0
_new = None
_thread = None
_told = False


def frozen():
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"


def numbers(v):
    if not re.fullmatch(r"\d{1,5}\.\d{1,5}\.\d{1,5}", v):
        raise ValueError("not a version: %r" % v)
    return tuple(int(n) for n in v.split("."))


def ssl_context():
    """Windows only knows the certificates it has already needed; certifi knows them all."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _open(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "cc-game-updater"})
    return urllib.request.urlopen(req, timeout=20, context=ssl_context() if BASE.startswith("https") else None)


def start():
    """Call once when the game opens."""
    global _thread
    if not frozen() or _thread:
        return
    _thread = threading.Thread(target=_run, args=(sys.executable,), daemon=True)
    _thread.start()
    atexit.register(finish)


def poll():
    """Call every frame if you like. Returns a message once, when an update is ready."""
    global _told
    if state == "ready" and not _told:
        _told = True
        return "Update %s ready - restart the game to get it" % found
    return None


def _run(exe):
    global state, problem, found, _new, progress
    state = "checking"
    part = "%s.%d.part" % (exe, os.getpid())
    try:
        _forget_old(exe)
        with _open("/latest/download/latest.json") as r:
            latest = json.loads(r.read(10000).decode("utf-8"))
        version, size, sha = latest["version"], latest["size"], latest["sha256"]
        if latest["file"] != EXE or not isinstance(size, int) or not 0 < size <= MAX_SIZE:
            raise ValueError("odd latest.json")
        if numbers(version) <= numbers(VERSION):
            state = "newest"
            return
        state = "downloading"
        done, h = 0, hashlib.sha256()
        with _open("/download/v%s/%s" % (version, EXE)) as r, open(part, "wb") as f:
            while True:
                piece = r.read(2 ** 17)
                if not piece:
                    break
                done += len(piece)
                if done > size:
                    break
                h.update(piece)
                f.write(piece)
                progress = done / size
        if done != size or h.hexdigest() != sha:
            raise ValueError("the download is damaged")
        os.replace(part, exe + ".new")
        _new, found, state = exe + ".new", version, "ready"
    except Exception as e:      # no internet, a full disk, a read-only folder: just keep playing
        state, problem = "failed", str(e)
        try:
            os.remove(part)
        except OSError:
            pass


def _forget_old(exe):
    for _ in range(20):         # the version before this one may still be closing
        try:
            if os.path.exists(exe + ".old"):
                os.remove(exe + ".old")
            return
        except OSError:
            time.sleep(0.5)


def finish():
    """Put the new version in place. Runs by itself when the game closes."""
    global state
    if state != "ready":
        return False
    exe = sys.executable
    try:
        os.replace(exe, exe + ".old")       # Windows allows renaming a running exe
        try:
            os.replace(_new, exe)
        except OSError:
            os.replace(exe + ".old", exe)   # as it was
            raise
    except OSError:
        state = "failed"
        return False
    state = "newest"
    return True


def restart():
    """Swap now and open the new version. The caller has to quit right after."""
    if finish():
        env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1")
        subprocess.Popen([sys.executable], env=env, close_fds=True)
        return True
    return False
