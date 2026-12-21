"""Publishes a new version. Every copy of the game then updates itself.

    py -3.9 release.py 1.0.1 "What changed"

Raises the version, tests the source, builds, tests the exe, commits, pushes, makes the GitHub release.
Add --build-only to stop before anything is committed or published.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, **kw):
    print(">", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=HERE, **kw)


def main():
    args = [a for a in sys.argv[1:] if a != "--build-only"]
    if len(args) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", args[0]):
        sys.exit('usage: py -3.9 release.py 1.2.3 "what changed" [--build-only]')
    ver, notes = args
    vpath = os.path.join(HERE, "cc_version.py")
    with open(vpath, encoding="utf-8") as f:
        src = f.read()
    with open(vpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(re.sub(r'(?m)^VERSION = "[^"]*"', 'VERSION = "%s"' % ver, src))
    sys.path.insert(0, HERE)
    import cc_version as V

    out = tempfile.mkdtemp(prefix="cc_release_")
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", APPDATA=out)
    test = [a.replace("{out}", os.path.join(out, "shots")) for a in V.SELFTEST]
    run([sys.executable, "-W", "ignore", V.ENTRY] + test, env=env)
    run([sys.executable, "build.py"])
    exe = os.path.join(HERE, "dist", V.EXE)
    run([exe] + test, env=env)
    with open(exe, "rb") as f:
        data = f.read()
    latest = os.path.join(HERE, "dist", "latest.json")
    with open(latest, "w") as f:
        json.dump({"version": ver, "file": V.EXE, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}, f)
    if "--build-only" in sys.argv:
        print("Built and tested %s %s. Nothing was published." % (V.NAME, ver))
        return

    run(["git", "add", "-A"])
    if subprocess.call(["git", "diff", "--cached", "--quiet"], cwd=HERE):
        run(["git", "commit", "-q", "-m", "Release v%s: %s" % (ver, notes)])
    run(["git", "push", "-q", "-u", "origin", "HEAD"])
    run(["gh", "release", "create", "v%s" % ver, exe, latest, "--repo", V.REPO, "--target", "main",
         "--title", "%s %s" % (V.NAME, ver), "--notes", notes])
    print("Released %s %s" % (V.NAME, ver))


if __name__ == "__main__":
    main()
