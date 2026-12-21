"""Builds dist/<EXE>: one file, tagged for the CC Game Launcher. Settings are in cc_version.py.

    py -3.9 build.py
"""
import os
import subprocess
import sys

import cc_tag
import cc_version as V

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    os.chdir(HERE)
    os.makedirs("build", exist_ok=True)
    info = os.path.join(HERE, "build", "version_info.txt")
    cc_tag.write_version_file(info, V.GAME_ID, V.NAME, V.VERSION, V.EXE)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
           "--log-level", "WARN", "--name", V.EXE[:-4], "--icon", os.path.join(HERE, "icon.ico"),
           "--version-file", info, "--distpath", "dist", "--workpath", "build/pyi", "--specpath", "build",
           "--collect-data", "certifi"]
    for src in V.DATA:
        cmd += ["--add-data", os.path.join(HERE, src) + os.pathsep + (src if os.path.isdir(src) else ".")]
    for mod in V.EXCLUDE:
        cmd += ["--exclude-module", mod]
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=os.path.join(HERE, "build", "cache"))   # own cache: builds can overlap
    subprocess.check_call(cmd + [V.ENTRY], env=env)
    print("built dist/%s (%.1f MB)" % (V.EXE, os.path.getsize(os.path.join("dist", V.EXE)) / 1e6))


if __name__ == "__main__":
    main()
