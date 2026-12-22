"""Everything the build, the updater and the CC Game Launcher need to know about this game."""
GAME_ID = "drift-tag"               # the tag the launcher looks for; never change it
NAME = "Drift Tag"
VERSION = "1.1.0"
REPO = "chaz434343434/drift-tag"
EXE = "DriftTag.exe"
ENTRY = "drifttag.py"
DATA = []
EXCLUDE = ["PIL", "tkinter", "matplotlib", "scipy", "PyInstaller"]
SELFTEST = ["--selftest", "{out}"]
