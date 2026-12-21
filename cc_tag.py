"""The CC tag: a "CCGame" entry in the exe's version info (right where Windows keeps the file version).

It stays with the exe when it is renamed or moved, and it can be read without running anything.
"""


def version_info(game_id, name, version, exe):
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    nums = tuple(int(n) for n in version.split(".")) + (0,)
    strings = [("CompanyName", "CC Games"), ("FileDescription", name), ("FileVersion", version),
               ("ProductName", name), ("ProductVersion", version), ("OriginalFilename", exe),
               ("CCGame", game_id)]
    return VSVersionInfo(ffi=FixedFileInfo(filevers=nums, prodvers=nums), kids=[
        StringFileInfo([StringTable("040904B0", [StringStruct(k, v) for k, v in strings])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])


def write_version_file(path, *args):
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(version_info(*args)))


def stamp(exe_path, *args):
    """Tag a finished exe. NOT for PyInstaller one-file exes (it would cut off their contents):
    those get the tag while they are built, with write_version_file."""
    from PyInstaller.utils.win32.versioninfo import write_version_info_to_executable
    write_version_info_to_executable(exe_path, version_info(*args))
