"""Resolve the executable used for direct NJOY subprocess launches."""

import os
from pathlib import Path
import shutil


def resolve_njoy_executable(name: str | os.PathLike[str]) -> Path:
    """Resolve an NJOY executable before launching a subprocess.

    Parameters
    ----------
    name : str or os.PathLike
        Executable name on PATH or explicit filesystem path.

    Returns
    -------
    pathlib.Path
        Absolute path to the executable file.

    Raises
    ------
    FileNotFoundError
        If the command is missing or the path is not an executable file.
    """
    expanded = os.path.expanduser(name)
    if not os.path.dirname(expanded):
        resolved = shutil.which(expanded)
        if resolved is None:
            raise FileNotFoundError(
                f"NJOY executable not found on PATH: {name!s}. "
                "Shell aliases are unavailable to TARA. "
                "Use the absolute path to the NJOY executable or add it to PATH."
            )
        expanded = resolved

    path = Path(expanded).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(
            f"NJOY executable not found or not executable: {path}. "
            "Use the absolute path to an executable NJOY file."
        )
    return path
