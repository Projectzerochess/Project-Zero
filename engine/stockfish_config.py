
"""
Project Zero - Stockfish Configuration
Version: 0.1

Finds the Stockfish chess engine across supported platforms.

Search order:
1. Manually configured PZ_STOCKFISH_PATH
2. Stockfish available through the system PATH
3. Common installation locations

Supported:
- Windows
- macOS
- Linux
- Raspberry Pi OS
"""

import os
import shutil
import sys

from pathlib import Path


def is_valid_engine(path):
    """Check whether a possible Stockfish executable exists."""

    try:
        engine_path = Path(path).expanduser()

        if not engine_path.is_file():
            return False

        if sys.platform != "win32":
            if not os.access(engine_path, os.X_OK):
                return False

        return True

    except (OSError, TypeError, ValueError):
        return False


def get_stockfish_path():
    """
    Find Stockfish and return its executable path.

    Returns:
        str: Path to Stockfish, or None if not found.
    """

    # 1. Check manually configured location.
    configured_path = os.environ.get("PZ_STOCKFISH_PATH")

    if configured_path:
        if is_valid_engine(configured_path):
            return str(Path(configured_path).expanduser().resolve())

    # 2. Check the system PATH.
    executable_names = [
        "stockfish",
        "stockfish.exe",
        "stockfish-windows-x86-64.exe",
        "stockfish-windows-x86-64-avx2.exe",
    ]

    for executable in executable_names:
        found = shutil.which(executable)

        if found and is_valid_engine(found):
            return str(Path(found).resolve())

    # 3. Check common installation locations.
    common_locations = []

    if sys.platform == "win32":
        program_files = [
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        ]

        for folder in program_files:
            if folder:
                common_locations.extend([
                    Path(folder) / "Stockfish" / "stockfish.exe",
                    Path(folder) / "Stockfish" / "stockfish-windows-x86-64.exe",
                    Path(folder) / "Stockfish" / "stockfish-windows-x86-64-avx2.exe",
                ])

    elif sys.platform == "darwin":
        common_locations.extend([
            Path("/opt/homebrew/bin/stockfish"),
            Path("/usr/local/bin/stockfish"),
            Path("/opt/local/bin/stockfish"),
        ])

    else:
        common_locations.extend([
            Path("/usr/games/stockfish"),
            Path("/usr/bin/stockfish"),
            Path("/usr/local/bin/stockfish"),
            Path("/snap/bin/stockfish"),
        ])

    for location in common_locations:
        if is_valid_engine(location):
            return str(location.resolve())

    return None


def stockfish_available():
    """Return True if Stockfish can be found."""

    return get_stockfish_path() is not None


if __name__ == "__main__":
    path = get_stockfish_path()

    if path:
        print("Stockfish found:")
        print(path)
    else:
        print("Stockfish was not found.")
        print("Install Stockfish or configure PZ_STOCKFISH_PATH.")
