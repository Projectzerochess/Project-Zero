
"""
Project Zero - Stockfish Configuration
Version: 0.2

Features:
- Finds Stockfish across supported platforms
- Checks manually configured paths
- Searches the system PATH
- Searches common installation locations
- Detects supported package managers
- Offers an interactive Stockfish installer
- Verifies installation afterward

Supported:
- Windows
- macOS
- Linux
- Raspberry Pi OS
"""

import os
import shutil
import sys
import subprocess

from pathlib import Path


# =========================================================
# ENGINE VALIDATION
# =========================================================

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


# =========================================================
# STOCKFISH DETECTION
# =========================================================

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
        "stockfish-windows-x86-64-universal.exe",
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
            Path("/usr/local/games/stockfish"),
            Path("/snap/bin/stockfish"),
        ])

    for location in common_locations:

        if is_valid_engine(location):
            return str(location.resolve())

    return None


def stockfish_available():
    """Return True if Stockfish can be found."""

    return get_stockfish_path() is not None


# =========================================================
# PACKAGE MANAGER DETECTION
# =========================================================

def get_stockfish_install_command():
    """
    Detect a supported package manager.

    Returns:
        list: Installation command, or None if unsupported.
    """

    # Windows
    if sys.platform == "win32":

        winget = shutil.which("winget")

        if winget:
            return [
                winget,
                "install",
                "--id",
                "Stockfish.Stockfish",
                "-e"
            ]

        return None

    # macOS
    if sys.platform == "darwin":

        brew = shutil.which("brew")

        if brew:
            return [
                brew,
                "install",
                "stockfish"
            ]

        return None

    # Linux and Raspberry Pi OS
    package_managers = [
        ("apt-get", ["sudo", "apt-get", "install", "stockfish"]),
        ("apt", ["sudo", "apt", "install", "stockfish"]),
        ("dnf", ["sudo", "dnf", "install", "stockfish"]),
        ("pacman", ["sudo", "pacman", "-S", "stockfish"]),
        ("zypper", ["sudo", "zypper", "install", "stockfish"]),
    ]

    for manager, command in package_managers:

        if shutil.which(manager):
            return command

    return None


# =========================================================
# STOCKFISH INSTALLATION
# =========================================================

def install_stockfish_interactive():
    """
    Ask permission before attempting Stockfish installation.

    Returns:
        bool: True if Stockfish is available afterward.
    """

    # Do not install something that is already available.
    existing_path = get_stockfish_path()

    if existing_path:

        print("\nStockfish is already installed.")
        print(existing_path)

        return True

    print("\nStockfish was not found.")

    command = get_stockfish_install_command()

    if command is None:

        print("\nNo supported package manager was detected.")

        print(
            "Please install Stockfish manually from "
            "the official download page:"
        )

        print("https://stockfishchess.org/download/")

        return False

    print("\nProject Zero found an installation method:")
    print(" ".join(command))

    print(
        "\nThe installation may request administrator "
        "permission from your operating system."
    )

    # Never attempt installation without explicit permission.
    if not sys.stdin.isatty():

        print("\nAutomatic installation requires an interactive terminal.")
        return False

    choice = input(
        "\nWould you like to install Stockfish now? (y/n): "
    ).strip().lower()

    if choice not in ("y", "yes"):

        print("\nStockfish installation skipped.")

        return False

    print("\nStarting Stockfish installation...")

    try:

        result = subprocess.run(
            command,
            check=False
        )

        if result.returncode != 0:

            print("\nStockfish installation did not complete.")
            print("You can try the official download instead.")

            return False

    except FileNotFoundError:

        print("\nThe required package manager could not be started.")

        return False

    except OSError as error:

        print("\nCould not start the installation.")
        print(f"Details: {error}")

        return False

    # Check whether the installation succeeded.
    installed_path = get_stockfish_path()

    if installed_path:

        print("\nStockfish installation successful!")
        print(installed_path)

        return True

    print("\nInstallation finished, but Stockfish was not detected.")

    print(
        "It may need to be added to your system PATH "
        "or configured manually."
    )

    return False


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    path = get_stockfish_path()

    if path:

        print("Stockfish found:")
        print(path)

    else:

        print("Stockfish was not found.")

        install_stockfish_interactive()
