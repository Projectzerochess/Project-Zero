
"""
Project Zero - Universal Launcher
Version: 0.1

Features:
- Cross-platform launcher
- Supports Windows, macOS and Linux
- Locates the Project Zero installation folder
- Uses the active Python interpreter
- Checks important dependencies
- Provides helpful installation errors
- Starts the graphical chess interface
"""

import sys
import os
import runpy
import importlib.util

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ENGINE_FOLDER = PROJECT_ROOT / "engine"

GUI_FILE = ENGINE_FOLDER / "project_zero_gui.py"


# =========================================================
# DEPENDENCY CHECK
# =========================================================

REQUIRED_MODULES = {
    "chess": "python-chess",
    "PySide6": "PySide6",
    "numpy": "numpy",
    "torch": "torch"
}


def check_dependencies():

    missing = []

    print("Project Zero: Checking dependencies...")

    for module, package in REQUIRED_MODULES.items():

        if importlib.util.find_spec(module) is None:
            missing.append(package)

    if missing:

        print("\nProject Zero could not start.")
        print("The following dependencies are missing:\n")

        for package in missing:
            print(f" - {package}")

        print("\nInstall them using:")

        print(
            f'"{sys.executable}" -m pip install '
            + " ".join(missing)
        )

        print(
            "\nIf you are using a Raspberry Pi, "
            "check the PyTorch installation instructions."
        )

        return False

    print("Project Zero: Dependencies found.")

    return True


# =========================================================
# START GRAPHICAL INTERFACE
# =========================================================

def launch_project_zero():

    print("================================")
    print("       PROJECT ZERO")
    print("   From Zero. Beyond Limits.")
    print("================================")

    print("\nStarting Project Zero...")

    if not GUI_FILE.exists():

        print("\nERROR: Chess GUI could not be found.")
        print(f"Expected location: {GUI_FILE}")

        return False

    if not check_dependencies():
        return False

    # Make project folders importable.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    if str(ENGINE_FOLDER) not in sys.path:
        sys.path.insert(0, str(ENGINE_FOLDER))

    # Make the project root the working directory.
    os.chdir(PROJECT_ROOT)

    print("\nProject Zero is launching.")

    try:

        runpy.run_path(
            str(GUI_FILE),
            run_name="__main__"
        )

        return True

    except ModuleNotFoundError as error:

        print("\nERROR: A Python module could not be loaded.")
        print(f"Missing module: {error.name}")

        print(
            "\nCheck that the virtual environment is activated "
            "and all dependencies are installed."
        )

        return False

    except Exception as error:

        print("\nProject Zero encountered a startup error.")
        print(f"Error: {error}")

        return False


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    success = launch_project_zero()

    if not success:

        print("\nProject Zero could not start.")

        if sys.stdin.isatty():
            input("\nPress Enter to close...")
