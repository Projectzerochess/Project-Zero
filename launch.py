
"""
Project Zero - Universal Launcher
Version: 0.2

Features:
- Cross-platform launcher
- Supports Windows, macOS and Linux
- Locates the Project Zero installation folder
- Uses the active Python interpreter
- Automatically installs missing core dependencies
- Offers optional PyTorch installation
- Checks dependencies after installation
- Provides helpful installation errors
- Starts the graphical chess interface
"""

import sys
import os
import runpy
import importlib.util
import subprocess
import platform

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ENGINE_FOLDER = PROJECT_ROOT / "engine"

GUI_FILE = ENGINE_FOLDER / "project_zero_gui.py"


# =========================================================
# DEPENDENCIES
# =========================================================

# Required to launch the graphical chess application.
REQUIRED_MODULES = {
    "chess": "python-chess",
    "PySide6": "PySide6",
}

# Useful for neural network and training features.
OPTIONAL_MODULES = {
    "numpy": "numpy",
    "torch": "torch",
}


# =========================================================
# DEPENDENCY CHECKING
# =========================================================

def module_installed(module):

    try:
        return importlib.util.find_spec(module) is not None

    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def check_missing(modules):

    missing = []

    for module, package in modules.items():

        if not module_installed(module):
            missing.append((module, package))

    return missing


# =========================================================
# AUTOMATIC INSTALLATION
# =========================================================

def install_packages(packages):

    if not packages:
        return True

    print("\nProject Zero: Installing missing dependencies...")

    for package in packages:
        print(f"\nInstalling {package}...")

        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            package
        ]

        try:
            subprocess.check_call(command)

            print(f"Successfully installed {package}.")

        except subprocess.CalledProcessError:
            print(f"\nCould not install {package}.")
            return False

    return True


def install_core_dependencies():

    print("\nProject Zero: Checking required dependencies...")

    missing = check_missing(REQUIRED_MODULES)

    if not missing:
        print("All required dependencies are installed.")
        return True

    packages = [
        package
        for module, package in missing
    ]

    print("\nMissing required dependencies:")

    for package in packages:
        print(f" - {package}")

    if not install_packages(packages):
        return False

    # Check again after installation.
    remaining = check_missing(REQUIRED_MODULES)

    if remaining:
        print("\nSome required dependencies are still missing.")

        for module, package in remaining:
            print(f" - {package}")

        return False

    print("\nAll required dependencies are ready.")

    return True


# =========================================================
# OPTIONAL DEPENDENCIES
# =========================================================

def install_optional_dependencies():

    print("\nProject Zero: Checking optional dependencies...")

    missing = check_missing(OPTIONAL_MODULES)

    if not missing:
        print("All optional dependencies are installed.")
        return

    print("\nSome optional features may need additional packages:")

    for module, package in missing:
        print(f" - {package}")

    print(
        "\nThese packages are used for neural network "
        "and training features."
    )

    # Do not attempt interactive prompts without a terminal.
    if not sys.stdin.isatty():
        print("Skipping optional installation in non-interactive mode.")
        return

    choice = input(
        "\nWould you like to install the optional packages now? (y/n): "
    ).strip().lower()

    if choice not in ("y", "yes"):
        print("Optional installation skipped.")
        return

    for module, package in missing:

        if module == "torch":
            print(
                "\nPyTorch installation can depend on your "
                "operating system and processor."
            )

            print(
                "On Raspberry Pi, use a compatible PyTorch "
                "installation rather than assuming a standard "
                "package is available."
            )

            if platform.machine().lower() in (
                "aarch64",
                "arm64",
                "armv7l"
            ):
                print("Detected an ARM-based system.")
                print("Skipping automatic PyTorch installation.")
                continue

        install_packages([package])

    print("\nOptional dependency check complete.")


# =========================================================
# STOCKFISH INFORMATION
# =========================================================

def show_stockfish_information():

    print("\nProject Zero: Checking Stockfish...")

    try:
        if str(ENGINE_FOLDER) not in sys.path:
            sys.path.insert(0, str(ENGINE_FOLDER))

        from stockfish_config import get_stockfish_path

        stockfish_path = get_stockfish_path()

        if stockfish_path:
            print("Stockfish found:")
            print(stockfish_path)

        else:
            print("Stockfish was not found.")
            print(
                "You can still play against Project Zero. "
                "Engine Battle requires Stockfish."
            )

    except Exception as error:
        print("Stockfish detection could not run.")
        print(f"Details: {error}")


# =========================================================
# START GRAPHICAL INTERFACE
# =========================================================

def launch_project_zero():

    print("================================")
    print("       PROJECT ZERO")
    print("   From Zero. Beyond Limits.")
    print("================================")

    print("\nStarting Project Zero setup...")

    if not GUI_FILE.exists():

        print("\nERROR: Chess GUI could not be found.")
        print(f"Expected location: {GUI_FILE}")

        return False

    # Make project folders importable.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    if str(ENGINE_FOLDER) not in sys.path:
        sys.path.insert(0, str(ENGINE_FOLDER))

    # Make the project root the working directory.
    os.chdir(PROJECT_ROOT)

    # Install required packages when missing.
    if not install_core_dependencies():
        print("\nProject Zero cannot continue without its required packages.")
        return False

    # Optional packages are handled separately.
    install_optional_dependencies()

    # Check Stockfish without making it mandatory.
    show_stockfish_information()

    print("\nProject Zero is launching...")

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
            "\nCheck the installation instructions "
            "for the missing component."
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
