# Project Zero

### From Zero. Beyond Limits.

Project Zero is an evolving chess engine designed to learn and improve over time.

It combines traditional chess search, neural networks, game analysis and model training to develop stronger chess-playing abilities.

This guide explains how to install Project Zero on Windows, macOS, Linux and Raspberry Pi OS.

---

# 1. Project Zero Features

- Play chess against Project Zero.
- Legal chess move generation.
- Graphical chess interface.
- Undo moves and review game history.
- Save games locally in PGN format.
- Play engine battles against Stockfish.
- Neural network evaluation and move selection.
- Train neural network models.
- Evaluate candidate models before approval.
- Manually approve and roll back models.
- Automatic dependency checking.
- Optional automatic Stockfish installation.
- Optional automatic GitHub game synchronization.

# 2. System Requirements

Recommended:

- Python 3.11 or newer.
- 64-bit operating system where supported.
- Internet connection for initial installation.
- Available storage for Python packages and model files.
- Stockfish for engine battles and game analysis.

Project Zero can play locally without GitHub or a central server.

# 3. Installing Python

Python is required to run Project Zero.

## Windows

1. Visit https://www.python.org/downloads/windows/
2. Download a suitable 64-bit Python installer.
3. Open the installer.
4. Enable the option to add Python to PATH, if offered.
5. Select Install Now.
6. Open Command Prompt.
7. Enter:

```bash
python --version
```

## macOS

1. Visit https://www.python.org/downloads/macos/
2. Download the installer suitable for your Mac.
3. Open the downloaded package.
4. Follow the installation instructions.
5. Open Terminal.
6. Enter:

```bash
python3 --version
```

## Linux

On Debian or Ubuntu-based distributions:

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
```

Check Python:

```bash
python3 --version
```

## Raspberry Pi OS

Open Terminal:

```bash
sudo apt update
sudo apt upgrade
sudo apt install python3 python3-pip python3-venv
```

Check Python:

```bash
python3 --version
```

# 4. Installing Git

Git is used to download Project Zero and manage its source code.

## Windows

Visit:

https://git-scm.com/downloads/win

Download Git for Windows and follow the installation instructions.

Check:

```bash
git --version
```

## macOS

Open Terminal:

```bash
xcode-select --install
```

Follow the installation instructions.

Check:

```bash
git --version
```

## Linux and Raspberry Pi OS

```bash
sudo apt update
sudo apt install git
```

Check:

```bash
git --version
```

# 5. Installing Thonny (Optional)

Thonny is a beginner-friendly Python editor.

You do not need Thonny to run Project Zero, but it is useful for editing code.

Visit:

https://thonny.org/

On Linux and Raspberry Pi OS:

```bash
sudo apt install thonny
```

## Configuring Thonny

If you use a virtual environment:

1. Open Thonny.
2. Open Tools.
3. Select Options.
4. Find the Interpreter settings.
5. Select the Python interpreter inside your Project Zero virtual environment.

# 6. Downloading Project Zero

Open the Project Zero GitHub repository.

You can download the source code using either method.

## Method A: Download ZIP

1. Open the repository on GitHub.
2. Select the green Code button.
3. Select Download ZIP.
4. Extract the downloaded ZIP file.
5. Open the extracted Project Zero folder.

## Method B: Git

Open a terminal:

```bash
git clone https://github.com/YOUR-USERNAME/Project-Zero.git
```

Replace `YOUR-USERNAME` with the repository owner's GitHub username.

Enter the project folder:

```bash
cd Project-Zero
```

# 7. Creating a Virtual Environment

A virtual environment keeps Project Zero's Python dependencies separate from other Python programs.

## Windows

```bash
python -m venv project-zero-env
```

Activate:

```bash
project-zero-env\Scripts\activate
```

## macOS

```bash
python3 -m venv project-zero-env
source project-zero-env/bin/activate
```

## Linux

```bash
python3 -m venv project-zero-env
source project-zero-env/bin/activate
```

## Raspberry Pi OS

```bash
python3 -m venv project-zero-env
source project-zero-env/bin/activate
```

When activated, your terminal should show the environment name.

# 8. Installing Project Zero Dependencies

With your virtual environment activated, upgrade pip:

```bash
python -m pip install --upgrade pip
```

Project Zero includes an automatic dependency installer in its launcher.

Start Project Zero using:

```bash
python launch.py
```

On systems where the Python command is `python3`:

```bash
python3 launch.py
```

The launcher checks the required dependencies:

- python-chess
- PySide6

If a required dependency is missing, the launcher attempts to install it using the active Python interpreter.

It also checks optional packages:

- NumPy
- PyTorch

The launcher offers to install optional packages when they are missing.

**Important:** PyTorch installation depends on your operating system, Python version and processor architecture. Automatic PyTorch installation is skipped on detected ARM systems, including Raspberry Pi.

## Raspberry Pi and Other ARM Computers

Install the compatible packages using your virtual environment:

```bash
python -m pip install python-chess PySide6 numpy
```

For neural network features, consult the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

Choose a compatible build for your system.

# 9. Installing Stockfish

Stockfish is a separate chess engine used for engine battles, game analysis and training-data preparation.

Project Zero automatically checks whether Stockfish is installed.

If it cannot find Stockfish, the launcher can offer an installation method supported by your operating system.

Installation always requires your permission.

## Windows

The launcher can use Windows Package Manager (WinGet) when available.

Alternatively, visit:

https://stockfishchess.org/download/

Download and extract a suitable Windows version.

## macOS

If Homebrew is installed, use:

```bash
brew install stockfish
```

Alternatively, visit:

https://stockfishchess.org/download/

## Ubuntu and Debian Linux

```bash
sudo apt update
sudo apt install stockfish
```

## Raspberry Pi OS

```bash
sudo apt update
sudo apt install stockfish
```

Check that Stockfish is available:

```bash
stockfish
```

Type:

```text
quit
```

to exit.

## If Stockfish Cannot Be Found

Project Zero supports a manually configured Stockfish location using:

`PZ_STOCKFISH_PATH`

This allows users to specify the executable location when automatic detection does not find it.

Stockfish is optional for normal chess games against Project Zero. Engine Battle and Stockfish-based analysis require it.

# 10. Starting Project Zero

Make sure your virtual environment is activated.

From the Project Zero folder, run:

```bash
python launch.py
```

Or:

```bash
python3 launch.py
```

The launcher will:

1. Locate the Project Zero installation.
2. Check required Python dependencies.
3. Offer to install missing required dependencies.
4. Check optional neural network dependencies.
5. Detect Stockfish.
6. Offer Stockfish installation if supported.
7. Start the graphical chess interface.

# 11. Game Storage
