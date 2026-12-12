
# Project Zero

### From Zero. Beyond Limits.

Project Zero is an evolving chess engine designed to learn and improve over time.

It combines traditional chess search, neural networks, game analysis and model training to develop stronger chess-playing abilities.

This guide explains how to install Project Zero on Windows, macOS, Linux and Raspberry Pi OS.

---

# 1. Project Zero features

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
- Optional automatic GitHub game synchronization.

# 2. System requirements

Recommended:
- Python 3.11 or newer.
- 64-bit operating system where supported.
- Internet connection for initial installation.
- Enough available storage for Python, PyTorch and model files.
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

You should see your installed Python version.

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

Open a terminal.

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

Open Terminal on your Raspberry Pi.

Enter:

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

1. Visit https://git-scm.com/downloads/win
2. Download Git for Windows.
3. Open the installer.
4. Follow the installation instructions.
5. Open Command Prompt and enter:

```bash
git --version
```

## macOS

Open Terminal and enter:

```bash
xcode-select --install
```

Follow the installation instructions.

Alternatively, Git can be installed using Homebrew.

Check the installation:

```bash
git --version
```

## Linux and Raspberry Pi OS

Open Terminal:

```bash
sudo apt update
sudo apt install git
```

Check:

```bash
git --version
```

# 5. Installing Thonny (optional)

Thonny is a beginner-friendly Python editor.

You do not need Thonny to run Project Zero, but it is useful for editing code.

Visit:

https://thonny.org/

Choose the installer for your operating system.

Follow the installation instructions.

On Linux and Raspberry Pi OS, you can also use:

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

Open a terminal and enter:

```bash
git clone https://github.com/YOUR-USERNAME/Project-Zero.git
```

Replace YOUR-USERNAME with the repository owner's GitHub username.

Enter the project folder:

```bash
cd Project-Zero
```

# 7. Creating a virtual environment

A virtual environment keeps Project Zero's Python dependencies separate from other Python programs.

## Windows

Open Command Prompt inside the Project Zero folder:

```bash
python -m venv project-zero-env
```

Activate it:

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

# 8. Installing Python dependencies

Update pip:

```bash
python -m pip install --upgrade pip
```

For supported Windows, macOS and Linux installations, install the project dependencies:

```bash
pip install -r requirements.txt
```

The dependencies include:

| Package | Purpose |
|---|---|
| python-chess | Chess rules, legal moves and PGN |
| numpy | Numerical calculations and training data |
| torch | Neural networks and machine learning |
| PySide6 | Graphical interface |

## Raspberry Pi and other ARM computers

PyTorch availability depends on the operating system, Python version and processor architecture.

First install the other dependencies:

```bash
pip install numpy python-chess PySide6
```

Then consult the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

Choose the correct operating system, package manager and processor-supported build.

Install the compatible PyTorch package before using the neural network features.

Do not assume that a Windows, macOS or x86 Linux PyTorch package will work on a Raspberry Pi.

# 9. Installing Stockfish

Stockfish is a separate chess engine used for engine battles, game analysis and training-data preparation.

## Windows

1. Visit https://stockfishchess.org/download/
2. Download the suitable Windows version.
3. Extract the downloaded files.
4. Locate the Stockfish executable.
5. Make sure Project Zero can access its location.

## macOS

If you use Homebrew:

```bash
brew install stockfish
```

Alternatively, download Stockfish from:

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

If Stockfish starts and displays its engine information, it is installed.

Type:

```text
quit
```

to exit.

# 10. Starting Project Zero

Make sure your virtual environment is activated.

From the Project Zero folder, run:

```bash
python engine/project_zero_gui.py
```

On systems where the Python command is `python3`, use:

```bash
python3 engine/project_zero_gui.py
```

The Project Zero graphical interface should open.

# 11. Game storage

Project Zero saves games locally.

```text
games/
├── human/
├── stockfish/
└── imported/
```

Training data and model files are stored separately.

```text
training/
├── analysis/
├── datasets/
└── checkpoints/

models/
├── candidate/
├── approved/
└── backups/
```

Keep these folders when updating Project Zero if you want to preserve your games and trained models.

# 12. Neural network and learning

Project Zero includes a neural network with:

- A policy head for move selection.
- A value head for position evaluation.
- A training pipeline.
- Candidate model evaluation.
- Manual model approval.
- Model backup and rollback.

Candidate models must pass evaluation before approval.

Training can require substantial processing time and memory. Performance depends on the computer.

# 13. Optional GitHub synchronization

GitHub synchronization is optional.

Project Zero can work locally without:
- A GitHub account.
- A GitHub access token.
- A central learning server.
- An internet connection during normal offline chess games.

To enable synchronization, configure:

- `PZ_GITHUB_TOKEN`
- `PZ_GITHUB_REPO`
- `PZ_GITHUB_BRANCH`

The token should have only the repository permissions needed for game-file synchronization.

Never publish your access token or commit it to the repository.

# 14. Troubleshooting

## Python command not found

Python may not be installed or added to PATH.

Reinstall Python or use the correct command for your system.

## ModuleNotFoundError

Make sure your virtual environment is activated.

Then install the project dependencies:

```bash
pip install -r requirements.txt
```

## PyTorch installation problems

Check that your Python version, operating system and processor are supported by the selected PyTorch build.

Use:

https://pytorch.org/get-started/locally/

## Stockfish not found

Make sure Stockfish is installed and available to Project Zero.

## GUI does not open

Check that:
- Your virtual environment is activated.
- PySide6 is installed.
- Python dependencies are installed.
- You are running the command from the Project Zero folder.

If the problem continues, save the error message so it can be investigated.

# 15. Project status

Project Zero is under active development.

The first public release is planned as a standalone beta.

Some installation instructions and features may change as development continues.

# License

See [LICENSE](LICENSE).

---

**Project Zero**

*From Zero. Beyond Limits.*
