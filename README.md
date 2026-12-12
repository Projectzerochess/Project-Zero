
# Project Zero

### From Zero. Beyond Limits.

Project Zero is an evolving chess engine designed to learn and improve over time.

It starts with the ability to understand chess rules, generate legal moves, and evaluate positions. Its long-term goal is to develop stronger chess understanding through neural networks, training, and game analysis.

## Features

- Play chess against Project Zero.
- Legal chess move generation.
- Graphical chess interface.
- Undo moves and review game history.
- Save games locally in PGN format.
- Play engine battles against Stockfish.
- Neural network evaluation and move selection.
- Train neural network models using collected games.
- Evaluate candidate models before approval.
- Approve and roll back models manually.
- Optional automatic GitHub game synchronization.

## Standalone operation

Project Zero is designed to work locally.

You do not need:
- A GitHub account.
- A GitHub token.
- An internet connection for normal chess games.
- A central learning server.

GitHub synchronization is optional and is only used when configured.

## Requirements

- Python 3.10 or newer.
- Python dependencies listed in `requirements.txt`.
- Stockfish for engine battles and game analysis.
- A supported operating system.

A compatible PyTorch installation is required for neural network features.

## Installation

### 1. Download Project Zero

Download or clone this repository.

### 2. Create a virtual environment

Open a terminal in the Project Zero folder.

Linux:

```bash
python3 -m venv project-zero-env
source project-zero-env/bin/activate
```

Windows:

```powershell
python -m venv project-zero-env
project-zero-env\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation may require a platform-specific installation method, particularly on Raspberry Pi.

### 4. Install Stockfish

Install Stockfish using the instructions for your operating system.

Make sure the Stockfish executable is available to Project Zero.

Stockfish is used for engine battles, game analysis, and training-data preparation.

## Starting Project Zero

From the project folder, launch the graphical interface:

```bash
python engine/project_zero_gui.py
```

## Game storage

Games are stored locally:

```text
games/
├── human/
├── stockfish/
└── imported/
```

Training data and model files are stored separately:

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

## Neural network and learning

Project Zero includes a neural network with:

- A policy head for move selection.
- A value head for position evaluation.
- A training pipeline.
- Candidate model evaluation.
- Manual model approval.
- Model backup and rollback.

New candidate models must be evaluated before they can be approved.

## Optional GitHub synchronization

Project Zero can synchronize game files with GitHub.

This feature requires a GitHub repository and a suitably configured access token.

Without those credentials, Project Zero continues to work locally. GitHub is not required to play chess.

Never publish your GitHub access token or commit it to this repository.

## Project status

Project Zero is under active development.

The first public release is planned as a standalone beta. Features and installation instructions may change as development continues.

## License

See [LICENSE](LICENSE).

---

**Project Zero**

*From Zero. Beyond Limits.*
