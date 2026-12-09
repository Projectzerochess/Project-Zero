# Project Zero — Raspberry Pi 5 starter

## What this version does
- Runs in Thonny on Raspberry Pi OS.
- Lets you play White against Project Zero as Black.
- Uses legal chess moves and a small minimax search.
- Saves completed games as PGN files in a `games` folder.

## What it does not do yet
This is version 0.1. It does not learn from games, train a neural network, connect to a website, or share data with other computers. We will add those features in later stages after the basic game works reliably.

## Install the chess library in Thonny
1. Open Thonny.
2. Choose **Tools → Manage packages**.
3. Search for `python-chess`.
4. Select it and press **Install**.
5. Wait for the installation to finish.

If that option is unavailable, open the Raspberry Pi terminal and run:
`python3 -m pip install --user python-chess`

## Run it
1. Extract this ZIP on your Raspberry Pi.
2. Open `project_zero.py` in Thonny.
3. Press the green **Run** button.
4. Enter moves using four-character UCI notation, such as `e2e4` or `g1f3`.
5. Type `help` for a reminder, or `quit` to stop.

The board is printed in the Thonny Shell. Uppercase pieces are White; lowercase pieces are Black.

## Search strength
The search depth is set to 2 so the first version stays reasonably quick on a Pi. We can tune it after testing.
