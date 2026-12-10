
import sys
import chess

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QListWidget,
    QGridLayout,
    QSizePolicy,
)
from PySide6.QtCore import Qt


class ProjectZero(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Project Zero")
        self.setMinimumSize(850, 650)

        self.board = chess.Board()
        self.squares = {}

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)

        # Chess board
        board_layout = QGridLayout()
        board_layout.setSpacing(0)
        board_layout.setHorizontalSpacing(0)
        board_layout.setVerticalSpacing(0)
        board_layout.setContentsMargins(0, 0, 0, 0)

        light = "#F0D9B5"
        dark = "#779556"

        for row in range(8):
            for col in range(8):
                square = QPushButton()
                square.setFixedSize(75, 75)
square.setSizePolicy(
    QSizePolicy.Fixed,
    QSizePolicy.Fixed
)

                color = light if (row + col) % 2 == 0 else dark

                square.setStyleSheet(
    f"""
    QPushButton {{
        background-color: {color};
        border: 0px;
        padding: 0px;
        margin: 0px;
        font-size: 48px;
    }}
    """
)

                square.clicked.connect(
                    lambda checked=False, r=row, c=col:
                    self.square_clicked(r, c)
                )

                board_layout.addWidget(square, row, col)
                self.squares[(row, col)] = square

        main_layout.addLayout(board_layout, 3)

        # Side panel
        side_panel = QVBoxLayout()

        title = QLabel("PROJECT ZERO")
        title.setStyleSheet(
            "font-size: 25px;"
            "font-weight: bold;"
            "color: white;"
        )

        tagline = QLabel("From Zero. Beyond Limits.")
        tagline.setStyleSheet("color: #aaaaaa;")

        self.status = QLabel("Your move — White")
        self.status.setStyleSheet(
            "color: white; font-size: 16px;"
        )

        self.history = QListWidget()
        self.history.setStyleSheet(
            "background-color: #252525;"
            "color: white;"
        )

        new_game = QPushButton("New Game")
        new_game.clicked.connect(self.new_game)

        side_panel.addWidget(title)
        side_panel.addWidget(tagline)
        side_panel.addSpacing(20)
        side_panel.addWidget(self.status)
        side_panel.addWidget(QLabel("Move History"))
        side_panel.addWidget(self.history)
        side_panel.addWidget(new_game)
        side_panel.addStretch()

        main_layout.addLayout(side_panel, 1)

        central.setStyleSheet("background-color: #181818;")

        self.update_board()

    def square_clicked(self, row, col):
        square = chess.square(col, 7 - row)

        if not hasattr(self, "selected_square"):
            self.selected_square = square
            return

        move = chess.Move(self.selected_square, square)

        if move in self.board.legal_moves:
            self.board.push(move)
            self.history.addItem(move.uci())
            self.status.setText("Move played")

        self.selected_square = square
        self.update_board()

    def update_board(self):
        symbols = {
            "P": "♙", "N": "♘", "B": "♗",
            "R": "♖", "Q": "♕", "K": "♔",
            "p": "♟", "n": "♞", "b": "♝",
            "r": "♜", "q": "♛", "k": "♚",
        }

        for row in range(8):
            for col in range(8):
                square = chess.square(col, 7 - row)
                piece = self.board.piece_at(square)

                self.squares[(row, col)].setText(
                    symbols[piece.symbol()] if piece else ""
                )

    def new_game(self):
        self.board.reset()
        self.history.clear()
        self.status.setText("Your move — White")
        if hasattr(self, "selected_square"):
            del self.selected_square
        self.update_board()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ProjectZero()
    window.show()
    sys.exit(app.exec())
