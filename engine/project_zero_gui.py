
import sys
import chess

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QListWidget,
)


class ProjectZero(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Project Zero")
        self.setMinimumSize(900, 650)

        self.board = chess.Board()
        self.squares = {}
        self.selected_square = None

        self.piece_symbols = {
            "P": "♙", "N": "♘", "B": "♗",
            "R": "♖", "Q": "♕", "K": "♔",
            "p": "♟", "n": "♞", "b": "♝",
            "r": "♜", "q": "♛", "k": "♚",
        }

        self.create_interface()
        self.update_board()

    def create_interface(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # Chessboard
        board_widget = QWidget()
        board_widget.setFixedSize(576, 576)

        board_layout = QGridLayout(board_widget)
        board_layout.setContentsMargins(0, 0, 0, 0)
        board_layout.setSpacing(0)

        light = "#F0D9B5"
        dark = "#779556"

        for row in range(8):
            for col in range(8):

                square = QPushButton()
                square.setFixedSize(72, 72)

                color = light if (row + col) % 2 == 0 else dark

                square.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {color};
                        border: none;
                        padding: 0px;
                        margin: 0px;
                        font-size: 48px;
                    }}
                """)

                square.clicked.connect(
                    lambda checked=False, r=row, c=col:
                    self.square_clicked(r, c)
                )

                board_layout.addWidget(square, row, col)
                self.squares[(row, col)] = square

        main_layout.addWidget(board_widget)

        # Side panel
        side_panel = QVBoxLayout()
        side_panel.setSpacing(12)

        title = QLabel("PROJECT ZERO")
        title.setStyleSheet("""
            color: white;
            font-size: 27px;
            font-weight: bold;
        """)

        tagline = QLabel("From Zero. Beyond Limits.")
        tagline.setStyleSheet("color: #aaaaaa; font-size: 13px;")

        self.status = QLabel("Your move — White")
        self.status.setStyleSheet("color: white; font-size: 16px;")

        history_title = QLabel("MOVE HISTORY")
        history_title.setStyleSheet("""
            color: white;
            font-weight: bold;
            font-size: 14px;
        """)

        self.history = QListWidget()
        self.history.setStyleSheet("""
            QListWidget {
                background-color: #252525;
                color: white;
                border: 1px solid #444444;
                font-size: 14px;
            }
        """)

        new_game = QPushButton("New Game")
        new_game.clicked.connect(self.new_game)

        undo = QPushButton("Undo Move")
        undo.clicked.connect(self.undo_move)

        for button in (new_game, undo):
            button.setMinimumHeight(38)
            button.setStyleSheet("""
                QPushButton {
                    background-color: #779556;
                    color: white;
                    border: none;
                    border-radius: 5px;
                    font-size: 14px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #8eaa6c;
                }
            """)

        side_panel.addWidget(title)
        side_panel.addWidget(tagline)
        side_panel.addSpacing(15)
        side_panel.addWidget(self.status)
        side_panel.addWidget(history_title)
        side_panel.addWidget(self.history)
        side_panel.addWidget(new_game)
        side_panel.addWidget(undo)
        side_panel.addStretch()

        main_layout.addLayout(side_panel, 1)

        central.setStyleSheet("background-color: #181818;")

    def square_clicked(self, row, col):

        square = chess.square(col, 7 - row)
        piece = self.board.piece_at(square)

        if self.selected_square is None:

            if piece and piece.color == self.board.turn:
                self.selected_square = square

            self.update_board()
            return

        # Clicking the selected piece deselects it.
        if square == self.selected_square:
            self.selected_square = None
            self.update_board()
            return

        move = chess.Move(self.selected_square, square)

        # Automatically promote pawns to queens.
        selected_piece = self.board.piece_at(self.selected_square)

        if (
            selected_piece
            and selected_piece.piece_type == chess.PAWN
            and chess.square_rank(square) in (0, 7)
        ):
            move.promotion = chess.QUEEN

        if move in self.board.legal_moves:

            san_move = self.board.san(move)
            move_number = self.board.fullmove_number

            if self.board.turn == chess.WHITE:
                notation = f"{move_number}. {san_move}"
            else:
                notation = f"{move_number}... {san_move}"

            self.board.push(move)
            self.history.addItem(notation)

            self.selected_square = None

            if self.board.is_game_over():
                self.status.setText("Game finished")
            else:
                self.status.setText(
                    "Your move — "
                    + ("White" if self.board.turn else "Black")
                )

        else:

            # Allow selecting another piece of the same color.
            if piece and piece.color == self.board.turn:
                self.selected_square = square
            else:
                self.selected_square = None

        self.update_board()

    def update_board(self):

        legal_targets = set()

        if self.selected_square is not None:

            legal_targets = {
                move.to_square
                for move in self.board.legal_moves
                if move.from_square == self.selected_square
            }

        for row in range(8):
            for col in range(8):

                square = chess.square(col, 7 - row)
                piece = self.board.piece_at(square)

                button = self.squares[(row, col)]

                light = "#F0D9B5"
                dark = "#779556"

                color = light if (row + col) % 2 == 0 else dark

                if square == self.selected_square:
                    color = "#F6F669"

                # Display chess pieces.
                if piece:
                    symbol = self.piece_symbols[piece.symbol()]
                else:
                    symbol = ""

                # Show legal move dots.
                if square in legal_targets and piece is None:
                    symbol = "•"

                button.setText(symbol)

                # Show a ring around legal captures.
                if square in legal_targets and piece is not None:
                    border = "5px solid #245b32"
                else:
                    border = "none"

                button.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {color};
                        border: {border};
                        padding: 0px;
                        margin: 0px;
                        font-size: 48px;
                    }}
                """)

    def new_game(self):

        self.board.reset()
        self.selected_square = None
        self.history.clear()
        self.status.setText("Your move — White")
        self.update_board()

    def undo_move(self):

        if self.board.move_stack:

            self.board.pop()
            self.selected_square = None

            if self.history.count() > 0:
                self.history.takeItem(
                    self.history.count() - 1
                )

            self.status.setText(
                "Your move — "
                + ("White" if self.board.turn else "Black")
            )

            self.update_board()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = ProjectZero()
    window.show()

    sys.exit(app.exec())
