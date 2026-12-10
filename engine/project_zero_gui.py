
import sys
import chess
import chess.svg

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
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

# Import the existing Project Zero AI engine.
from project_zero import choose_ai_move, save_game


class ProjectZero(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Project Zero")
        self.setMinimumSize(900, 650)

        self.board = chess.Board()
        self.squares = {}
        self.selected_square = None
        self.game_saved = False

        self.piece_icons = {
            symbol: self.create_piece_icon(symbol)
            for symbol in "PNBRQKpnbrqk"
        }

        self.create_interface()
        self.update_board()

    def create_piece_icon(self, symbol):

        piece = chess.Piece.from_symbol(symbol)
        svg = chess.svg.piece(piece, size=100)

        renderer = QSvgRenderer(
            QByteArray(svg.encode("utf-8"))
        )

        pixmap = QPixmap(100, 100)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()

        return QIcon(pixmap)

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

        for row in range(8):
            for col in range(8):

                square_button = QPushButton()
                square_button.setFixedSize(72, 72)
                square_button.setIconSize(QSize(60, 60))

                square_button.clicked.connect(
                    lambda checked=False, r=row, c=col:
                    self.square_clicked(r, c)
                )

                board_layout.addWidget(
                    square_button, row, col
                )

                self.squares[(row, col)] = square_button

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
        tagline.setStyleSheet(
            "color: #aaaaaa; font-size: 13px;"
        )

        self.status = QLabel("Your move — White")
        self.status.setStyleSheet(
            "color: white; font-size: 16px;"
        )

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

        central.setStyleSheet(
            "background-color: #181818;"
        )

    def square_clicked(self, row, col):

        # The human always plays White.
        if self.board.turn != chess.WHITE:
            return

        if self.board.is_game_over():
            return

        square = chess.square(col, 7 - row)
        piece = self.board.piece_at(square)

        if self.selected_square is None:

            if piece and piece.color == chess.WHITE:
                self.selected_square = square

            self.update_board()
            return

        if square == self.selected_square:
            self.selected_square = None
            self.update_board()
            return

        move = chess.Move(
            self.selected_square,
            square
        )

        selected_piece = self.board.piece_at(
            self.selected_square
        )

        # Automatically promote pawns to queens.
        if (
            selected_piece
            and selected_piece.piece_type == chess.PAWN
            and chess.square_rank(square) in (0, 7)
        ):
            move.promotion = chess.QUEEN

        if move in self.board.legal_moves:

            san_move = self.board.san(move)
            move_number = self.board.fullmove_number

            self.board.push(move)

            self.history.addItem(
                f"{move_number}. {san_move}"
            )

            self.selected_square = None
            self.update_board()

            if self.board.is_game_over():
                self.finish_game()
                return

            self.play_ai_turn()

        else:

            if piece and piece.color == chess.WHITE:
                self.selected_square = square
            else:
                self.selected_square = None

            self.update_board()

    def play_ai_turn(self):

        self.status.setText(
            "Project Zero is thinking..."
        )

        # Allow the thinking message to appear.
        QApplication.processEvents()

        # Ask the existing engine to calculate its move.
        ai_move = choose_ai_move(self.board)

        if ai_move is None:
            self.finish_game()
            return

        move_number = self.board.fullmove_number
        san_move = self.board.san(ai_move)

        self.board.push(ai_move)

        self.history.addItem(
            f"{move_number}... {san_move}"
        )

        self.update_board()

        if self.board.is_game_over():
            self.finish_game()
        else:
            self.status.setText("Your move — White")

    def finish_game(self):

        result = self.board.result()

        self.status.setText(
            f"Game over — {result}"
        )

        self.selected_square = None
        self.update_board()

        if not self.game_saved:
            save_game(self.board, result)
            self.game_saved = True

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

                color = (
                    light
                    if (row + col) % 2 == 0
                    else dark
                )

                if square == self.selected_square:
                    color = "#F6F669"

                if piece:
                    button.setIcon(
                        self.piece_icons[piece.symbol()]
                    )
                    button.setText("")

                elif square in legal_targets:
                    button.setIcon(QIcon())
                    button.setText("•")

                else:
                    button.setIcon(QIcon())
                    button.setText("")

                if (
                    square in legal_targets
                    and piece is not None
                ):
                    border = "5px solid #245b32"
                else:
                    border = "none"

                button.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {color};
                        border: {border};
                        padding: 0px;
                        margin: 0px;
                        color: #245b32;
                        font-size: 38px;
                    }}
                """)

    def new_game(self):

        self.board.reset()
        self.selected_square = None
        self.history.clear()
        self.game_saved = False

        self.status.setText("Your move — White")

        self.update_board()

    def undo_move(self):

        if not self.board.move_stack:
            return

        # If the AI has replied, undo both moves.
        if self.board.turn == chess.WHITE:
            self.board.pop()

            if self.board.move_stack:
                self.board.pop()

            if self.history.count() > 0:
                self.history.takeItem(
                    self.history.count() - 1
                )

        else:
            # If the human just made the final move,
            # undo only that move.
            self.board.pop()

        if self.history.count() > 0:
            self.history.takeItem(
                self.history.count() - 1
            )

        self.selected_square = None
        self.game_saved = False

        self.status.setText("Your move — White")
        self.update_board()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = ProjectZero()
    window.show()

    sys.exit(app.exec())
