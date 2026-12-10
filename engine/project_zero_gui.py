
import sys
import chess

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


def make_piece_svg(symbol):
    is_white = symbol.isupper()
    piece_type = symbol.upper()

    fill = "#F7F3E9" if is_white else "#30343B"
    outline = "#343434" if is_white else "#111820"

    shapes = {
        "P": """
            <circle cx="50" cy="24" r="11"/>
            <path d="M39 39 Q50 33 61 39 L65 68
                     Q70 76 79 81 L79 88 H21 V81
                     Q30 76 35 68 Z"/>
        """,
        "R": """
            <path d="M28 20 H39 V32 H45 V20 H55 V32
                     H61 V20 H72 V43 H66 L70 76
                     Q74 82 82 86 V91 H18 V86
                     Q26 82 30 76 L34 43 H28 Z"/>
        """,
        "N": """
            <path d="M25 83 Q30 69 35 58
                     Q25 47 31 35
                     Q37 20 56 14
                     Q57 27 69 33
                     Q79 42 72 56
                     Q68 66 77 82
                     L84 87 V92 H16 V87 Z"/>
            <circle cx="57" cy="36" r="3" fill="#D4A84F"/>
        """,
        "B": """
            <path d="M50 12 L64 35 L57 44
                     Q66 53 64 68
                     Q69 77 80 84 V91 H20
                     V84 Q31 77 36 68
                     Q34 53 43 44 L36 35 Z"/>
            <path d="M43 27 L57 48" fill="none"
                  stroke="{outline}" stroke-width="4"/>
        """,
        "Q": """
            <path d="M21 27 L35 43 L50 18
                     L65 43 L79 27 L70 70
                     Q74 80 84 86 V92 H16 V86
                     Q26 80 30 70 Z"/>
            <circle cx="21" cy="23" r="6"/>
            <circle cx="50" cy="13" r="6"/>
            <circle cx="79" cy="23" r="6"/>
        """,
        "K": """
            <path d="M44 10 H56 V25 H70 V36 H56
                     V45 Q68 54 66 70
                     Q72 80 82 86 V92 H18 V86
                     Q28 80 34 70 Q32 54 44 45
                     V36 H30 V25 H44 Z"/>
        """
    }

    details = shapes[piece_type].format(outline=outline)

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg"
         width="100" height="100" viewBox="0 0 100 100">
        <g fill="{fill}" stroke="{outline}"
           stroke-width="4" stroke-linejoin="round"
           stroke-linecap="round">
            {details}
            <path d="M17 92 H83" fill="none"
                  stroke-width="5"/>
        </g>
    """

    if piece_type == "K":
        svg += f"""
        <path d="M50 4 V24 M41 14 H59"
              stroke="{fill}" stroke-width="5"
              stroke-linecap="round"/>
        """

    svg += "</svg>"
    return svg


def create_piece_icon(symbol):
    svg = make_piece_svg(symbol)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))

    pixmap = QPixmap(100, 100)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()

    return QIcon(pixmap)


class ProjectZero(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Project Zero")
        self.setMinimumSize(900, 650)

        self.board = chess.Board()
        self.squares = {}
        self.selected_square = None

        self.piece_icons = {
            symbol: create_piece_icon(symbol)
            for symbol in "PNBRQKpnbrqk"
        }

        self.create_interface()
        self.update_board()

    def create_interface(self):

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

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

                board_layout.addWidget(square_button, row, col)
                self.squares[(row, col)] = square_button

        main_layout.addWidget(board_widget)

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

        if square == self.selected_square:
            self.selected_square = None
            self.update_board()
            return

        move = chess.Move(self.selected_square, square)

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

                if piece:
                    button.setIcon(self.piece_icons[piece.symbol()])
                    button.setText("")
                elif square in legal_targets:
                    button.setIcon(QIcon())
                    button.setText("•")
                else:
                    button.setIcon(QIcon())
                    button.setText("")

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
                        color: #245b32;
                        font-size: 38px;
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
                self.history.takeItem(self.history.count() - 1)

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
