
import sys
from pathlib import Path

import chess
import chess.svg
import chess.pgn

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
    QListWidgetItem,
    QDialog,
    QSizePolicy,
)

from project_zero import choose_ai_move, save_game


class ChessBoard(QWidget):
    """Resizable chessboard with legal move indicators."""

    def __init__(self, interactive=True, parent=None):
        super().__init__(parent)

        self.board = chess.Board()
        self.interactive = interactive
        self.selected_square = None
        self.on_move = None
        self.buttons = {}

        self.setMinimumSize(400, 400)

        self.layout = QGridLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        self.piece_icons = {
            symbol: self.create_piece_icon(symbol)
            for symbol in "PNBRQKpnbrqk"
        }

        for row in range(8):
            for col in range(8):
                button = QPushButton()
                button.setSizePolicy(
                    QSizePolicy.Policy.Expanding,
                    QSizePolicy.Policy.Expanding
                )

                button.clicked.connect(
                    lambda checked=False, r=row, c=col:
                    self.square_clicked(r, c)
                )

                self.layout.addWidget(button, row, col)
                self.buttons[(row, col)] = button

        self.update_board()

    def create_piece_icon(self, symbol):
        piece = chess.Piece.from_symbol(symbol)
        svg = chess.svg.piece(piece, size=120)

        renderer = QSvgRenderer(
            QByteArray(svg.encode("utf-8"))
        )

        pixmap = QPixmap(120, 120)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()

        return QIcon(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)

        square_size = max(32, min(self.width(), self.height()) // 8)
        icon_size = max(28, int(square_size * 0.86))

        for button in self.buttons.values():
            button.setIconSize(QSize(icon_size, icon_size))

    def set_position(self, board):
        self.board = board.copy()
        self.selected_square = None
        self.update_board()

    def square_clicked(self, row, col):
        if not self.interactive or self.on_move is None:
            return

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

        selected_piece = self.board.piece_at(
            self.selected_square
        )

        if (
            selected_piece
            and selected_piece.piece_type == chess.PAWN
            and chess.square_rank(square) in (0, 7)
        ):
            move.promotion = chess.QUEEN

        if move in self.board.legal_moves:
            self.selected_square = None
            self.on_move(move)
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
                button = self.buttons[(row, col)]

                light = "#F0D9B5"
                dark = "#779556"

                color = (
                    light if (row + col) % 2 == 0 else dark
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

                if square in legal_targets and piece:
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
                        font-size: 30px;
                    }}
                """)


class BoardArea(QWidget):
    """Keeps the chessboard square while resizing."""

    def __init__(self, board):
        super().__init__()

        self.board_widget = board

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(
            board,
            alignment=Qt.AlignmentFlag.AlignCenter
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)

        side = min(self.width(), self.height())

        self.board_widget.setFixedSize(side, side)


class ReplayWindow(QDialog):

    def __init__(self, game, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Project Zero - Replay Game")
        self.resize(900, 650)

        self.game = game
        self.states = [game.board()]

        board = game.board()

        for move in game.mainline_moves():
            board.push(move)
            self.states.append(board.copy())

        self.current_index = 0

        self.create_interface()

    def create_interface(self):
        main = QHBoxLayout(self)

        self.board_widget = ChessBoard(interactive=False)
        main.addWidget(self.board_widget, 3)

        side = QVBoxLayout()

        title = QLabel("GAME REPLAY")
        title.setStyleSheet(
            "color: white; font-size: 23px; font-weight: bold;"
        )

        self.move_list = QListWidget()
        self.move_list.setStyleSheet("""
            QListWidget {
                background: #252525;
                color: white;
                font-size: 14px;
                border: 1px solid #444;
            }
        """)

        replay_board = self.states[0]
        for move in self.game.mainline_moves():
            number = replay_board.fullmove_number
            notation = replay_board.san(move)

            if replay_board.turn == chess.WHITE:
                label = f"{number}. {notation}"
            else:
                label = f"{number}... {notation}"

            self.move_list.addItem(label)
            replay_board.push(move)

        self.move_list.currentRowChanged.connect(
            self.show_move
        )

        self.position_label = QLabel("Starting position")

        previous = QPushButton("Previous")
        previous.clicked.connect(self.previous_move)

        next_button = QPushButton("Next")
        next_button.clicked.connect(self.next_move)

        for button in (previous, next_button):
            button.setMinimumHeight(38)

        side.addWidget(title)
        side.addWidget(self.position_label)
        side.addWidget(self.move_list)
        side.addWidget(previous)
        side.addWidget(next_button)

        main.addLayout(side, 1)

        self.setStyleSheet(
            "QDialog { background-color: #181818; color: white; }"
        )

    def show_move(self, row):
        if row < 0:
            self.current_index = 0
        else:
            self.current_index = row + 1

        self.update_replay()

    def update_replay(self):
        self.board_widget.set_position(
            self.states[self.current_index]
        )

        if self.current_index == 0:
            self.position_label.setText("Starting position")
        else:
            self.position_label.setText(
                f"After move {self.current_index}"
            )

    def previous_move(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.move_list.setCurrentRow(
                self.current_index - 1
            )
            self.update_replay()

    def next_move(self):
        if self.current_index < len(self.states) - 1:
            self.current_index += 1
            self.move_list.setCurrentRow(
                self.current_index - 1
            )
            self.update_replay()


class GameHistoryDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Project Zero - Game History")
        self.resize(650, 450)

        self.games_folder = Path("games")
        self.games = []

        self.create_interface()
        self.load_games()

    def create_interface(self):
        layout = QHBoxLayout(self)

        left = QVBoxLayout()
        right = QVBoxLayout()

        title = QLabel("PREVIOUS GAMES")
        title.setStyleSheet(
            "color: white; font-size: 22px; font-weight: bold;"
        )

        self.game_list = QListWidget()
        self.game_list.setStyleSheet("""
            QListWidget {
                background: #252525;
                color: white;
                border: 1px solid #444;
                font-size: 14px;
            }
        """)

        self.game_list.currentRowChanged.connect(
            self.show_game_details
        )

        self.details = QLabel("Select a game to see its details.")
        self.details.setWordWrap(True)
        self.details.setStyleSheet(
            "color: white; font-size: 14px;"
        )

        self.moves = QListWidget()
        self.moves.setStyleSheet("""
            QListWidget {
                background: #252525;
                color: white;
                border: 1px solid #444;
            }
        """)

        replay = QPushButton("Replay Selected Game")
        replay.clicked.connect(self.replay_game)

        close = QPushButton("Close")
        close.clicked.connect(self.close)

        left.addWidget(title)
        left.addWidget(self.game_list)

        right.addWidget(self.details)
        right.addWidget(self.moves)
        right.addWidget(replay)
        right.addWidget(close)

        layout.addLayout(left, 1)
        layout.addLayout(right, 2)

        self.setStyleSheet(
            "QDialog { background-color: #181818; color: white; }"
        )

    def load_games(self):
        self.games = []
        self.game_list.clear()

        if not self.games_folder.exists():
            self.game_list.addItem("No saved games yet.")
            return

        files = sorted(
            self.games_folder.glob("*.pgn"),
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )

        for path in files:
            try:
                with path.open("r", encoding="utf-8") as file:
                    game = chess.pgn.read_game(file)

                if game is None:
                    continue

                self.games.append((path, game))

                result = game.headers.get("Result", "*")
                modified = path.stat().st_mtime
                date = __import__("datetime").datetime.fromtimestamp(
                    modified
                ).strftime("%Y-%m-%d")

                self.game_list.addItem(
                    f"{path.stem}   |   {result}   |   {date}"
                )

            except (OSError, ValueError):
                continue

        if not self.games:
            self.game_list.addItem("No saved games yet.")

    def show_game_details(self, row):
        self.moves.clear()

        if row < 0 or row >= len(self.games):
            self.details.setText("Select a saved game.")
            return

        path, game = self.games[row]

        self.details.setText(
            f"File: {path.name}\n"
            f"White: {game.headers.get('White', 'Unknown')}\n"
            f"Black: {game.headers.get('Black', 'Unknown')}\n"
            f"Result: {game.headers.get('Result', '*')}"
        )

        board = game.board()

        for move in game.mainline_moves():
            number = board.fullmove_number
            notation = board.san(move)

            if board.turn == chess.WHITE:
                label = f"{number}. {notation}"
            else:
                label = f"{number}... {notation}"

            self.moves.addItem(label)
            board.push(move)

    def replay_game(self):
        row = self.game_list.currentRow()

        if row < 0 or row >= len(self.games):
            return

        path, game = self.games[row]

        window = ReplayWindow(game, self)
        window.exec()


class ProjectZero(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Project Zero")
        self.resize(1150, 750)
        self.setMinimumSize(900, 600)

        self.board = chess.Board()
        self.game_saved = False

        self.create_interface()

    def create_interface(self):
        central = QWidget()
        self.setCentralWidget(central)

        main = QHBoxLayout(central)
        main.setContentsMargins(15, 15, 15, 15)
        main.setSpacing(18)

        self.chess_board = ChessBoard()
        self.chess_board.on_move = self.human_move

        self.board_area = BoardArea(self.chess_board)
        main.addWidget(self.board_area, 3)

        side = QVBoxLayout()
        side.setSpacing(12)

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

        history_title = QLabel("CURRENT GAME")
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

        game_history = QPushButton("Game History")
        game_history.clicked.connect(self.open_game_history)

        undo = QPushButton("Undo Move")
        undo.clicked.connect(self.undo_move)

        for button in (new_game, game_history, undo):
            button.setMinimumHeight(40)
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

        side.addWidget(title)
        side.addWidget(tagline)
        side.addSpacing(12)
        side.addWidget(self.status)
        side.addWidget(history_title)
        side.addWidget(self.history)
        side.addWidget(new_game)
        side.addWidget(game_history)
        side.addWidget(undo)
        side.addStretch()

        main.addLayout(side, 1)

        central.setStyleSheet("background-color: #181818;")

    def human_move(self, move):
        if self.board.turn != chess.WHITE:
            return

        if self.board.is_game_over(claim_draw=True):
            return

        san = self.board.san(move)
        number = self.board.fullmove_number

        self.board.push(move)
        self.history.addItem(f"{number}. {san}")

        self.refresh_board()

        if self.board.is_game_over(claim_draw=True):
            self.finish_game()
            return

        self.play_ai_turn()

    def play_ai_turn(self):
        self.status.setText("Project Zero is thinking...")
        QApplication.processEvents()

        ai_move = choose_ai_move(self.board)

        if ai_move is None:
            self.finish_game()
            return

        number = self.board.fullmove_number
        san = self.board.san(ai_move)

        self.board.push(ai_move)
        self.history.addItem(f"{number}... {san}")

        self.refresh_board()

        if self.board.is_game_over(claim_draw=True):
            self.finish_game()
        else:
            self.status.setText("Your move — White")

    def refresh_board(self):
        self.chess_board.set_position(self.board)

    def finish_game(self):
        outcome = self.board.outcome(claim_draw=True)

        result = (
            outcome.result()
            if outcome else self.board.result()
        )

        self.status.setText(f"Game over — {result}")

        if not self.game_saved:
            save_game(self.board, result)
            self.game_saved = True

    def new_game(self):
        self.board.reset()
        self.history.clear()
        self.game_saved = False
        self.status.setText("Your move — White")
        self.refresh_board()

    def undo_move(self):
        if not self.board.move_stack:
            return

        # Undo the AI move and the human move together.
        if self.board.turn == chess.WHITE:
            self.board.pop()
            if self.board.move_stack:
                self.board.pop()
        else:
            self.board.pop()

        self.history.clear()

        replay = chess.Board()
        for move in self.board.move_stack:
            number = replay.fullmove_number
            san = replay.san(move)

            if replay.turn == chess.WHITE:
                label = f"{number}. {san}"
            else:
                label = f"{number}... {san}"

            self.history.addItem(label)
            replay.push(move)

        self.game_saved = False
        self.status.setText("Your move — White")
        self.refresh_board()

    def open_game_history(self):
        dialog = GameHistoryDialog(self)
        dialog.exec()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = ProjectZero()
    window.show()

    sys.exit(app.exec())
