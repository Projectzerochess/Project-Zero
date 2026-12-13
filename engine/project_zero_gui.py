
"""
Project Zero - Chess GUI
Version: 1.1

Features:
- Responsive 2D chessboard
- Legal move indicators
- Human vs Project Zero
- Background AI thinking
- Configurable AI search depth and thinking time
- Configurable neural network evaluation
- Pawn promotion choices
- Undo and Game History
- Import and manage PGN games
- Game replay
- Background Engine Battle against Stockfish
- Configurable battle limits and thinking time
- Automatic background GitHub game syncing
- Neural network status display
- Automatic cross-platform Stockfish detection
- Live GitHub sync status panel
- Manual GitHub sync button
- Last successful sync information
- Persistent settings window
- Dark and light application themes
"""

import sys
import threading
from pathlib import Path

import chess
import chess.svg
import chess.pgn
import chess.engine

from PySide6.QtCore import (
    QByteArray, QSize, Qt, QThread, Signal, QTimer
)
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QHBoxLayout, QVBoxLayout, QGridLayout,
    QFormLayout, QLabel, QPushButton, QListWidget,
    QDialog, QSizePolicy, QSpinBox,
    QComboBox, QProgressBar, QGroupBox,
    QInputDialog, QMessageBox, QCheckBox,
    QDoubleSpinBox, QLineEdit, QDialogButtonBox,
    QTabWidget, QFileDialog
)

from project_zero import (
    choose_ai_move_time,
    save_game,
    save_battle_game,
    get_neural_engine
)

from sync_service import SyncService
from stockfish_config import get_stockfish_path
from config_manager import get_config_manager
from game_manager import GameManager


# =========================================================
# CONFIGURATION HELPERS
# =========================================================

def setting_value(config, section, key, default=None):
    """Safely read one setting from the configuration manager."""

    try:
        settings = config.get_all()
        return settings.get(section, {}).get(key, default)
    except Exception:
        return default


def save_settings(config, updates):
    """Update and save settings through ConfigManager."""

    config.update(updates)
    config.save()


# =========================================================
# SETTINGS WINDOW
# =========================================================

class SettingsDialog(QDialog):

    def __init__(self, config, parent=None):
        super().__init__(parent)

        self.config = config

        self.setWindowTitle("Project Zero - Settings")
        self.resize(620, 650)

        self.create_interface()
        self.load_current_settings()

    def create_interface(self):

        layout = QVBoxLayout(self)

        title = QLabel("PROJECT ZERO SETTINGS")
        title.setStyleSheet(
            "font-size: 22px; font-weight: bold;"
        )

        subtitle = QLabel(
            "Configure the chess engine, Stockfish, battles and syncing."
        )
        subtitle.setWordWrap(True)

        self.tabs = QTabWidget()

        # -------------------------------------------------
        # GENERAL TAB
        # -------------------------------------------------

        general_tab = QWidget()
        general_form = QFormLayout(general_tab)

        self.theme_input = QComboBox()
        self.theme_input.addItem("Dark", "dark")
        self.theme_input.addItem("Light", "light")

        self.confirm_exit_input = QCheckBox(
            "Ask before closing Project Zero"
        )

        general_form.addRow("Application theme:", self.theme_input)
        general_form.addRow(
            "Exit confirmation:",
            self.confirm_exit_input
        )

        self.tabs.addTab(general_tab, "General")

        # -------------------------------------------------
        # ENGINE TAB
        # -------------------------------------------------

        engine_tab = QWidget()
        engine_form = QFormLayout(engine_tab)

        self.search_depth_input = QSpinBox()
        self.search_depth_input.setRange(1, 8)

        self.thinking_time_input = QDoubleSpinBox()
        self.thinking_time_input.setRange(0.1, 120.0)
        self.thinking_time_input.setSingleStep(0.5)
        self.thinking_time_input.setSuffix(" seconds")

        self.use_neural_input = QCheckBox(
            "Use the approved neural network"
        )

        self.neural_weight_input = QDoubleSpinBox()
        self.neural_weight_input.setRange(0.0, 1.0)
        self.neural_weight_input.setSingleStep(0.05)
        self.neural_weight_input.setDecimals(2)

        engine_form.addRow(
            "Maximum search depth:",
            self.search_depth_input
        )
        engine_form.addRow(
            "Thinking time per move:",
            self.thinking_time_input
        )
        engine_form.addRow(
            "Neural network:",
            self.use_neural_input
        )
        engine_form.addRow(
            "Neural evaluation weight:",
            self.neural_weight_input
        )

        self.tabs.addTab(engine_tab, "Chess Engine")

        # -------------------------------------------------
        # STOCKFISH TAB
        # -------------------------------------------------

        stockfish_tab = QWidget()
        stockfish_form = QFormLayout(stockfish_tab)

        self.stockfish_auto_input = QCheckBox(
            "Automatically detect Stockfish"
        )

        self.stockfish_path_input = QLineEdit()
        self.stockfish_path_input.setPlaceholderText(
            "Optional path to Stockfish executable"
        )

        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self.browse_stockfish)

        path_layout = QHBoxLayout()
        path_layout.addWidget(self.stockfish_path_input)
        path_layout.addWidget(browse_button)

        stockfish_form.addRow(
            "Automatic detection:",
            self.stockfish_auto_input
        )
        stockfish_form.addRow(
            "Custom Stockfish path:",
            path_layout
        )

        self.tabs.addTab(stockfish_tab, "Stockfish")

        # -------------------------------------------------
        # ENGINE BATTLE TAB
        # -------------------------------------------------

        battle_tab = QWidget()
        battle_form = QFormLayout(battle_tab)

        self.battle_games_input = QSpinBox()
        self.battle_games_input.setRange(2, 100)
        self.battle_games_input.setSingleStep(2)

        self.battle_depth_input = QSpinBox()
        self.battle_depth_input.setRange(1, 8)

        self.battle_time_input = QDoubleSpinBox()
        self.battle_time_input.setRange(0.1, 120.0)
        self.battle_time_input.setSingleStep(0.1)
        self.battle_time_input.setSuffix(" seconds")

        battle_form.addRow(
            "Maximum battle games:",
            self.battle_games_input
        )
        battle_form.addRow(
            "Battle search depth:",
            self.battle_depth_input
        )
        battle_form.addRow(
            "Thinking time per move:",
            self.battle_time_input
        )

        self.tabs.addTab(battle_tab, "Engine Battle")

        # -------------------------------------------------
        # GITHUB TAB
        # -------------------------------------------------

        github_tab = QWidget()
        github_form = QFormLayout(github_tab)

        self.github_enabled_input = QCheckBox(
            "Enable automatic GitHub game syncing"
        )

        self.github_interval_input = QSpinBox()
        self.github_interval_input.setRange(60, 86400)
        self.github_interval_input.setSingleStep(60)
        self.github_interval_input.setSuffix(" seconds")

        github_form.addRow(
            "GitHub synchronization:",
            self.github_enabled_input
        )
        github_form.addRow(
            "Retry interval:",
            self.github_interval_input
        )

        self.tabs.addTab(github_tab, "GitHub Sync")

        # -------------------------------------------------
        # BUTTONS
        # -------------------------------------------------

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )

        self.buttons.accepted.connect(self.save_and_close)
        self.buttons.rejected.connect(self.reject)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.tabs)
        layout.addWidget(self.buttons)

        self.setStyleSheet("""
            QDialog {
                background-color: #181818;
                color: white;
            }
            QTabWidget::pane {
                border: 1px solid #444;
            }
            QTabBar::tab {
                background: #252525;
                color: white;
                padding: 8px;
            }
            QTabBar::tab:selected {
                background: #779556;
            }
            QLabel {
                color: white;
            }
            QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
                background: #252525;
                color: white;
                border: 1px solid #555;
                padding: 5px;
            }
            QCheckBox {
                color: white;
            }
            QPushButton {
                background: #779556;
                color: white;
                padding: 7px;
                border-radius: 4px;
            }
        """)

    def load_current_settings(self):

        self.theme_input.setCurrentIndex(
            self.theme_input.findData(
                setting_value(
                    self.config, "general", "theme", "dark"
                )
            )
        )

        self.confirm_exit_input.setChecked(
            setting_value(
                self.config, "general", "confirm_exit", True
            )
        )

        self.search_depth_input.setValue(
            setting_value(
                self.config, "engine", "search_depth", 2
            )
        )

        self.thinking_time_input.setValue(
            setting_value(
                self.config,
                "engine",
                "thinking_time_seconds",
                5.0
            )
        )

        self.use_neural_input.setChecked(
            setting_value(
                self.config, "engine", "use_neural", True
            )
        )

        self.neural_weight_input.setValue(
            setting_value(
                self.config,
                "engine",
                "neural_evaluation_weight",
                0.25
            )
        )

        self.stockfish_auto_input.setChecked(
            setting_value(
                self.config, "stockfish", "auto_detect", True
            )
        )

        self.stockfish_path_input.setText(
            setting_value(
                self.config, "stockfish", "path", None
            ) or ""
        )

        self.battle_games_input.setValue(
            setting_value(
                self.config, "battle", "games", 10
            )
        )

        self.battle_depth_input.setValue(
            setting_value(
                self.config, "battle", "search_depth", 2
            )
        )

        self.battle_time_input.setValue(
            setting_value(
                self.config,
                "battle",
                "time_limit_seconds",
                1.0
            )
        )

        self.github_enabled_input.setChecked(
            setting_value(
                self.config, "github", "sync_enabled", True
            )
        )

        self.github_interval_input.setValue(
            setting_value(
                self.config,
                "github",
                "sync_interval_seconds",
                300
            )
        )

    def browse_stockfish(self):

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select Stockfish executable"
        )

        if filename:
            self.stockfish_path_input.setText(filename)

    def save_and_close(self):

        updates = {
            "general": {
                "theme": self.theme_input.currentData(),
                "confirm_exit": self.confirm_exit_input.isChecked()
            },
            "engine": {
                "search_depth": self.search_depth_input.value(),
                "thinking_time_seconds":
                    self.thinking_time_input.value(),
                "use_neural": self.use_neural_input.isChecked(),
                "neural_evaluation_weight":
                    self.neural_weight_input.value()
            },
            "stockfish": {
                "auto_detect": self.stockfish_auto_input.isChecked(),
                "path": (
                    self.stockfish_path_input.text().strip()
                    or None
                )
            },
            "battle": {
                "games": self.battle_games_input.value(),
                "search_depth": self.battle_depth_input.value(),
                "time_limit_seconds":
                    self.battle_time_input.value()
            },
            "github": {
                "sync_enabled": self.github_enabled_input.isChecked(),
                "sync_interval_seconds":
                    self.github_interval_input.value()
            }
        }

        try:
            save_settings(self.config, updates)

        except Exception as error:
            QMessageBox.critical(
                self,
                "Settings Could Not Be Saved",
                f"Project Zero could not save your settings:\n\n{error}"
            )
            return

        self.accept()


# =========================================================
# BACKGROUND AI THINKING
# =========================================================

class AIThinkingWorker(QThread):

    move_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self,
        board,
        thinking_time,
        search_depth,
        use_neural,
        neural_weight
    ):
        super().__init__()

        self.board_snapshot = board.copy(stack=True)
        self.thinking_time = thinking_time
        self.search_depth = search_depth
        self.use_neural = use_neural
        self.neural_weight = neural_weight

        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    def run(self):

        try:
            move = choose_ai_move_time(
                self.board_snapshot,
                self.thinking_time,
                self.stop_event,
                depth=self.search_depth,
                use_neural=self.use_neural,
                neural_weight=self.neural_weight
            )

            if not self.stop_event.is_set():
                self.move_ready.emit(move)

        except Exception as error:
            self.error_occurred.emit(str(error))


# =========================================================
# BACKGROUND ENGINE BATTLE
# =========================================================

class EngineBattleWorker(QThread):

    status_changed = Signal(str)
    stats_changed = Signal(int, int, int, int, int)
    battle_done = Signal(str)
    error_occurred = Signal(str)
    game_saved = Signal(str)

    def __init__(
        self,
        max_games,
        target_wins,
        thinking_time,
        stockfish_path="stockfish",
        search_depth=2,
        use_neural=True,
        neural_weight=0.25
    ):
        super().__init__()

        self.max_games = max_games
        self.target_wins = target_wins
        self.thinking_time = thinking_time
        self.stockfish_path = stockfish_path

        self.search_depth = search_depth
        self.use_neural = use_neural
        self.neural_weight = neural_weight

        self.stop_event = threading.Event()

        self.games = 0
        self.pz_wins = 0
        self.stockfish_wins = 0
        self.draws = 0

    def stop(self):
        self.stop_event.set()

    def run(self):

        engine = None

        try:
            self.status_changed.emit("Connecting to Stockfish...")

            engine = chess.engine.SimpleEngine.popen_uci(
                self.stockfish_path
            )

            self.status_changed.emit(
                "Engine Battle is running in the background."
            )

            while (
                self.games < self.max_games
                and self.pz_wins < self.target_wins
                and not self.stop_event.is_set()
            ):

                board = chess.Board()

                pz_color = (
                    chess.WHITE
                    if self.games % 2 == 0
                    else chess.BLACK
                )

                self.status_changed.emit(
                    f"Playing game {self.games + 1}..."
                )

                while not board.is_game_over(claim_draw=True):

                    if self.stop_event.is_set():
                        break

                    if board.turn == pz_color:

                        move = choose_ai_move_time(
                            board,
                            self.thinking_time,
                            self.stop_event,
                            depth=self.search_depth,
                            use_neural=self.use_neural,
                            neural_weight=self.neural_weight
                        )

                    else:

                        result = engine.play(
                            board,
                            chess.engine.Limit(
                                time=self.thinking_time
                            )
                        )

                        move = result.move

                    if self.stop_event.is_set() or move is None:
                        break

                    board.push(move)

                if self.stop_event.is_set():
                    break

                outcome = board.outcome(claim_draw=True)

                if outcome is None:
                    break

                result = outcome.result()

                if result == "1/2-1/2":
                    self.draws += 1

                elif (
                    result == "1-0"
                    and pz_color == chess.WHITE
                ) or (
                    result == "0-1"
                    and pz_color == chess.BLACK
                ):
                    self.pz_wins += 1

                else:
                    self.stockfish_wins += 1

                self.games += 1

                filename = save_battle_game(
                    board,
                    result,
                    pz_color,
                    outcome.termination.name
                )

                self.game_saved.emit(str(filename))

                self.stats_changed.emit(
                    self.games,
                    self.pz_wins,
                    self.stockfish_wins,
                    self.draws,
                    self.max_games
                )

            if self.stop_event.is_set():
                reason = "Battle manually stopped."

            elif self.pz_wins >= self.target_wins:
                reason = "Project Zero reached its win target."

            elif self.games >= self.max_games:
                reason = "Maximum number of games reached."

            else:
                reason = "Battle finished."

            self.battle_done.emit(reason)

        except Exception as error:

            self.error_occurred.emit(str(error))
            self.battle_done.emit(
                "Battle stopped because of an error."
            )

        finally:

            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    pass


# =========================================================
# CHESSBOARD
# =========================================================

class ChessBoard(QWidget):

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

        square_size = max(
            32,
            min(self.width(), self.height()) // 8
        )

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

            choices = ["Queen", "Rook", "Bishop", "Knight"]

            choice, accepted = QInputDialog.getItem(
                self,
                "Pawn Promotion",
                "Choose your promotion piece:",
                choices,
                0,
                False
            )

            if not accepted:
                self.selected_square = None
                self.update_board()
                return

            promotion_pieces = {
                "Queen": chess.QUEEN,
                "Rook": chess.ROOK,
                "Bishop": chess.BISHOP,
                "Knight": chess.KNIGHT
            }

            move.promotion = promotion_pieces[choice]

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

                border = (
                    "5px solid #245b32"
                    if square in legal_targets and piece
                    else "none"
                )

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


# =========================================================
# BOARD RESIZING
# =========================================================

class BoardArea(QWidget):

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


# =========================================================
# GAME REPLAY
# =========================================================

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

        replay_board = self.states[0]

        for move in self.game.mainline_moves():

            number = replay_board.fullmove_number
            notation = replay_board.san(move)

            label = (
                f"{number}. {notation}"
                if replay_board.turn == chess.WHITE
                else f"{number}... {notation}"
            )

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

        self.setStyleSheet("""
            QDialog {
                background-color: #181818;
                color: white;
            }
            QListWidget {
                background: #252525;
                color: white;
                border: 1px solid #444;
            }
        """)

    def show_move(self, row):

        self.current_index = 0 if row < 0 else row + 1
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

            self.move_list.blockSignals(True)
            self.move_list.setCurrentRow(
                self.current_index - 1
            )
            self.move_list.blockSignals(False)

            self.update_replay()

    def next_move(self):

        if self.current_index < len(self.states) - 1:

            self.current_index += 1

            self.move_list.blockSignals(True)
            self.move_list.setCurrentRow(
                self.current_index - 1
            )
            self.move_list.blockSignals(False)

            self.update_replay()


# =========================================================
# GAME HISTORY
# =========================================================

class GameHistoryDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Project Zero - Game History")
        self.resize(760, 540)

        self.game_manager = GameManager()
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
        self.game_list.currentRowChanged.connect(
            self.show_game_details
        )

        self.details = QLabel(
            "Select a game to see its details."
        )
        self.details.setWordWrap(True)

        self.moves = QListWidget()

        import_button = QPushButton("Import PGN")
        import_button.clicked.connect(self.import_pgn)

        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.load_games)

        replay = QPushButton("Replay Selected Game")
        replay.clicked.connect(self.replay_game)

        close = QPushButton("Close")
        close.clicked.connect(self.close)

        left.addWidget(title)
        left.addWidget(self.game_list)
        left.addWidget(import_button)
        left.addWidget(refresh_button)

        right.addWidget(self.details)
        right.addWidget(self.moves)
        right.addWidget(replay)
        right.addWidget(close)

        layout.addLayout(left, 1)
        layout.addLayout(right, 2)

        self.setStyleSheet("""
            QDialog {
                background-color: #181818;
                color: white;
            }
            QListWidget {
                background: #252525;
                color: white;
                border: 1px solid #444;
                font-size: 14px;
            }
            QLabel {
                color: white;
            }
            QPushButton {
                background-color: #779556;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 7px;
            }
            QPushButton:hover {
                background-color: #8eaa6c;
            }
        """)

    def load_games(self):

        previous_row = self.game_list.currentRow()

        self.games = []
        self.game_list.clear()
        self.moves.clear()
        self.details.setText("Select a game to see its details.")

        try:
            game_information = self.game_manager.list_games()
        except Exception as error:
            self.game_list.addItem("Could not load saved games.")
            self.details.setText(f"Game history error: {error}")
            return

        for information in game_information:

            try:
                game_path = Path(information["path"])
                game = self.game_manager.load_game(
                    game_path,
                    game_index=information.get("game_index", 0)
                )

                if game is None:
                    continue

                self.games.append({
                    "information": information,
                    "path": game_path,
                    "game": game
                })

                category = information.get(
                    "category",
                    game_path.parent.name
                )
                result = information.get(
                    "result",
                    game.headers.get("Result", "*")
                )
                date = information.get("date", "Unknown date")

                self.game_list.addItem(
                    f"{category} | {game_path.stem} | {result} | {date}"
                )

            except (OSError, ValueError, KeyError, TypeError):
                continue

        if not self.games:
            self.game_list.addItem("No saved games yet.")
        else:
            self.game_list.setCurrentRow(
                min(max(previous_row, 0), len(self.games) - 1)
            )

    def import_pgn(self):

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import PGN File",
            "",
            "PGN files (*.pgn);;All files (*)"
        )

        if not filename:
            return

        try:
            imported_paths = self.game_manager.import_pgn(filename)

        except Exception as error:
            QMessageBox.critical(
                self,
                "PGN Import Failed",
                f"Project Zero could not import this PGN file:\n\n{error}"
            )
            return

        self.load_games()

        QMessageBox.information(
            self,
            "PGN Import Complete",
            f"Successfully imported {len(imported_paths)} game(s)."
        )

    def show_game_details(self, row):

        self.moves.clear()

        if row < 0 or row >= len(self.games):
            self.details.setText("Select a saved game.")
            return

        record = self.games[row]
        path = record["path"]
        game = record["game"]
        information = record["information"]

        self.details.setText(
            f"File: {path.name}\n"
            f"Category: {information.get('category', path.parent.name)}\n"
            f"Event: {game.headers.get('Event', 'Unknown')}\n"
            f"White: {game.headers.get('White', 'Unknown')}\n"
            f"Black: {game.headers.get('Black', 'Unknown')}\n"
            f"Result: {game.headers.get('Result', '*')}\n"
            f"Moves: {information.get('move_count', 0)}"
        )

        board = game.board()

        for move in game.mainline_moves():

            number = board.fullmove_number
            notation = board.san(move)

            label = (
                f"{number}. {notation}"
                if board.turn == chess.WHITE
                else f"{number}... {notation}"
            )

            self.moves.addItem(label)
            board.push(move)

    def replay_game(self):

        row = self.game_list.currentRow()

        if row < 0 or row >= len(self.games):
            return

        game = self.games[row]["game"]

        window = ReplayWindow(game, self)
        window.exec()


# =========================================================
# MAIN PROJECT ZERO WINDOW
# =========================================================

class ProjectZero(QMainWindow):

    def __init__(self):
        super().__init__()

        self.config = get_config_manager()

        self.setWindowTitle("Project Zero")
        self.resize(1200, 850)
        self.setMinimumSize(950, 700)

        self.board = chess.Board()
        self.game_saved = False

        self.battle_worker = None
        self.ai_worker = None
        self.sync_service = None

        self.create_interface()
        self.apply_theme()

        self.start_sync_service()
        self.update_neural_status()

        self.sync_timer = QTimer(self)
        self.sync_timer.timeout.connect(
            self.update_sync_status
        )
        self.sync_timer.start(1000)

        self.update_sync_status()

    # -----------------------------------------------------
    # SETTINGS
    # -----------------------------------------------------

    def open_settings(self):

        if (
            self.ai_worker is not None
            or (
                self.battle_worker is not None
                and self.battle_worker.isRunning()
            )
        ):
            QMessageBox.information(
                self,
                "Settings Unavailable",
                "Please finish or stop the current AI operation "
                "before changing settings."
            )
            return

        dialog = SettingsDialog(self.config, self)

        if dialog.exec() == QDialog.DialogCode.Accepted:

            self.apply_theme()
            self.update_neural_status()

            self.start_sync_service()
            self.update_sync_status()

            games = setting_value(
                self.config, "battle", "games", 10
            )

            self.max_games_input.setValue(games)

            self.target_wins_input.setValue(
                max(1, games // 5)
            )

            self.thinking_time_input.setCurrentIndex(
                self.thinking_time_input.findData(
                    setting_value(
                        self.config,
                        "battle",
                        "time_limit_seconds",
                        1.0
                    )
                )
            )

            self.status.setText("Settings saved.")

    def apply_theme(self):

        theme = setting_value(
            self.config, "general", "theme", "dark"
        )

        if theme == "light":

            self.centralWidget().setStyleSheet("""
                QWidget {
                    background-color: #eeeeee;
                    color: #202020;
                }
                QGroupBox {
                    color: #202020;
                    font-weight: bold;
                    border: 1px solid #bbbbbb;
                    border-radius: 5px;
                    margin-top: 8px;
                    padding-top: 8px;
                }
                QSpinBox, QComboBox, QDoubleSpinBox {
                    background: white;
                    color: #202020;
                    border: 1px solid #bbbbbb;
                    padding: 5px;
                }
                QListWidget {
                    background: white;
                    color: #202020;
                    border: 1px solid #bbbbbb;
                }
                QProgressBar {
                    background: white;
                    color: #202020;
                    border: 1px solid #bbbbbb;
                    text-align: center;
                }
                QProgressBar::chunk {
                    background-color: #779556;
                }
            """)

            self.status.setStyleSheet("color: #202020;")
            self.battle_stats.setStyleSheet("color: #202020;")

        else:

            self.centralWidget().setStyleSheet("""
                QWidget {
                    background-color: #181818;
                    color: white;
                }
                QGroupBox {
                    color: white;
                    font-weight: bold;
                    border: 1px solid #444;
                    border-radius: 5px;
                    margin-top: 8px;
                    padding-top: 8px;
                }
                QSpinBox, QComboBox, QDoubleSpinBox {
                    background: #252525;
                    color: white;
                    border: 1px solid #555;
                    padding: 5px;
                }
                QProgressBar {
                    background: #252525;
                    color: white;
                    border: 1px solid #444;
                    text-align: center;
                }
                QProgressBar::chunk {
                    background-color: #779556;
                }
            """)

            self.status.setStyleSheet(
                "color: white; font-size: 16px;"
            )
            self.battle_stats.setStyleSheet(
                "color: white; font-size: 12px;"
            )

    # -----------------------------------------------------
    # GITHUB SYNC SERVICE
    # -----------------------------------------------------

    def start_sync_service(self):

        if self.sync_service is not None:

            self.sync_service.stop()
            self.sync_service = None

        enabled = setting_value(
            self.config, "github", "sync_enabled", True
        )

        if not enabled:
            print("Project Zero: GitHub syncing disabled in settings.")
            return

        interval = setting_value(
            self.config,
            "github",
            "sync_interval_seconds",
            300
        )

        try:

            self.sync_service = SyncService(
                retry_interval=interval
            )

            self.sync_service.start()

            print(
                "Project Zero: GitHub sync service started."
            )

        except Exception as error:

            self.sync_service = None

            print(
                "Project Zero: GitHub sync could not start:",
                error
            )

    def request_github_sync(self):

        if self.sync_service is not None:
            self.sync_service.trigger()

    def sync_now(self):

        if self.sync_service is None:

            self.sync_status.setText(
                "GitHub Sync: Disabled"
            )

            return

        self.sync_service.trigger()

        self.sync_status.setText(
            "GitHub Sync: Sync requested..."
        )

        self.sync_button.setEnabled(False)

        self.update_sync_status()

    def update_sync_status(self):

        if not hasattr(self, "sync_status"):
            return

        if self.sync_service is None:

            enabled = setting_value(
                self.config, "github", "sync_enabled", True
            )

            if enabled:
                message = "Service unavailable"
                details = "The sync service could not start."
            else:
                message = "Disabled in settings"
                details = (
                    "Local chess games still work. "
                    "Enable GitHub syncing in Settings to use it."
                )

            self.sync_status.setText(
                f"GitHub Sync: {message}"
            )

            self.sync_last_sync.setText(
                "Last successful sync: Unknown"
            )

            self.sync_details.setText(details)
            self.sync_button.setEnabled(enabled)

            return

        try:
            information = self.sync_service.get_status()

        except Exception as error:

            self.sync_status.setText(
                "GitHub Sync: Status unavailable"
            )

            self.sync_details.setText(str(error))
            self.sync_button.setEnabled(False)

            return

        status = information.get("status", "unknown")
        last_sync = information.get("last_sync")
        last_error = information.get("last_error")

        status_names = {
            "stopped": "Stopped",
            "starting": "Starting",
            "disabled": "Disabled — No GitHub credentials",
            "syncing": "Syncing...",
            "successful": "Connected — Sync successful",
            "failed": "Sync failed"
        }

        display_status = status_names.get(
            status,
            status.replace("_", " ").title()
        )

        self.sync_status.setText(
            f"GitHub Sync: {display_status}"
        )

        if last_sync:

            self.sync_last_sync.setText(
                f"Last successful sync: {last_sync}"
            )

        else:

            self.sync_last_sync.setText(
                "Last successful sync: Not yet"
            )

        if status == "failed" and last_error:

            self.sync_details.setText(
                f"Error: {last_error}"
            )

            self.sync_details.setToolTip(last_error)

        elif status == "disabled":

            self.sync_details.setText(
                "Local chess games still work. "
                "Configure GitHub credentials to enable syncing."
            )

        elif status == "syncing":

            self.sync_details.setText(
                "Uploading and downloading saved games..."
            )

        elif status == "successful":

            self.sync_details.setText(
                "Your GitHub game synchronization is working."
            )

        elif status == "starting":

            self.sync_details.setText(
                "Starting the synchronization service..."
            )

        else:

            self.sync_details.setText(
                "GitHub synchronization is waiting."
            )

        self.sync_button.setEnabled(
            status not in ("syncing", "starting")
        )

    # -----------------------------------------------------
    # NEURAL NETWORK STATUS
    # -----------------------------------------------------

    def update_neural_status(self):

        enabled = setting_value(
            self.config, "engine", "use_neural", True
        )

        if not enabled:

            self.neural_status.setText(
                "Neural Network: Disabled in settings\n"
                "Using traditional chess evaluation."
            )

            return

        neural_engine = get_neural_engine()

        if neural_engine is None:

            self.neural_status.setText(
                "Neural Network: Not available\n"
                "Using traditional chess evaluation."
            )

            return

        self.neural_status.setText(
            "Neural Network: Loaded\n"
            "An approved model is available."
        )

    # -----------------------------------------------------
    # INTERFACE
    # -----------------------------------------------------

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
        side.setSpacing(10)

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

        self.neural_status = QLabel(
            "Neural Network: Checking..."
        )
        self.neural_status.setWordWrap(True)

        self.neural_status.setStyleSheet("""
            QLabel {
                color: #9fc47e;
                background-color: #252525;
                border: 1px solid #444444;
                border-radius: 5px;
                padding: 8px;
                font-size: 12px;
            }
        """)

        # GitHub panel.
        sync_group = QGroupBox("GITHUB SYNC")
        sync_layout = QVBoxLayout(sync_group)

        self.sync_status = QLabel(
            "GitHub Sync: Checking..."
        )
        self.sync_status.setWordWrap(True)

        self.sync_last_sync = QLabel(
            "Last successful sync: Checking..."
        )
        self.sync_last_sync.setWordWrap(True)

        self.sync_details = QLabel(
            "Checking synchronization service..."
        )
        self.sync_details.setWordWrap(True)

        self.sync_status.setStyleSheet(
            "color: #9fc47e; font-weight: bold;"
        )

        self.sync_last_sync.setStyleSheet(
            "color: #aaaaaa; font-size: 11px;"
        )

        self.sync_details.setStyleSheet(
            "color: #aaaaaa; font-size: 11px;"
        )

        self.sync_button = QPushButton("Sync Now")
        self.sync_button.clicked.connect(self.sync_now)
        self.style_button(self.sync_button)

        sync_layout.addWidget(self.sync_status)
        sync_layout.addWidget(self.sync_last_sync)
        sync_layout.addWidget(self.sync_details)
        sync_layout.addWidget(self.sync_button)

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

        self.new_game_button = QPushButton("New Game")
        self.new_game_button.clicked.connect(self.new_game)

        game_history = QPushButton("Game History")
        game_history.clicked.connect(self.open_game_history)

        self.undo_button = QPushButton("Undo Move")
        self.undo_button.clicked.connect(self.undo_move)

        self.settings_button = QPushButton("Settings")
        self.settings_button.clicked.connect(self.open_settings)

        for button in (
            self.new_game_button,
            game_history,
            self.undo_button,
            self.settings_button
        ):

            self.style_button(button)
            side.addWidget(button)

        side.insertWidget(0, title)
        side.insertWidget(1, tagline)
        side.insertWidget(2, self.neural_status)
        side.insertWidget(3, sync_group)
        side.insertWidget(4, self.status)
        side.insertWidget(5, history_title)
        side.insertWidget(6, self.history)

        # Engine Battle section.
        battle_group = QGroupBox("ENGINE BATTLE")
        battle_layout = QVBoxLayout(battle_group)

        self.battle_status = QLabel("Ready to battle.")
        self.battle_status.setWordWrap(True)
        battle_layout.addWidget(self.battle_status)

        battle_layout.addWidget(QLabel("Maximum games:"))

        self.max_games_input = QSpinBox()
        self.max_games_input.setRange(2, 100)
        self.max_games_input.setSingleStep(2)
        self.max_games_input.setValue(
            setting_value(
                self.config, "battle", "games", 10
            )
        )
        battle_layout.addWidget(self.max_games_input)

        battle_layout.addWidget(
            QLabel("Project Zero win target:")
        )

        self.target_wins_input = QSpinBox()
        self.target_wins_input.setRange(1, 100)
        self.target_wins_input.setValue(
            max(
                1,
                setting_value(
                    self.config, "battle", "games", 10
                ) // 5
            )
        )
        battle_layout.addWidget(self.target_wins_input)

        battle_layout.addWidget(
            QLabel("Thinking time per move:")
        )

        self.thinking_time_input = QComboBox()

        configured_time = setting_value(
            self.config,
            "battle",
            "time_limit_seconds",
            1.0
        )

        time_values = [0.1, 0.25, 0.5, 1.0, 2.0]

        if configured_time not in time_values:
            time_values.append(configured_time)

        for value in sorted(time_values):

            self.thinking_time_input.addItem(
                f"{value:g} seconds",
                value
            )

        self.thinking_time_input.setCurrentIndex(
            self.thinking_time_input.findData(configured_time)
        )

        battle_layout.addWidget(self.thinking_time_input)

        self.battle_progress = QProgressBar()
        self.battle_progress.setRange(0, 100)
        self.battle_progress.setValue(0)
        battle_layout.addWidget(self.battle_progress)

        self.battle_stats = QLabel(
            "Games: 0 | PZ wins: 0\n"
            "Stockfish wins: 0 | Draws: 0"
        )
        self.battle_stats.setStyleSheet(
            "color: white; font-size: 12px;"
        )
        battle_layout.addWidget(self.battle_stats)

        self.start_battle_button = QPushButton(
            "Start Engine Battle"
        )
        self.start_battle_button.clicked.connect(
            self.start_battle
        )
        self.style_button(self.start_battle_button)
        battle_layout.addWidget(self.start_battle_button)

        self.stop_battle_button = QPushButton("Stop Battle")
        self.stop_battle_button.clicked.connect(self.stop_battle)
        self.style_button(self.stop_battle_button)
        self.stop_battle_button.setEnabled(False)
        battle_layout.addWidget(self.stop_battle_button)

        side.addWidget(battle_group)
        main.addLayout(side, 1)

    def style_button(self, button):

        button.setMinimumHeight(38)

        button.setStyleSheet("""
            QPushButton {
                background-color: #779556;
                color: white;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #8eaa6c;
            }
            QPushButton:disabled {
                background-color: #444444;
                color: #aaaaaa;
            }
        """)

    # -----------------------------------------------------
    # NORMAL CHESS GAME
    # -----------------------------------------------------

    def human_move(self, move):

        if self.ai_worker is not None:
            return

        if self.board.turn != chess.WHITE:
            return

        if self.board.is_game_over(claim_draw=True):
            return

        if move not in self.board.legal_moves:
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

        if self.ai_worker is not None:
            return

        if self.board.is_game_over(claim_draw=True):
            self.finish_game()
            return

        self.status.setText("Project Zero is thinking...")

        self.chess_board.interactive = False
        self.new_game_button.setEnabled(False)
        self.undo_button.setEnabled(False)
        self.settings_button.setEnabled(False)

        self.ai_worker = AIThinkingWorker(
            self.board,
            setting_value(
                self.config,
                "engine",
                "thinking_time_seconds",
                5.0
            ),
            setting_value(
                self.config,
                "engine",
                "search_depth",
                2
            ),
            setting_value(
                self.config,
                "engine",
                "use_neural",
                True
            ),
            setting_value(
                self.config,
                "engine",
                "neural_evaluation_weight",
                0.25
            )
        )

        self.ai_worker.move_ready.connect(
            self.ai_move_ready
        )

        self.ai_worker.error_occurred.connect(
            self.ai_move_error
        )

        self.ai_worker.finished.connect(
            self.ai_worker_finished
        )

        self.ai_worker.start()

    def ai_move_ready(self, ai_move):

        if ai_move is None:

            if self.board.is_game_over(claim_draw=True):
                self.finish_game()
            else:
                self.status.setText(
                    "Project Zero could not find a move."
                )

            return

        if ai_move not in self.board.legal_moves:

            self.status.setText(
                "Project Zero returned an invalid move."
            )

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

    def ai_move_error(self, message):

        self.status.setText(
            f"AI thinking error: {message}"
        )

        print("Project Zero AI error:", message)

    def ai_worker_finished(self):

        self.ai_worker = None

        can_play = (
            self.board.turn == chess.WHITE
            and not self.board.is_game_over(claim_draw=True)
        )

        self.chess_board.interactive = can_play
        self.new_game_button.setEnabled(True)
        self.undo_button.setEnabled(True)
        self.settings_button.setEnabled(True)

        self.refresh_board()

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
            self.request_github_sync()

    def new_game(self):

        if self.ai_worker is not None:
            return

        self.board.reset()
        self.history.clear()
        self.game_saved = False

        self.chess_board.interactive = True

        self.status.setText("Your move — White")

        self.refresh_board()
        self.update_neural_status()

    def undo_move(self):

        if self.ai_worker is not None:
            return

        if not self.board.move_stack:
            return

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

            label = (
                f"{number}. {san}"
                if replay.turn == chess.WHITE
                else f"{number}... {san}"
            )

            self.history.addItem(label)
            replay.push(move)

        self.game_saved = False
        self.status.setText("Your move — White")
        self.chess_board.interactive = True

        self.refresh_board()

    def open_game_history(self):

        dialog = GameHistoryDialog(self)
        dialog.exec()

    # -----------------------------------------------------
    # STOCKFISH PATH
    # -----------------------------------------------------

    def resolve_stockfish_path(self):

        custom_path = setting_value(
            self.config,
            "stockfish",
            "path",
            None
        )

        auto_detect = setting_value(
            self.config,
            "stockfish",
            "auto_detect",
            True
        )

        if custom_path:

            custom_file = Path(custom_path).expanduser()

            if custom_file.is_file():
                return str(custom_file)

            if not auto_detect:
                return None

        if auto_detect:
            return get_stockfish_path()

        return None

    # -----------------------------------------------------
    # ENGINE BATTLE CONTROLS
    # -----------------------------------------------------

    def start_battle(self):

        if (
            self.battle_worker is not None
            and self.battle_worker.isRunning()
        ):
            return

        stockfish_path = self.resolve_stockfish_path()

        if stockfish_path is None:

            self.battle_status.setText(
                "Stockfish was not found."
            )

            QMessageBox.warning(
                self,
                "Stockfish Not Found",
                "Project Zero could not find Stockfish.\n\n"
                "Install Stockfish or configure its location "
                "in Settings before starting an Engine Battle."
            )

            return

        max_games = self.max_games_input.value()
        target_wins = min(
            self.target_wins_input.value(),
            max_games
        )

        thinking_time = self.thinking_time_input.currentData()

        search_depth = setting_value(
            self.config, "battle", "search_depth", 2
        )

        use_neural = setting_value(
            self.config, "engine", "use_neural", True
        )

        neural_weight = setting_value(
            self.config,
            "engine",
            "neural_evaluation_weight",
            0.25
        )

        self.battle_progress.setMaximum(max_games)
        self.battle_progress.setValue(0)

        self.battle_stats.setText(
            "Games: 0 | PZ wins: 0\n"
            "Stockfish wins: 0 | Draws: 0"
        )

        self.battle_status.setText(
            f"Stockfish found: {stockfish_path}"
        )

        self.start_battle_button.setEnabled(False)
        self.stop_battle_button.setEnabled(True)

        self.max_games_input.setEnabled(False)
        self.target_wins_input.setEnabled(False)
        self.thinking_time_input.setEnabled(False)
        self.settings_button.setEnabled(False)

        self.battle_worker = EngineBattleWorker(
            max_games,
            target_wins,
            thinking_time,
            stockfish_path,
            search_depth,
            use_neural,
            neural_weight
        )

        self.battle_worker.status_changed.connect(
            self.update_battle_status
        )

        self.battle_worker.stats_changed.connect(
            self.update_battle_stats
        )

        self.battle_worker.battle_done.connect(
            self.battle_finished
        )

        self.battle_worker.error_occurred.connect(
            self.battle_error
        )

        self.battle_worker.game_saved.connect(
            lambda filename: self.request_github_sync()
        )

        self.battle_worker.start()

    def stop_battle(self):

        if (
            self.battle_worker is not None
            and self.battle_worker.isRunning()
        ):

            self.battle_status.setText(
                "Stopping battle safely..."
            )

            self.stop_battle_button.setEnabled(False)
            self.battle_worker.stop()

    def update_battle_status(self, message):
        self.battle_status.setText(message)

    def update_battle_stats(
        self,
        games,
        pz_wins,
        stockfish_wins,
        draws,
        max_games
    ):

        self.battle_progress.setMaximum(max_games)
        self.battle_progress.setValue(games)

        win_percentage = (
            (pz_wins / games) * 100
            if games else 0
        )

        self.battle_stats.setText(
            f"Games: {games} / {max_games}\n"
            f"Project Zero wins: {pz_wins}\n"
            f"Stockfish wins: {stockfish_wins}\n"
            f"Draws: {draws}\n"
            f"PZ win rate: {win_percentage:.1f}%"
        )

    def battle_error(self, message):

        self.battle_status.setText(
            f"Engine Battle error: {message}"
        )

    def battle_finished(self, reason):

        self.battle_status.setText(reason)

        self.start_battle_button.setEnabled(True)
        self.stop_battle_button.setEnabled(False)

        self.max_games_input.setEnabled(True)
        self.target_wins_input.setEnabled(True)
        self.thinking_time_input.setEnabled(True)
        self.settings_button.setEnabled(True)

        if self.battle_worker is not None:
            self.battle_worker.wait()

    # -----------------------------------------------------
    # SAFE SHUTDOWN
    # -----------------------------------------------------

    def closeEvent(self, event):

        confirm_exit = setting_value(
            self.config,
            "general",
            "confirm_exit",
            True
        )

        if confirm_exit:

            answer = QMessageBox.question(
                self,
                "Exit Project Zero",
                "Are you sure you want to close Project Zero?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if hasattr(self, "sync_timer"):
            self.sync_timer.stop()

        if self.ai_worker is not None:

            self.ai_worker.stop()
            self.ai_worker.wait()

        if (
            self.battle_worker is not None
            and self.battle_worker.isRunning()
        ):

            self.battle_worker.stop()
            self.battle_worker.wait()

        if self.sync_service is not None:
            self.sync_service.stop()

        event.accept()


# =========================================================
# START PROJECT ZERO
# =========================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = ProjectZero()
    window.show()

    sys.exit(app.exec())
