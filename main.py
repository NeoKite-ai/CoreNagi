import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QMessageBox

import storage
import theme_manager
from ui import LocalLlmAppUI

logger = logging.getLogger("main")


def setup_logging():
    """app_data/logs/app.log にローテーション付きでログを出力する（コンソールにも出す）"""
    os.makedirs(storage.LOGS_DIR, exist_ok=True)
    file_handler = RotatingFileHandler(
        os.path.join(storage.LOGS_DIR, "app.log"),
        maxBytes=1_000_000, backupCount=3, encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[file_handler, logging.StreamHandler()],
    )


def global_exception_hook(exctype, value, tb):
    """メインスレッドで未処理の例外が発生した場合にプログラムが黙って落ちないようダイアログを出力"""
    if issubclass(exctype, KeyboardInterrupt):
        sys.__excepthook__(exctype, value, tb)
        return

    err_msg = "".join(traceback.format_exception(exctype, value, tb))
    logger.error("未捕捉の例外:\n%s", err_msg)

    if QApplication.instance() is None:
        return  # QApplication 生成前の例外はログのみ（ダイアログを出せない）

    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Icon.Critical)
    msg_box.setWindowTitle("予期しないエラー")
    msg_box.setText("アプリケーションでエラーが発生しました。")
    msg_box.setDetailedText(err_msg)
    msg_box.exec()


def main():
    """アプリケーションのエントリーポイント"""
    # ディレクトリおよび設定ストレージの初期化（ログ出力先もここで作られる）
    storage.setup_storage()
    setup_logging()
    sys.excepthook = global_exception_hook

    theme_manager.set_mode(storage.load_settings().get("ui_theme", theme_manager.DEFAULT_THEME))   # 表示テーマ（既定はダーク=従来の見た目）
    app = QApplication(sys.argv)
    theme_manager.install()   # 色の変換フック（ダークのときは何も変えない）

    # フォント設定
    font = QFont("Segoe UI Emoji", 10)
    font.insertSubstitutions("Segoe UI Emoji", ["Meiryo", "Yu Gothic UI", "Hiragino Sans"])
    app.setFont(font)

    # スクロールバーのカスタムスタイル
    app.setStyleSheet("""
        QScrollBar:vertical { border: none; background: transparent; width: 10px; margin: 2px; }
        QScrollBar::handle:vertical { background: #3a3c47; border-radius: 3px; min-height: 28px; }
        QScrollBar::handle:vertical:hover { background: #5a5d6e; }
        QScrollBar:horizontal { border: none; background: transparent; height: 10px; margin: 2px; }
        QScrollBar::handle:horizontal { background: #3a3c47; border-radius: 3px; min-width: 28px; }
        QScrollBar::handle:horizontal:hover { background: #5a5d6e; }
        QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; background: none; }
        QScrollBar::add-page, QScrollBar::sub-page { background: none; }
        QToolTip {
            background-color: #2a2b33; color: #e3e4e9; border: 1px solid #3d404c;
            padding: 6px 8px; font-size: 12px;
        }
        QMessageBox, QInputDialog, QDialog { background-color: #121317; }
        QMessageBox QLabel, QInputDialog QLabel { color: #e3e4e9; }
        QMessageBox QTextEdit { background-color: #0e0f12; color: #e3e4e9; border: 1px solid #363842; }
        QInputDialog QLineEdit {
            background-color: #25262d; color: #e3e4e9; border: 1px solid #363842;
            border-radius: 8px; padding: 5px 8px;
        }
        QMessageBox QPushButton, QInputDialog QPushButton, QDialog QPushButton {
            background-color: #25262d; color: #e3e4e9; border: 1px solid #363842;
            border-radius: 8px; padding: 6px 18px; min-width: 64px;
        }
        QMessageBox QPushButton:hover, QInputDialog QPushButton:hover, QDialog QPushButton:hover {
            background-color: #2d2f38; border-color: #4b4e5e;
        }
    """)

    window = LocalLlmAppUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()