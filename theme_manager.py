"""表示テーマ（ライト / ダーク）の切り替え（GUI 部品のみ）

- 各ファイルに書かれている色は「ダーク」を基準にしている（今の UI）。ライトのときだけ、Qt へ渡す直前に色を置き換える
  （setStyleSheet / QLabel のリッチテキスト / QTextEdit.setHtml / QColor の直指定）
- 元の文字列は各部品に保持するので、切り替え時に restyle_all() で全部品へ再適用できる
- PDF の書き出し（chat_export）は QTextDocument を使い、ここのパッチの対象外 → テーマに関係なく常にライト
- install() を呼ぶまでは何もしない（テスト・単体利用では従来どおりダーク）
"""
import re
from typing import Dict

import future_palette

THEMES = ("dark", "future")
DEFAULT_THEME = "dark"
_mode = "dark"
_installed = False

# ダークの色 → ライトの色
LIGHT: Dict[str, str] = {
    # 背景・面
    "#1c1d22": "#f4f5f9", "#121317": "#e9ebf2", "#25262d": "#ffffff", "#212228": "#ffffff", "#08080b": "#eef0f6",
    "#101117": "#e3e6ef", "#0e0f12": "#f1f2f7", "#17181d": "#f6f7fb", "#14151a": "#f4f5f9", "#1f2026": "#eef0f5",
    "#1d1e23": "#e9ebf2", "#2d2f38": "#e4e6ee", "#262830": "#e8eaf1", "#23242c": "#e6e8f0", "#202127": "#dfe2eb",
    "#23252e": "#e6e8f0", "#2c2e39": "#dadde8", "#262a5e": "#dfe3ff", "#20245a": "#dfe3ff", "#1b1c23": "#e6e8f0",
    "#0a0b0d": "#fafafc", "#16181d": "#e6e8f0", "#1a1b21": "#eef0f5", "#3e2328": "#ffe3e5", "#2d2a1a": "#fff3d6",
    "#12261a": "#dff5e6", "#2a2b33": "#ffffff", "#383a45": "#d6d9e4", 
    # 枠線
    "#363842": "#d0d3de", "#24262d": "#d9dce6", "#30323c": "#cfd2dc", "#2a2c35": "#d4d7e1", "#1c1d24": "#d7dae4",
    "#2c2e38": "#c8ccd8", "#272932": "#d4d7e1", "#32343d": "#d4d7e1", "#2f313a": "#cfd2dc", "#1f2128": "#d4d7e1",
    "#3a3a44": "#d0d3de", "#3d404c": "#c9ccd6", "#3a3c47": "#c9ccd6", "#3a3d49": "#c4c8d4", "#4b4e5e": "#b8bccb",
    "#3d44ad": "#8a92f2", "#343a78": "#c4c8e8", "#dcdfe8": "#aab0c0", "#4a4d5c": "#b8bccb",
    # 文字
    "#e3e4e9": "#1f2230", "#ffffff": "#111111", "#f0f0f4": "#111111", "#f2f3f7": "#1f2230", "#e8e8ee": "#1f2230",
    "#d7d9e0": "#1f2230", "#c4c6d0": "#3d4052", "#c4c4cc": "#3d4052", "#b3b5c0": "#444455", "#b9bbc6": "#555a6e",
    "#9a9ca8": "#5f6377", "#80828f": "#6b6f82", "#7d819c": "#666a80", "#7d8090": "#777a8c", "#6b6e80": "#8a8da0",
    "#6c7086": "#777777", "#5a5c68": "#a5a8b8", "#5a5d6e": "#b0b4c4", "#b4b4be": "#6b6f82",
    # 強調・状態色
    "#ff7b80": "#c0392b", "#4ade80": "#1f8f4a", "#e8b84a": "#b9770e", "#ffcc00": "#b9770e", "#ed4245": "#c0392b",
    "#9aa0ff": "#4b52d8", "#8bd5ca": "#0a7a6c", "#a6da95": "#2a7a2a", "#c6a0f6": "#7a3fc4", "#fab387": "#c05a10",
    "#8aadf4": "#2a5db0", "#f5a97f": "#c05a10", "#7aa2ff": "#2a5db0",
}
_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
_BLOCK = re.compile(r"\{[^{}]*\}")
# 背景が青・赤の塗りつぶし（ボタン・選択範囲）の中の白文字は、ライトでも白のままにする
_FILLED = re.compile(r"background(?:-color)?\s*:\s*(?:qlineargradient|#(?:5b63f0|4b52d8|6870ff|7c84ff|3d44ad|5a7bff|3d4fe6|2c3282|e5484d|cf3d42|4a52d6))", re.I)


def mode() -> str:
    return _mode


def is_light() -> bool:
    return _mode == "light"


def is_future() -> bool:
    return _mode == "future"


def neon_for(key: str):
    """近未来テーマの、項目ごとのネオンの色（他のテーマでは None）"""
    return future_palette.NEON_SECTION.get(key) if _mode == "future" else None


def text(value):
    """近未来テーマでは絵文字を除く（他のテーマでは、そのまま）"""
    return future_palette.emoji_out(value) if _mode == "future" and isinstance(value, str) else value


def set_mode(value: str) -> None:
    global _mode  # pylint: disable=global-statement
    _mode = value if value in THEMES else DEFAULT_THEME


def conv_color(color: str) -> str:
    """単独の色（QColor 用）"""
    if _mode == "future":
        return future_palette.solid(color)
    return LIGHT.get(str(color).lower(), color) if _mode == "light" else color


def qcolor(color: str):
    from PyQt6.QtGui import QColor  # pylint: disable=import-outside-toplevel
    return QColor(conv_color(color))


def _swap(block: str) -> str:
    keep_white = bool(_FILLED.search(block))

    def one(m: "re.Match") -> str:
        c = m.group(0).lower()
        if c == "#ffffff" and keep_white:
            return m.group(0)
        return LIGHT.get(c, m.group(0))
    return _HEX.sub(one, block)


def convert(text: str) -> str:
    """スタイルシート・HTML の中の色を、ライト用に置き換える（ダークなら何もしない）"""
    if _mode == "future":
        return future_palette.convert(text)
    if _mode != "light" or not isinstance(text, str) or "#" not in text:
        return text
    if 'style="' in text or text.lstrip().startswith("<") or "{" not in text:
        return _swap(text)
    return _BLOCK.sub(lambda m: _swap(m.group(0)), text)


def install() -> None:
    """Qt の色の入口にフックを付ける（QApplication の作成後・画面の作成前に 1 回だけ）"""
    global _installed  # pylint: disable=global-statement
    if _installed:
        return
    _installed = True
    from PyQt6.QtWidgets import QAbstractButton, QApplication, QComboBox, QLabel, QMenu, QTextEdit, QWidget  # pylint: disable=import-outside-toplevel

    orig_widget, orig_app = QWidget.setStyleSheet, QApplication.setStyleSheet
    orig_label, orig_html = QLabel.setText, QTextEdit.setHtml

    def widget_style(self, text):
        self._aix_orig = text
        orig_widget(self, convert(text))

    def app_style(self, text):
        QApplication._aix_orig_app = text
        orig_app(self, convert(text))

    def label_text(self, text):
        if getattr(self, "_aix_keep", False):
            return orig_label(self, text)
        self._aix_orig_text = text
        orig_label(self, convert(text(text) if False else future_palette.emoji_out(text)) if _mode == "future" else convert(text))

    def edit_html(self, text):
        self._aix_orig_html = text
        orig_html(self, convert(text))

    QWidget.setStyleSheet, QLabel.setText, QTextEdit.setHtml = widget_style, label_text, edit_html
    QApplication.setStyleSheet = app_style

    orig_btn, orig_item, orig_act = QAbstractButton.setText, QComboBox.addItem, QMenu.addAction

    def btn_text(self, value):
        self._aix_orig_text = value
        orig_btn(self, future_palette.emoji_out(value) if _mode == "future" else value)

    def add_item(self, *a, **k):
        if a and isinstance(a[0], str):
            raw = a[0]
            r = orig_item(self, future_palette.emoji_out(raw) if _mode == "future" else raw, *a[1:], **k)
            self.setItemData(self.count() - 1, raw, 0x100 + 99)
            return r
        return orig_item(self, *a, **k)

    def add_action(self, *a, **k):
        if a and isinstance(a[0], str) and _mode == "future":
            a = (future_palette.emoji_out(a[0]),) + a[1:]
        return orig_act(self, *a, **k)

    QAbstractButton.setText, QComboBox.addItem, QMenu.addAction = btn_text, add_item, add_action
    QApplication._aix_orig_app = ""


def restyle_all() -> None:
    """切り替え後に、すべての部品へ元のスタイルを再適用する"""
    from PyQt6.QtWidgets import QApplication, QLabel, QTextEdit, QWidget  # pylint: disable=import-outside-toplevel
    app = QApplication.instance()
    if app is None:
        return
    orig = getattr(QApplication, "_aix_orig_app", "")
    if orig:
        app.setStyleSheet(orig)
    for w in QApplication.allWidgets():
        d = getattr(w, "__dict__", {})
        if "_aix_orig" in d:
            w.setStyleSheet(d["_aix_orig"])
        if isinstance(w, QLabel) and "_aix_orig_text" in d and not d.get("_aix_keep") and not hasattr(w, "fullText"):
            w.setText(d["_aix_orig_text"])
        if isinstance(w, QTextEdit) and "_aix_orig_html" in d:
            w.setHtml(d["_aix_orig_html"])
