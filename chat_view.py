"""チャット表示（メッセージごとに独立した部品で描く。GUI 部品のみ・ui.py から使う）

Qt のリッチテキスト（QTextBrowser）は角丸（border-radius）を描けず、背景色も文字行の部分にしか付かないため、
メッセージ 1 件ごとに QFrame（QSS で角丸・背景を指定）を作って並べる。

- ユーザー発言: 青く塗った角丸の吹き出し（右寄せ）。下に「コピー」「編集」
- AI の応答: 固定色の角丸の吹き出し。中に「思考プロセス（漆黒）」「回答」「統計バー（漆黒・内容の幅だけ）」を並べる
- 回答・発言の中のコードブロック（``` で囲まれた部分）は、言語名とコピーボタンつきの独立した角丸の枠で描く。
  中身は Markdown・LaTeX も含め、変換せずそのまま表示する
- ui.py が作る spec（辞書）を渡すと、変わった部分だけを更新する（ストリーミング中の再描画を軽くするため）
- リンク（copy: / regen: / edit: / think: / refs: / copyuser: / preview:）は anchorClicked(QUrl) で通知する
- ユーザー発言に添付したファイル・画像の名前は、吹き出しの上（プロンプトの上）に漆黒の角丸のチップで並べ、クリックで preview: を通知する
- 青いハイライトは使わない部分（思考プロセス・統計バーのボタンなど）は、背景を少し明るくして反応を示す
"""
import html
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtWidgets import (
    QMenu,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from markdown_render import highlight_code_syntax

C_TEXT = "#e3e4e9"
C_SUB = "#9a9ca8"
C_ACCENT = "#5b63f0"
C_ASSISTANT = "#212228"          # 回答の吹き出し（全面に固定）
C_BLACK = "#08080b"              # 漆黒（思考プロセス・統計バー）
C_BLACK_HOVER = "#101117"        # 漆黒の上にマウスを重ねたときの、ごくわずかに明るい色
FONT = "font-family: 'Segoe UI', 'Hiragino Sans', Meiryo, sans-serif;"
MONO = "font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace;"


def _action_button(text: str, tip: str = "") -> QPushButton:
    """吹き出しの下・統計バーの小さなボタン。青ではなく、背景を少し明るくして反応を示す"""
    btn = QPushButton(text)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip:
        btn.setToolTip(tip)
    btn.setStyleSheet(
        "QPushButton { background-color: transparent; color: #c4c6d0; border: 1px solid #272932; "
        "border-radius: 8px; padding: 3px 10px; font-size: 11px; }"
        "QPushButton:hover { background-color: #23252e; border-color: #3a3d49; color: #ffffff; }"
        "QPushButton:pressed { background-color: #2c2e39; }"
    )
    return btn


class AutoHeightBrowser(QTextBrowser):
    """内容の高さに合わせて伸びる読み取り専用ブラウザ（外側のスクロール領域だけでスクロールさせる）。

    plain_clicked: ドラッグ（選択）やダブルクリックではない、ただのクリック
    """
    plain_clicked = pyqtSignal()
    question_requested = pyqtSignal(str)

    def __init__(self, css: str = "", size_px: int = 14, color: str = C_TEXT, extra_qss: str = ""):
        super().__init__()
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setStyleSheet(
            f"QTextBrowser {{ background: transparent; color: {color}; border: none; font-size: {size_px}px; "
            f"{FONT} {extra_qss} }}"
        )
        if css:
            self.document().setDefaultStyleSheet(css)
        self._html: Optional[str] = None
        self._press = None
        self._click_timer = QTimer(self)      # ダブルクリックの 1 回目で反応しないよう、少し待ってから通知する
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self.plain_clicked.emit)

    def fit_height(self):
        width = self.viewport().width()
        if width <= 0:
            return
        doc = self.document()
        doc.setTextWidth(width)
        height = int(doc.size().height()) + 6
        if self.height() != height:
            self.setFixedHeight(height)

    def set_content(self, text: str):
        if text == self._html:
            return
        self._html = text
        super().setHtml(text)
        self.fit_height()

    def resizeEvent(self, e):  # pylint: disable=invalid-name
        super().resizeEvent(e)
        self.fit_height()

    def showEvent(self, e):  # pylint: disable=invalid-name
        super().showEvent(e)
        self.fit_height()

    def mousePressEvent(self, e):  # pylint: disable=invalid-name
        self._click_timer.stop()
        self._press = e.position().toPoint() if e.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):  # pylint: disable=invalid-name
        super().mouseReleaseEvent(e)
        pos = e.position().toPoint()
        if (self._press is not None and e.button() == Qt.MouseButton.LeftButton
                and (pos - self._press).manhattanLength() < 5
                and not self.textCursor().hasSelection() and not self.anchorAt(pos)):
            self._click_timer.start(QApplication.doubleClickInterval() + 30)
        self._press = None


    def contextMenuEvent(self, e):  # pylint: disable=invalid-name
        selected = self.textCursor().selectedText().replace("\u2029", "\n").strip()
        menu = QMenu(self)
        if selected:
            ask = menu.addAction("この選択箇所について AI に質問")
            menu.addSeparator()
        else:
            ask = None
        copy = menu.addAction("コピー")
        chosen = menu.exec(e.globalPos())
        if chosen == ask and selected:
            self.question_requested.emit(selected)
        elif chosen == copy:
            self.copy()


class CodeBlock(QFrame):
    """コードブロック: 角丸の枠 + 言語名 + コピーボタン。中身は変換せず、そのまま（等幅・折り返しあり）表示する"""

    def __init__(self):
        super().__init__()
        self._lang: Optional[str] = None
        self._code: Optional[str] = None
        self.setObjectName("codeBlock")
        self.setStyleSheet("QFrame#codeBlock { background-color: #14151a; border: 1px solid #2a2c35; border-radius: 12px; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 8, 10, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.lbl_lang = QLabel("")
        self.lbl_lang.setStyleSheet(f"background: transparent; color: {C_SUB}; font-size: 12px; font-weight: bold; {MONO}")
        head.addWidget(self.lbl_lang)
        head.addStretch(1)
        self.btn_copy = _action_button("📋 コピー", "コードをそのままコピー")
        self.btn_copy.clicked.connect(self._copy)
        head.addWidget(self.btn_copy)
        lay.addLayout(head)
        self.body = AutoHeightBrowser(size_px=13, color="#e8e8ee")
        lay.addWidget(self.body)
        self._reset_timer = QTimer(self)
        self._reset_timer.setSingleShot(True)
        self._reset_timer.timeout.connect(lambda: self.btn_copy.setText("📋 コピー"))

    def set_code(self, lang: str, code: str):
        if lang == self._lang and code == self._code:
            return
        self._lang, self._code = lang, code
        self.lbl_lang.setText(lang or "コード")
        self.body.set_content(
            f'<pre style="margin: 0; white-space: pre-wrap; word-wrap: break-word; {MONO} font-size: 13px; '
            f'line-height: 1.55;">{highlight_code_syntax(code, lang)}</pre>'
        )

    def _copy(self):
        clipboard = QApplication.clipboard()
        if clipboard is not None and self._code is not None:
            clipboard.setText(self._code)
        self.btn_copy.setText("✔ コピーしました")
        self._reset_timer.start(1500)


class RichContent(QWidget):
    """本文（Markdown を変換した部分）とコードブロックを、順に縦へ並べる。

    parts: ("md", html) / ("code", 言語, コード) のタプルの並び。変わった部分だけ更新する
    label_mode: 本文を QLabel で描く（ユーザーの吹き出しのように、内容の幅に縮めたいとき）
    """
    plain_clicked = pyqtSignal()
    question_requested = pyqtSignal(str)

    def __init__(self, label_mode: bool = False, color: str = C_TEXT, size_px: int = 14):
        super().__init__()
        self._label_mode = label_mode
        self._color = color
        self._size = size_px
        self._parts: tuple = ()
        self._kinds: List[str] = []
        self._widgets: List[QWidget] = []
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(8)

    def has_code(self) -> bool:
        return "code" in self._kinds

    def _truncate(self, count: int):
        while len(self._widgets) > count:
            w = self._widgets.pop()
            self._kinds.pop()
            self._lay.removeWidget(w)
            w.hide()
            w.setParent(None)
            w.deleteLater()

    def _make(self, kind: str) -> QWidget:
        if kind == "code":
            return CodeBlock()
        if self._label_mode:
            lbl = QLabel()
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl._aix_keep = True   # 発言の文章はテーマ変換の対象外（絵文字を消さない）
            lbl.setStyleSheet(f"background: transparent; color: {self._color}; font-size: {self._size}px; {FONT}")
            return lbl
        browser = AutoHeightBrowser(size_px=self._size, color=self._color)
        browser.plain_clicked.connect(self.plain_clicked.emit)
        browser.question_requested.connect(self.question_requested.emit)
        return browser

    def _update(self, widget: QWidget, part: tuple):
        if part[0] == "code":
            widget.set_code(part[1], part[2])  # type: ignore[attr-defined]
        elif isinstance(widget, QLabel):
            widget.setText(f'<div style="color: {self._color};">{part[1]}</div>')
        else:
            widget.set_content(f'<div style="color: {self._color};">{part[1]}</div>')  # type: ignore[attr-defined]

    def set_parts(self, parts: tuple):
        if parts == self._parts:
            return
        self._parts = parts
        for i, part in enumerate(parts):
            kind = part[0]
            if i < len(self._kinds) and self._kinds[i] == kind:
                self._update(self._widgets[i], part)
                continue
            self._truncate(i)
            widget = self._make(kind)
            self._lay.addWidget(widget)
            self._widgets.append(widget)
            self._kinds.append(kind)
            self._update(widget, part)
        self._truncate(len(parts))


class ThinkBox(QFrame):
    """思考プロセス: 漆黒の角丸の枠。枠のどこをクリックしても開閉する（ホバーでごくわずかに明るくなる）"""
    toggled = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setObjectName("thinkBox")
        self.setProperty("hover", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame#thinkBox {{ background-color: {C_BLACK}; border: 1px solid #1c1d24; border-radius: 12px; }}"
            f"QFrame#thinkBox[hover=\"true\"] {{ background-color: {C_BLACK_HOVER}; border: 1px solid #2c2e38; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(4)
        self.header = QLabel()
        self.header.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._header_color = ""
        lay.addWidget(self.header)
        self.preview = QLabel()
        self.preview.setTextFormat(Qt.TextFormat.RichText)
        self.preview.setWordWrap(True)
        self.preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.preview.setStyleSheet(f"background: transparent; color: {C_SUB}; font-size: 13px; {FONT}")
        lay.addWidget(self.preview)
        self.more = QLabel()
        self.more.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.more.setStyleSheet(f"background: transparent; color: #80828f; font-size: 11px; {FONT}")
        lay.addWidget(self.more)
        self.full = RichContent(size_px=13, color="#c4c4cc")
        self.full.plain_clicked.connect(self.toggled.emit)
        lay.addWidget(self.full)

    def _repolish(self):
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)

    def set_data(self, d: Dict[str, Any]):
        expanded = bool(d["expanded"])
        color = "#9aa0ff" if d["is_thinking"] else C_SUB
        if color != self._header_color:
            self._header_color = color
            self.header.setStyleSheet(f"background: transparent; color: {color}; font-weight: bold; font-size: 13px; {FONT}")
        state = "思考中…" if d["is_thinking"] else "思考プロセス"
        self.header.setText(("▾ " if expanded else "▸ ") + state)
        self.setToolTip("クリックで折りたたむ" if expanded else "クリックで全文を表示")
        self.full.setVisible(expanded)
        self.preview.setVisible(not expanded)
        self.more.setVisible(not expanded and d["more"] > 0)
        if expanded:
            self.full.set_parts(d["parts"])
        else:
            lines = d["lines"]
            self.preview.setText("<br>".join(html.escape(ln) for ln in lines) if lines else "…")
            self.more.setText(f"… 他 {d['more']} 行")

    def enterEvent(self, event):  # pylint: disable=invalid-name
        self.setProperty("hover", True)
        self._repolish()
        super().enterEvent(event)

    def leaveEvent(self, event):  # pylint: disable=invalid-name
        self.setProperty("hover", False)
        self._repolish()
        super().leaveEvent(event)

    def mousePressEvent(self, event):  # pylint: disable=invalid-name
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggled.emit()
        super().mousePressEvent(event)


class RefsBox(QFrame):
    """参照した資料（RAG）: 漆黒の角丸の枠。枠のどこをクリックしても開閉する"""
    toggled = pyqtSignal()
    _LABELS = {"full": "資料の全文を参照", "overview": "資料の概要と関連部分を参照", "search": "検索で参照した資料"}

    def __init__(self):
        super().__init__()
        self.setObjectName("refsBox")
        self.setProperty("hover", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame#refsBox {{ background-color: {C_BLACK}; border: 1px solid #1c1d24; border-radius: 12px; }}"
            f"QFrame#refsBox[hover=\"true\"] {{ background-color: {C_BLACK_HOVER}; border: 1px solid #2c2e38; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(6)
        self.header = QLabel()
        self.header.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.header.setStyleSheet(f"background: transparent; color: {C_SUB}; font-weight: bold; font-size: 12px; {FONT}")
        lay.addWidget(self.header)
        self.body = QLabel()
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setWordWrap(True)
        self.body.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.body.setStyleSheet(f"background: transparent; color: {C_SUB}; font-size: 12px; {FONT}")
        lay.addWidget(self.body)

    def _repolish(self):
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)

    def set_data(self, d: Dict[str, Any]):
        expanded = bool(d["expanded"])
        items = d["items"]
        label = self._LABELS.get(d["mode"], "参照した資料")
        self.header.setText(("▾ " if expanded else "▸ ") + f"📚 {label}（{len(items)} 件）")
        self.setToolTip("クリックで折りたたむ" if expanded else "クリックで参照した箇所を表示")
        self.body.setVisible(expanded)
        if expanded:
            blocks = []
            for file, part, heading, text in items:
                where = html.escape(part + (f" › {heading}" if heading else ""))
                snippet = f"<br>{html.escape(text)}" if text else ""
                blocks.append(
                    f'<div style="margin-bottom: 6px;"><b style="color: #c4c6d0;">{html.escape(file)}</b>'
                    f' <span style="color: #80828f;">· {where}</span>{snippet}</div>'
                )
            self.body.setText("".join(blocks))

    def enterEvent(self, event):  # pylint: disable=invalid-name
        self.setProperty("hover", True)
        self._repolish()
        super().enterEvent(event)

    def leaveEvent(self, event):  # pylint: disable=invalid-name
        self.setProperty("hover", False)
        self._repolish()
        super().leaveEvent(event)

    def mousePressEvent(self, event):  # pylint: disable=invalid-name
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggled.emit()
        super().mousePressEvent(event)


class FileChip(QFrame):
    """添付ファイル名のチップ: 漆黒の角丸 + 白に近い枠。ホバーでわずかに明るくなる（青は使わない）。クリックで clicked"""
    clicked = pyqtSignal()

    def __init__(self, text: str, tip: str = ""):
        super().__init__()
        self.setObjectName("fileChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame#fileChip {{ background-color: {C_BLACK}; border: 1px solid #dcdfe8; border-radius: 8px; }}"
            "QFrame#fileChip:hover { background-color: #1b1c23; border: 1px solid #ffffff; }"
        )
        if tip:
            self.setToolTip(tip)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(11, 5, 11, 5)
        lbl = QLabel(text)
        lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lbl.setStyleSheet(f"background: transparent; color: #f2f3f7; font-size: 12px; {FONT}")
        lay.addWidget(lbl)

    def mousePressEvent(self, e):  # pylint: disable=invalid-name
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)


class UserRow(QWidget):
    """ユーザーの発言: 青く塗った角丸の吹き出し（右寄せ）+ 下に「コピー」「編集」"""
    role = "user"
    anchor = pyqtSignal(QUrl)

    def __init__(self):
        super().__init__()
        self._spec: Optional[Dict[str, Any]] = None
        self._idx = 0
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)
        self.column = QWidget()
        col = QVBoxLayout(self.column)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        self.bubble = QFrame()
        self.bubble.setObjectName("userBubble")
        self.bubble.setStyleSheet(
            "QFrame#userBubble { background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #5a7bff, stop:1 #3d4fe6); "
            "border: 1px solid #7d93ff; border-radius: 14px; }"
        )
        bl = QVBoxLayout(self.bubble)
        bl.setContentsMargins(16, 11, 16, 11)
        bl.setSpacing(6)
        self._chips: tuple = ()
        self.chips_host = QWidget()                 # 添付ファイル名のチップ（本文の上）
        self.chips_host.setStyleSheet("background: transparent;")
        self.chips_layout = QVBoxLayout(self.chips_host)
        self.chips_layout.setContentsMargins(0, 0, 0, 0)
        self.chips_layout.setSpacing(5)
        self.content = RichContent(label_mode=True, color="#ffffff")
        bl.addWidget(self.content)
        col.addWidget(self.chips_host)      # 添付ファイル名: プロンプトの吹き出しの上
        col.addWidget(self.bubble)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addStretch(1)
        self.btn_copy = _action_button("📋 コピー", "この発言（入力した文章）をそのままコピー")
        self.btn_copy.clicked.connect(lambda: self.anchor.emit(QUrl(f"copyuser:{self._idx}")))
        actions.addWidget(self.btn_copy)
        self.btn_edit = _action_button("✏ 編集", "この発言を編集して再送")
        self.btn_edit.clicked.connect(lambda: self.anchor.emit(QUrl(f"edit:{self._idx}")))
        actions.addWidget(self.btn_edit)
        col.addLayout(actions)
        outer.addWidget(self.column)

    def resizeEvent(self, e):  # pylint: disable=invalid-name
        super().resizeEvent(e)
        self.column.setMaximumWidth(max(200, int(self.width() * 0.86)))
        # コードブロックを含む発言は、コードが読めるよう幅を確保する
        self.column.setMinimumWidth(int(self.width() * 0.6) if self.content.has_code() else 0)

    def _rebuild_chips(self, chips: tuple):
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for kind, n, text in chips:
            chip = FileChip(text, "クリックで内容を表示")
            chip.clicked.connect(lambda k=kind, i=n: self.anchor.emit(QUrl(f"preview:{self._idx}_{k}_{i}")))
            self.chips_layout.addWidget(chip, alignment=Qt.AlignmentFlag.AlignRight)

    def update_spec(self, spec: Dict[str, Any]):
        if spec is self._spec:
            return
        self._spec = spec
        self._idx = spec["idx"]
        chips = tuple(spec["chips"])
        if chips != self._chips:
            self._chips = chips
            self._rebuild_chips(chips)
        self.chips_host.setVisible(bool(chips))
        self.content.set_parts(spec["parts"])
        self.column.setMinimumWidth(int(self.width() * 0.6) if self.content.has_code() else 0)
        self.btn_edit.setVisible(bool(spec["editable"]))


class AssistantRow(QWidget):
    """AI の応答: 固定色の角丸の吹き出し（思考プロセス・回答・統計バー）"""
    role = "assistant"
    anchor = pyqtSignal(QUrl)
    question_requested = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._spec: Optional[Dict[str, Any]] = None
        self._idx = 0
        self._time_style: Optional[str] = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.bubble = QFrame()
        self.bubble.setObjectName("asstBubble")
        self.bubble.setStyleSheet(
            f"QFrame#asstBubble {{ background-color: {C_ASSISTANT}; border: 1px solid #32343d; border-radius: 14px; }}"
        )
        bl = QVBoxLayout(self.bubble)
        bl.setContentsMargins(16, 12, 16, 10)
        bl.setSpacing(8)
        self.think = ThinkBox()
        self.think.toggled.connect(lambda: self.anchor.emit(QUrl(f"think:{self._idx}")))
        self.think.hide()
        bl.addWidget(self.think)
        self.answer = RichContent()
        self.answer.question_requested.connect(self.question_requested.emit)
        bl.addWidget(self.answer)
        self.refs = RefsBox()          # 参照した資料（RAG）。資料を使った応答だけに出す
        self.refs.toggled.connect(lambda: self.anchor.emit(QUrl(f"refs:{self._idx}")))
        self.refs.hide()
        bl.addWidget(self.refs)

        # 統計バー: 内容の幅だけの漆黒の角丸（右寄せ）
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.addStretch(1)
        self.bar = QFrame()
        self.bar.setObjectName("statBar")
        self.bar.setStyleSheet(f"QFrame#statBar {{ background-color: {C_BLACK}; border: 1px solid #1c1d24; border-radius: 10px; }}")
        bar = QHBoxLayout(self.bar)
        bar.setContentsMargins(12, 4, 6, 4)
        bar.setSpacing(6)
        self.lbl_time = QLabel()
        bar.addWidget(self.lbl_time)
        self.btn_copy = _action_button("📋 コピー", "マークダウン記号を除いてコピー")
        self.btn_copy.clicked.connect(lambda: self.anchor.emit(QUrl(f"copy:{self._idx}")))
        self.btn_regen = _action_button("🔄 再生成", "この応答を作り直す")
        self.btn_regen.clicked.connect(lambda: self.anchor.emit(QUrl(f"regen:{self._idx}")))
        bar.addWidget(self.btn_copy)
        bar.addWidget(self.btn_regen)
        bar_row.addWidget(self.bar)
        bl.addLayout(bar_row)
        outer.addWidget(self.bubble)

    def update_spec(self, spec: Dict[str, Any]):
        if spec is self._spec:
            return
        self._spec = spec
        self._idx = spec["idx"]
        think = spec["think"]
        self.think.setVisible(think is not None)
        if think is not None:
            self.think.set_data(think)
        parts = spec["answer_parts"]
        self.answer.setVisible(bool(parts))
        self.answer.set_parts(parts)
        refs = spec.get("refs")
        self.refs.setVisible(refs is not None)
        if refs is not None:
            self.refs.set_data(refs)

        style = spec["time_style"]
        if style != self._time_style:
            self._time_style = style
            color = {"timeout": "#ffcc00", "stopped": "#ed4245"}.get(style, C_SUB)
            weight = "bold" if style else "normal"
            self.lbl_time.setStyleSheet(f"background: transparent; color: {color}; font-size: 11px; font-weight: {weight};")
        self.lbl_time.setText(spec["time_label"])
        self.lbl_time.setVisible(bool(spec["time_label"]))
        live = bool(spec["live"])
        self.btn_copy.setVisible(not live)
        self.btn_regen.setVisible(not live)
        self.bar.setVisible(bool(spec["time_label"]) or not live)


class ChatView(QScrollArea):
    """メッセージの吹き出しを縦に並べるスクロール領域。最下部付近にいるときだけ、更新に追従してスクロールする"""
    anchorClicked = pyqtSignal(QUrl)
    questionRequested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._host = QWidget()
        self._host.setStyleSheet("background: transparent;")
        self._lay = QVBoxLayout(self._host)
        self._lay.setContentsMargins(8, 8, 8, 8)
        self._lay.setSpacing(12)
        self._lay.addStretch(1)
        self.setWidget(self._host)
        self._rows: List[QWidget] = []
        self._stick = False
        self._stick_timer = QTimer(self)
        self._stick_timer.setSingleShot(True)
        self._stick_timer.timeout.connect(self._release_stick)
        self.verticalScrollBar().rangeChanged.connect(self._on_range)

    def _truncate(self, count: int):
        while len(self._rows) > count:
            row = self._rows.pop()
            self._lay.removeWidget(row)
            row.hide()
            row.setParent(None)
            row.deleteLater()

    def clear(self):
        self._truncate(0)

    def _release_stick(self):
        self._stick = False

    def _on_range(self, _lo: int, hi: int):
        if self._stick:
            self.verticalScrollBar().setValue(hi)

    def set_messages(self, specs: List[Dict[str, Any]], force_bottom: bool = False):
        """spec のリストを表示する。同じ位置・同じ種類のメッセージは中身だけを更新して使い回す"""
        bar = self.verticalScrollBar()
        at_bottom = force_bottom or bar.value() >= bar.maximum() - 24
        self.setUpdatesEnabled(False)
        try:
            for i, spec in enumerate(specs):
                if i < len(self._rows) and self._rows[i].role == spec["role"]:  # type: ignore[attr-defined]
                    self._rows[i].update_spec(spec)  # type: ignore[attr-defined]
                    continue
                self._truncate(i)
                row = UserRow() if spec["role"] == "user" else AssistantRow()
                row.anchor.connect(self.anchorClicked.emit)
                if isinstance(row, AssistantRow):
                    row.question_requested.connect(self.questionRequested.emit)
                self._lay.insertWidget(len(self._rows), row)
                self._rows.append(row)
                row.update_spec(spec)
            self._truncate(len(specs))
        finally:
            self.setUpdatesEnabled(True)
        if at_bottom:
            self._stick = True            # 高さの確定は少し後（レイアウト後）なので、範囲が変わるたびに最下部へ寄せる
            self._stick_timer.start(300)
            bar.setValue(bar.maximum())