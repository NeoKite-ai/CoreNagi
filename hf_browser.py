"""Hugging Face の GGUF モデルを探してダウンロードする画面（設定画面の右側に表示する）

通信・ダウンロードの処理は hf_hub.py（GUI 非依存）。ここは表示と操作だけを担当する。
- 左: 検索 + 一覧（検索語なしならダウンロード数順の人気モデル）
- 右: 詳細（統計・パラメータ数・対応機能・量子化の選択とダウンロード・README・同じ作者の他のモデル）
"""
import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

from PyQt6.QtCore import QPointF, QRectF, QSize, QTimer, QThread, QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

import hf_hub
from markdown_render import render_markdown_to_html
from ui import (
    CLR_INPUT_BG,
    CLR_INPUT_BORDER,
    CLR_STOP_BTN,
    CLR_SUBTEXT,
    CLR_TEXT,
    CLR_USER_BUBBLE,
    INPUT_QSS,
    TOOL_BTN_QSS,
    guard_wheel,
    rich_tip,
    style_checkbox,
)

logger = logging.getLogger(__name__)

CARD_QSS = (
    "QFrame#hubCard { background-color: #17181d; border: 1px solid #2a2c35; border-radius: 12px; }"
    "QFrame#hubCardMain { background-color: #17181d; border: 1px solid #343a78; border-radius: 12px; }"
)
LABEL_QSS = "QLabel { background: transparent; }"
# 一覧の 1 件ぶん: 薄い枠 + 面取り。マウスを重ねると青い枠、選択中は青の塗りつぶし（チャット画面の配色に合わせる）
ROW_QSS = f"""
    QFrame#resultCard {{ background-color: #1f2026; border: 1px solid #30323c; border-radius: 10px; }}
    QFrame#resultCard[hover="true"] {{ background-color: #23242c; border: 1px solid {CLR_USER_BUBBLE}; }}
    QFrame#resultCard[selected="true"] {{ background-color: #262a5e; border: 1px solid {CLR_USER_BUBBLE}; }}
    QLabel {{ background: transparent; }}
"""
LIST_QSS = """
    QListWidget { background: transparent; border: none; outline: none; }
    QListWidget::item { background: transparent; border: none; padding: 0px; margin: 0px; }
    QListWidget::item:selected, QListWidget::item:hover { background: transparent; }
"""
SECTION_TITLE_QSS = f"color: {CLR_SUBTEXT}; font-size: 12px; font-weight: bold; background: transparent;"
LINK_BTN_QSS = (
    "QPushButton { background: transparent; border: none; color: #9aa0ff; font-size: 12px; padding: 2px 4px; }"
    "QPushButton:hover { color: #ffffff; }"
)
PRIMARY_BTN_QSS = """
    QPushButton {
        background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6870ff, stop:1 #4b52d8);
        color: #ffffff; border: 1px solid #7d84ff; border-radius: 8px; padding: 9px 18px;
        font-weight: bold; font-size: 14px;
    }
    QPushButton:hover { background-color: #4a52d6; }
    QPushButton:disabled { background-color: #3d404c; border-color: #4b4e5e; color: #9a9ca8; }
"""
CANCEL_BTN_QSS = f"""
    QPushButton {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER};
                   border-radius: 8px; padding: 5px 14px; }}
    QPushButton:hover {{ background-color: #3e2328; border-color: {CLR_STOP_BTN}; }}
    QPushButton:disabled {{ color: #80828f; }}
"""
BAR_QSS = f"""
    QProgressBar {{ background-color: #3a3c47; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }}
    QProgressBar::chunk {{ background-color: {CLR_USER_BUBBLE}; border-radius: 3px; }}
"""
README_QSS = f"QTextBrowser {{ background: transparent; color: {CLR_TEXT}; border: none; font-size: 13px; }}"


# ---------------------------------------------------------------------------
# スレッド
# ---------------------------------------------------------------------------
class FetchWorker(QThread):
    """検索・詳細・README など、1 回で終わる通信をバックグラウンドで行う"""
    done = pyqtSignal(str, int, object)       # 種類, 要求番号, 結果
    failed = pyqtSignal(str, int, str)

    def __init__(self, kind: str, token: int, func, *args):
        super().__init__()
        self.kind = kind
        self.token = token
        self.func = func
        self.args = args

    def stop(self):
        """終了処理用の共通インターフェース（通信はタイムアウトで必ず戻る）"""

    def run(self):
        try:
            self.done.emit(self.kind, self.token, self.func(*self.args))
        except hf_hub.HubError as e:
            self.failed.emit(self.kind, self.token, str(e))
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("Hugging Face の取得で例外が発生しました (%s)", self.kind)
            self.failed.emit(self.kind, self.token, f"予期しないエラー: {e}")


class DownloadWorker(QThread):
    progress = pyqtSignal(float, float, float)    # 累計, 合計（0 は不明）, 速度(B/s)。32bit を超えるため float
    completed = pyqtSignal()
    cancelled = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, items: List[hf_hub.DownloadItem]):
        super().__init__()
        self.items = items
        self._cancel = False

    def stop(self):
        """ダウンロードを中止する（途中まで保存したファイルは残り、次回は続きから再開する）"""
        self._cancel = True

    def run(self):
        state: Dict[str, float] = {"t0": 0.0, "d0": 0.0, "last": 0.0}

        def on_progress(done: int, total: int) -> None:
            now = time.monotonic()
            if not state["t0"]:
                state["t0"], state["d0"] = now, float(done)
            if now - state["last"] < 0.2 and not (total and done >= total):
                return
            state["last"] = now
            elapsed = now - state["t0"]
            speed = (done - state["d0"]) / elapsed if elapsed > 0.5 else 0.0
            self.progress.emit(float(done), float(total), speed)

        try:
            hf_hub.download_items(self.items, on_progress, lambda: self._cancel)
            self.completed.emit()
        except hf_hub.DownloadCancelled:
            self.cancelled.emit()
        except hf_hub.HubError as e:
            self.failed.emit(str(e))
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("ダウンロードで例外が発生しました")
            self.failed.emit(f"予期しないエラー: {e}")


def _fetch_readme_html(repo_id: str) -> str:
    """README を取得して HTML 化まで通信スレッドで済ませる（長い README で画面が固まらないように）"""
    text = hf_hub.get_readme(repo_id)
    return render_markdown_to_html(text) if text else ""


class AutoHeightBrowser(QTextBrowser):
    """内容の高さに合わせて伸びるブラウザ（外側のスクロール領域だけでスクロールさせるため）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setStyleSheet(README_QSS)

    def fit_height(self):
        width = self.viewport().width()
        if width <= 0:
            return
        doc = self.document()
        doc.setTextWidth(width)
        height = int(doc.size().height()) + 8
        if self.height() != height:
            self.setFixedHeight(height)

    def setHtml(self, text):  # pylint: disable=invalid-name
        super().setHtml(text)
        self.fit_height()

    def resizeEvent(self, e):  # pylint: disable=invalid-name
        super().resizeEvent(e)
        self.fit_height()


VERIFIED_TIP = (
    "Hugging Face が公式に認証した組織（公開元）です。\n"
    "※ 公開元の身元確認の印で、ファイルの安全性そのものを保証するものではありません。"
)
_BADGE_PIXMAPS: Dict[int, QPixmap] = {}


def verified_pixmap(size: int = 14) -> QPixmap:
    """青い丸に白いチェックの認証バッジ（高解像度ディスプレイでもにじまないよう 2 倍で描く）"""
    cached = _BADGE_PIXMAPS.get(size)
    if cached is not None:
        return cached
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.setDevicePixelRatio(scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#3b82f6"))
    p.drawEllipse(QRectF(0, 0, size, size))
    pen = QPen(QColor("#ffffff"), size * 0.13)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPolyline(QPolygonF([QPointF(size * 0.27, size * 0.52), QPointF(size * 0.43, size * 0.68),
                              QPointF(size * 0.74, size * 0.34)]))
    p.end()
    _BADGE_PIXMAPS[size] = pm
    return pm


class ResultRow(QWidget):
    """検索結果 1 件ぶんの枠（名前 + 認証バッジ / 作者・DL数・いいね・更新日）。

    薄い枠で囲み、マウスを重ねると青い枠、選択中は青く塗る。クリックは clicked で通知する。
    """
    clicked = pyqtSignal()

    def __init__(self, s: hf_hub.RepoSummary):
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("background: transparent;")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 3, 0, 3)     # 枠と枠の間隔
        self.card = QFrame()
        self.card.setObjectName("resultCard")
        self.card.setStyleSheet(ROW_QSS)
        self.card.setProperty("hover", False)
        self.card.setProperty("selected", False)
        outer.addWidget(self.card)

        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(13, 10, 13, 10)
        lay.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(6)
        shown = s.name if len(s.name) <= 32 else s.name[:31] + "…"      # 長い名前で一覧が横に広がらないよう切り詰める
        name = QLabel(shown)
        name.setStyleSheet("color: #ffffff; font-size: 13px; font-weight: bold;")
        top.addWidget(name)
        self.badge = QLabel()
        self.badge.setPixmap(verified_pixmap(14))
        self.badge.setToolTip(VERIFIED_TIP)
        self.badge.hide()
        top.addWidget(self.badge)
        if s.maybe_vision:
            top.addWidget(QLabel("👁"))
        top.addStretch(1)
        lay.addLayout(top)
        sub = f"{s.author} · ⬇ {hf_hub.short_count(s.downloads)} · ♥ {hf_hub.short_count(s.likes)}"
        ago = hf_hub.relative_time_ja(s.last_modified)
        if ago:
            sub += f" · {ago}"
        lbl = QLabel(sub)
        lbl.setStyleSheet("color: #b9bbc6; font-size: 12px;")
        lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(lbl)

    def _repolish(self):
        style = self.card.style()
        if style is not None:
            style.unpolish(self.card)
            style.polish(self.card)

    def set_hover(self, on: bool):
        self.card.setProperty("hover", bool(on))
        self._repolish()

    def set_selected(self, on: bool):
        if bool(self.card.property("selected")) != bool(on):
            self.card.setProperty("selected", bool(on))
            self._repolish()

    def set_verified(self, ok: bool):
        self.badge.setVisible(bool(ok))

    def enterEvent(self, event):  # pylint: disable=invalid-name
        self.set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event):  # pylint: disable=invalid-name
        self.set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):  # pylint: disable=invalid-name
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def _clear_layout(lay) -> None:
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget() if item is not None else None
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(SECTION_TITLE_QSS)
    return lbl


def _card(main: bool = False) -> QFrame:
    card = QFrame()
    card.setObjectName("hubCardMain" if main else "hubCard")
    card.setStyleSheet(CARD_QSS + LABEL_QSS)
    return card


def _spec_tile(key: str, value: str) -> QWidget:
    """基本情報の 1 マス（小さな見出し + 大きな値）"""
    tile = QWidget()
    tile.setStyleSheet("background: transparent;")
    lay = QVBoxLayout(tile)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    k = QLabel(key)
    k.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
    v = QLabel(value)
    v.setStyleSheet("color: #ffffff; font-size: 15px; font-weight: bold;")
    lay.addWidget(k)
    lay.addWidget(v)
    return tile


class FoldCard(QFrame):
    """見出しをクリックして中身を開閉できるカード（README など、必要なときだけ見る情報用）"""

    def __init__(self, title: str, expanded: bool):
        super().__init__()
        self.setObjectName("hubCard")
        self.setStyleSheet(CARD_QSS + LABEL_QSS)
        self._title = title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 12)
        lay.setSpacing(6)
        self.header = QPushButton()
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {CLR_SUBTEXT}; font-size: 12px; "
            "font-weight: bold; text-align: left; padding: 6px 0px; }"
            "QPushButton:hover { color: #ffffff; }"
        )
        self.body = QWidget()
        self.body.setStyleSheet("background: transparent;")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(2)
        lay.addWidget(self.header)
        lay.addWidget(self.body)
        self.header.toggled.connect(self._on_toggled)
        self._on_toggled(expanded)

    def set_title(self, title: str):
        self._title = title
        self._on_toggled(self.header.isChecked())

    def _on_toggled(self, expanded: bool):
        self.body.setVisible(expanded)
        self.header.setText(("▾  " if expanded else "▸  ") + self._title)


class HubBrowserPage(QWidget):
    models_changed = pyqtSignal(str)      # ダウンロード完了。models フォルダからの相対パス

    def __init__(self, models_dir: str, worker_registry: Set[Any], parent=None):
        super().__init__(parent)
        self.models_dir = models_dir
        self._registry = worker_registry      # メインウィンドウの終了処理が止められるよう、スレッドをここへ登録する
        self._tokens: Dict[str, int] = {}
        self._loaded_once = False
        self._busy_list = False
        self._last_query = ""
        self._rows: Dict[str, List[ResultRow]] = {}
        self.detail: Optional[hf_hub.RepoDetail] = None
        self.dl_worker: Optional[DownloadWorker] = None
        self._dl_repo: Optional[str] = None
        self._dl_main = ""
        self._dl_notice = ""
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(500)
        self._search_timer.timeout.connect(self.start_search)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet(
            "QSplitter::handle { background-color: #343a78; width: 1px; } QSplitter::handle:hover { background-color: #5b63f0; }"
        )
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([330, 650])
        split.setCollapsible(1, False)
        root.addWidget(split)

    # ------------------------------------------------------------------ 構築
    def _build_left(self) -> QWidget:
        left = QFrame()
        left.setMinimumWidth(220)
        left.setMaximumWidth(460)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(14, 20, 10, 12)
        lv.setSpacing(10)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("🔍 Hugging Face でモデルを検索…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.setStyleSheet(INPUT_QSS)
        self.search_box.returnPressed.connect(self.start_search)
        self.search_box.textChanged.connect(lambda _: self._search_timer.start())
        lv.addWidget(self.search_box)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.lbl_list_title = QLabel("話題のモデル")
        self.lbl_list_title.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; font-weight: bold; background: transparent;")
        row.addWidget(self.lbl_list_title)
        self.btn_refresh = QPushButton("⟳")
        self.btn_refresh.setToolTip("再読み込み")
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.setFixedSize(28, 26)
        self.btn_refresh.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 0; }")
        self.btn_refresh.clicked.connect(self.start_search)
        row.addWidget(self.btn_refresh)
        row.addStretch(1)
        self.sort_combo = QComboBox()
        for label, key in hf_hub.SORT_OPTIONS:
            self.sort_combo.addItem(label, userData=key)
        self.sort_combo.setCurrentIndex(0)     # 既定: 検索語なしなら「いま話題」、あれば関連度順
        self.sort_combo.setStyleSheet(INPUT_QSS)
        self.sort_combo.setToolTip("並び順。ベストマッチは、検索語なしならいま話題のモデル、検索語があれば関連度順")
        self.sort_combo.currentIndexChanged.connect(lambda _: self.start_search())
        guard_wheel(self.sort_combo)
        row.addWidget(self.sort_combo)
        lv.addLayout(row)

        self.result_list = QListWidget()
        self.result_list.setStyleSheet(LIST_QSS)
        self.result_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.result_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.result_list.currentItemChanged.connect(self._on_list_item_changed)
        lv.addWidget(self.result_list, stretch=1)

        self.lbl_list_state = QLabel("")
        self.lbl_list_state.setWordWrap(True)
        self.lbl_list_state.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; background: transparent;")
        self.lbl_list_state.hide()
        lv.addWidget(self.lbl_list_state)

        note = QLabel("🌐 通信は検索・ダウンロードの操作中だけ。送るのは検索語とファイル名のみで、チャット内容は送信されません。")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10px; background: transparent;")
        lv.addWidget(note)
        return left

    def _build_right(self) -> QWidget:
        right = QFrame()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(18, 16, 18, 8)
        rv.setSpacing(10)

        # 見出し: モデル名 + 認証バッジ + コピー ……… 閉じる
        top = QHBoxLayout()
        top.setSpacing(8)
        self.lbl_title = QLabel("")
        self.lbl_title.setStyleSheet("color: #ffffff; font-size: 20px; font-weight: bold; background: transparent;")
        self.lbl_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top.addWidget(self.lbl_title)
        self.lbl_verified = QLabel()
        self.lbl_verified.setPixmap(verified_pixmap(18))
        self.lbl_verified.setToolTip(VERIFIED_TIP)
        self.lbl_verified.hide()
        top.addWidget(self.lbl_verified)
        self.btn_copy = QPushButton("⧉")
        self.btn_copy.setToolTip("リポジトリ名をコピー")
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.setFixedSize(28, 26)
        self.btn_copy.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 0; }")
        self.btn_copy.clicked.connect(self._copy_repo_id)
        self.btn_copy.hide()
        top.addWidget(self.btn_copy)
        top.addStretch(1)
        rv.addLayout(top)

        self.right_stack = QStackedWidget()
        self.lbl_placeholder = QLabel("左の一覧からモデルを選ぶと、詳細が表示されます。")
        self.lbl_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_placeholder.setWordWrap(True)
        self.lbl_placeholder.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 13px; background: transparent;")
        self.right_stack.addWidget(self.lbl_placeholder)

        self.detail_scroll = QScrollArea()
        self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.detail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.detail_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget()
        content.setStyleSheet("background: transparent;")
        cv = QVBoxLayout(content)
        cv.setContentsMargins(0, 2, 8, 12)
        cv.setSpacing(12)

        # ① 概要カード: 人気度 → 基本情報（4 マス）→ 対応機能、を上から 1 本の流れで見せる
        summary = _card()
        sv = QVBoxLayout(summary)
        sv.setContentsMargins(16, 12, 16, 14)
        sv.setSpacing(12)
        srow = QHBoxLayout()
        self.lbl_stats = QLabel("")
        self.lbl_stats.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; background: transparent;")
        srow.addWidget(self.lbl_stats)
        srow.addStretch(1)
        self.btn_web = QPushButton("Hugging Face で開く ↗")
        self.btn_web.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_web.setStyleSheet(LINK_BTN_QSS)
        self.btn_web.clicked.connect(self._open_web)
        srow.addWidget(self.btn_web)
        sv.addLayout(srow)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet("background-color: #2a2c35; border: none;")
        sv.addWidget(line)
        self.specs_host = QWidget()
        self.specs_host.setStyleSheet("background: transparent;")
        self.specs_layout = QHBoxLayout(self.specs_host)
        self.specs_layout.setContentsMargins(0, 0, 0, 0)
        self.specs_layout.setSpacing(34)
        sv.addWidget(self.specs_host)
        self.badges_host = QWidget()
        self.badges_host.setStyleSheet("background: transparent;")
        self.badges_layout = QHBoxLayout(self.badges_host)
        self.badges_layout.setContentsMargins(0, 0, 0, 0)
        self.badges_layout.setSpacing(8)
        sv.addWidget(self.badges_host)
        cv.addWidget(summary)

        # ② ダウンロードカード（この画面の主役。枠をアクセント色にする）
        dl_card = _card(main=True)
        dv = QVBoxLayout(dl_card)
        dv.setContentsMargins(16, 12, 16, 14)
        dv.setSpacing(10)
        dv.addWidget(_section_label("ダウンロード"))
        self.quant_combo = QComboBox()
        self.quant_combo.setStyleSheet(INPUT_QSS)
        self.quant_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.quant_combo.setMinimumContentsLength(12)
        self.quant_combo.view().setMinimumWidth(460)
        self.quant_combo.currentIndexChanged.connect(lambda _: self._refresh_download_ui())
        guard_wheel(self.quant_combo)
        dv.addWidget(self.quant_combo)

        self.chk_mmproj = QCheckBox("")
        style_checkbox(self.chk_mmproj, font_px=12)
        self.chk_mmproj.setChecked(True)
        self.chk_mmproj.toggled.connect(lambda _: self._refresh_download_ui())
        dv.addWidget(self.chk_mmproj)

        self.btn_download = QPushButton("⬇ ダウンロード")
        self.btn_download.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_download.setStyleSheet(PRIMARY_BTN_QSS)
        self.btn_download.clicked.connect(self.on_download_clicked)
        dv.addWidget(self.btn_download)

        self.progress_box = QWidget()
        self.progress_box.setStyleSheet("background: transparent;")
        pv = QVBoxLayout(self.progress_box)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(6)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setStyleSheet(BAR_QSS)
        pv.addWidget(self.progress_bar)
        prow = QHBoxLayout()
        self.lbl_progress = QLabel("")
        self.lbl_progress.setStyleSheet(f"color: {CLR_TEXT}; font-size: 12px; background: transparent;")
        prow.addWidget(self.lbl_progress, stretch=1)
        self.btn_cancel = QPushButton("中止")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setStyleSheet(CANCEL_BTN_QSS)
        self.btn_cancel.clicked.connect(self.cancel_download)
        prow.addWidget(self.btn_cancel)
        pv.addLayout(prow)
        dv.addWidget(self.progress_box)

        self.lbl_dl_hint = QLabel("")
        self.lbl_dl_hint.setWordWrap(True)
        self.lbl_dl_hint.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; background: transparent;")
        dv.addWidget(self.lbl_dl_hint)
        cv.addWidget(dl_card)

        # ③ README（開いた状態）④ 同じ作者の他のモデル（閉じた状態）: どちらも見出しで開閉
        self.readme_fold = FoldCard("README", expanded=True)
        self.readme_view = AutoHeightBrowser()
        self.readme_fold.body_layout.addWidget(self.readme_view)
        cv.addWidget(self.readme_fold)

        self.more_fold = FoldCard("その他のモデル", expanded=False)
        self.more_box = self.more_fold.body_layout
        cv.addWidget(self.more_fold)
        cv.addStretch(1)

        self.detail_scroll.setWidget(content)
        self.right_stack.addWidget(self.detail_scroll)
        rv.addWidget(self.right_stack, stretch=1)
        return right

    # ------------------------------------------------------------------ スレッド管理
    def _start(self, worker: QThread) -> None:
        self._registry.add(worker)
        worker.finished.connect(lambda w=worker: self._registry.discard(w))
        worker.start()

    def _run(self, kind: str, func, *args) -> None:
        token = self._tokens.get(kind, 0) + 1
        self._tokens[kind] = token       # 古い要求の結果は、番号が合わないので無視される
        worker = FetchWorker(kind, token, func, *args)
        worker.done.connect(self._on_fetch_done)
        worker.failed.connect(self._on_fetch_failed)
        self._start(worker)

    # ------------------------------------------------------------------ 検索・一覧
    def activate(self):
        """画面を開いたとき。初回だけ人気のモデルを読み込む"""
        if not self._loaded_once:
            self._loaded_once = True
            self.start_search()

    def start_search(self):
        self._search_timer.stop()
        self._last_query = self.search_box.text().strip()
        sort = self.sort_combo.currentData() or ""
        self.lbl_list_title.setText("検索結果" if self._last_query else ("話題のモデル" if not sort else "モデル一覧"))
        self._set_list_state("🔎 検索中…")
        self._run("search", hf_hub.search_repos, self._last_query, sort)
        token = self._tokens["search"]
        QTimer.singleShot(25000, lambda: self._search_watchdog(token))

    def _search_watchdog(self, token: int):
        """応答が長く返らないとき、「検索中…」のまま止まって見えないよう理由を表示する"""
        if token == self._tokens.get("search") and self.lbl_list_state.text().startswith(("🔎", "検索中")):
            self._set_list_state(
                "⚠ Hugging Face からの応答がありません。ネットワーク（プロキシ・VPN・ファイアウォール）を確認し、"
                "⟳ で再試行してください。詳細は app_data/logs/app.log にあります。"
            )

    def _set_list_state(self, text: str):
        self.lbl_list_state.setText(text)
        self.lbl_list_state.setVisible(bool(text))

    def _populate_results(self, results: List[hf_hub.RepoSummary]):
        current = self.detail.repo_id if self.detail else None
        self._busy_list = True
        self._rows = {}
        try:
            self.result_list.clear()
            for s in results:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, s.repo_id)
                item.setToolTip(s.repo_id)
                row = ResultRow(s)
                row.set_verified(bool(hf_hub.cached_verified(s.author)))
                row.clicked.connect(lambda it=item: self.result_list.setCurrentItem(it))
                item.setSizeHint(QSize(0, row.sizeHint().height()))
                self.result_list.addItem(item)
                self.result_list.setItemWidget(item, row)
                self._rows.setdefault(s.author, []).append(row)
                if s.repo_id == current:
                    self.result_list.setCurrentItem(item)
        finally:
            self._busy_list = False
        self._sync_row_selection()
        base = "検索結果" if self._last_query else "話題のモデル"
        if not self._last_query and self.sort_combo.currentData():
            base = "モデル一覧"
        self.lbl_list_title.setText(f"{base}（{len(results)}件）")
        self._set_list_state("" if results else "該当する GGUF モデルが見つかりませんでした。別の検索語をお試しください。")
        need = [a for a in self._rows if hf_hub.cached_verified(a) is None]
        if need:
            self._run("verified_list", hf_hub.fetch_verified, need)

    def _apply_verified(self, mapping: Dict[str, bool]):
        for author, ok in mapping.items():
            for row in self._rows.get(author, []):
                row.set_verified(ok)
        if self.detail and self.detail.author in mapping:
            self.lbl_verified.setVisible(mapping[self.detail.author])

    def _sync_row_selection(self):
        """選択中の行だけを青く塗る（一覧の標準の選択表示は使わず、行の枠で表現する）"""
        current = self.result_list.currentRow()
        for i in range(self.result_list.count()):
            row = self.result_list.itemWidget(self.result_list.item(i))
            if isinstance(row, ResultRow):
                row.set_selected(i == current)

    def _on_list_item_changed(self, item, _previous):
        self._sync_row_selection()
        if self._busy_list or item is None:
            return
        repo_id = item.data(Qt.ItemDataRole.UserRole)
        if repo_id and not (self.detail and self.detail.repo_id == repo_id):
            self.show_repo(str(repo_id))

    # ------------------------------------------------------------------ 詳細
    def show_repo(self, repo_id: str):
        self.detail = None
        self._dl_notice = ""
        self.lbl_title.setText(repo_id)
        self.btn_copy.show()
        self.lbl_verified.setVisible(bool(hf_hub.cached_verified(repo_id.split("/")[0])))
        self.lbl_placeholder.setText("⏳ 読み込み中…")
        self.right_stack.setCurrentWidget(self.lbl_placeholder)
        self.readme_view.setHtml(f'<p style="color: {CLR_SUBTEXT};">読み込み中…</p>')
        _clear_layout(self.more_box)
        self.more_fold.hide()
        self._run("detail", hf_hub.get_repo, repo_id)
        self._run("readme", _fetch_readme_html, repo_id)
        self._run("more", hf_hub.more_from_author, repo_id.split("/")[0], repo_id)

    def _on_fetch_done(self, kind: str, token: int, result: Any):
        if token != self._tokens.get(kind):
            return
        if kind == "search":
            self._populate_results(result)
        elif kind == "detail":
            self._fill_detail(result)
        elif kind == "readme":
            body = result or f'<p style="color: {CLR_SUBTEXT};">（README はありません）</p>'
            self.readme_view.setHtml(f'<div style="color: {CLR_TEXT};">{body}</div>')
        elif kind == "more":
            self._fill_more(result)
        elif kind.startswith("verified"):
            self._apply_verified(result)

    def _on_fetch_failed(self, kind: str, token: int, message: str):
        if token != self._tokens.get(kind):
            return
        if kind == "search":
            self._set_list_state(f"⚠ {message}")
        elif kind == "detail":
            self.lbl_placeholder.setText(f"⚠ {message}")
            self.right_stack.setCurrentWidget(self.lbl_placeholder)
        elif kind == "readme":
            self.readme_view.setHtml(f'<p style="color: {CLR_SUBTEXT};">README を取得できませんでした。</p>')

    @staticmethod
    def _badge(text: str, fg: str, bg: str, tip: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {fg}; border-radius: 10px; "
            "padding: 3px 12px; font-size: 12px; font-weight: bold; }"
        )
        lbl.setToolTip(rich_tip(tip))
        return lbl

    def _fill_detail(self, d: hf_hub.RepoDetail):
        self.detail = d
        self.lbl_title.setText(d.repo_id)
        self.btn_copy.show()
        ago = hf_hub.relative_time_ja(d.last_modified)
        stats = f"⬇ {d.downloads:,}　　☆ {d.likes:,}"
        if ago:
            stats += f"　　🕒 {ago}に更新"
        self.lbl_stats.setText(stats)

        _clear_layout(self.specs_layout)
        specs = []
        if d.params:
            specs.append(("パラメータ数", hf_hub.format_params(d.params)))
        if d.architecture:
            specs.append(("アーキテクチャ", d.architecture))
        if d.context_length:
            specs.append(("コンテキスト長", f"{d.context_length:,}"))
        if d.license:
            specs.append(("ライセンス", d.license))
        for key, value in specs:
            self.specs_layout.addWidget(_spec_tile(key, value))
        self.specs_layout.addStretch(1)
        self.specs_host.setVisible(bool(specs))

        _clear_layout(self.badges_layout)
        if d.mmprojs:
            self.badges_layout.addWidget(self._badge(
                "👁 Vision", "#e8b84a", "#2d2a1a", "mmproj ファイルがあり、画像入力に対応しています（画像を添付すると自動で切り替わります）"))
        elif d.supports_vision:
            self.badges_layout.addWidget(self._badge(
                "👁 Vision（mmproj なし）", "#9a9ca8", "#25262d",
                "画像対応モデルですが、このリポジトリには mmproj がありません。画像入力には mmproj-*.gguf を同じフォルダへ別途配置してください"))
        if d.supports_thinking:
            self.badges_layout.addWidget(self._badge(
                "🧠 Reasoning", "#4ade80", "#12261a", "チャットテンプレートが <think> を扱うため、思考モデルとして動作します"))
        has_badges = self.badges_layout.count() > 0
        self.badges_layout.addStretch(1)
        self.badges_host.setVisible(has_badges)

        self.quant_combo.blockSignals(True)
        self.quant_combo.clear()
        for i, f in enumerate(d.files):
            label = f"{f.quant or '-'}  ·  {hf_hub.format_size(f.size)}  ·  {f.name}"
            if f.is_split:
                label += f"  （{len(f.parts)} 分割）"
            self.quant_combo.addItem(label, userData=i)
        if d.files:
            self.quant_combo.setCurrentIndex(hf_hub.recommended_index(d.files))
        self.quant_combo.blockSignals(False)

        mm = hf_hub.pick_mmproj(d.mmprojs)
        self.chk_mmproj.blockSignals(True)
        self.chk_mmproj.setChecked(True)
        self.chk_mmproj.blockSignals(False)
        self.chk_mmproj.setVisible(mm is not None)
        if mm is not None:
            self.chk_mmproj.setText(f"画像入力用の mmproj も一緒に取得（{mm.name}・{hf_hub.format_size(mm.size)}）")
            self.chk_mmproj.setToolTip(rich_tip(
                "画像入力にはモデルと同じフォルダの mmproj-*.gguf が必要です。\n"
                "チェックを外すと、テキスト専用として使えます（後から追加も可能）。"))

        verified = hf_hub.cached_verified(d.author)
        self.lbl_verified.setVisible(bool(verified))
        if verified is None:
            self._run("verified_detail", hf_hub.fetch_verified, [d.author])
        self.more_fold.set_title(f"{d.author} のその他のモデル")
        self._refresh_download_ui()
        self.right_stack.setCurrentWidget(self.detail_scroll)
        bar = self.detail_scroll.verticalScrollBar()
        if bar is not None:
            bar.setValue(0)

    def _fill_more(self, repos: List[hf_hub.RepoSummary]):
        _clear_layout(self.more_box)
        self.more_fold.setVisible(bool(repos))
        for s in repos:
            row = ResultRow(s)
            row.set_verified(bool(hf_hub.cached_verified(s.author)))
            row.clicked.connect(lambda rid=s.repo_id: self._open_repo(rid))
            self.more_box.addWidget(row)

    def _open_repo(self, repo_id: str):
        self._busy_list = True
        self.result_list.setCurrentItem(None)
        self.result_list.clearSelection()
        self._busy_list = False
        self._sync_row_selection()
        self.show_repo(repo_id)

    # ------------------------------------------------------------------ ダウンロード
    def _selected_file(self) -> Optional[hf_hub.GgufFile]:
        idx = self.quant_combo.currentData()
        if self.detail and isinstance(idx, int) and 0 <= idx < len(self.detail.files):
            return self.detail.files[idx]
        return None

    def _build_items(self) -> List[hf_hub.DownloadItem]:
        gf = self._selected_file()
        if not self.detail or gf is None:
            return []
        mm = hf_hub.pick_mmproj(self.detail.mmprojs) if (not self.chk_mmproj.isHidden() and self.chk_mmproj.isChecked()) else None
        try:
            return hf_hub.plan_downloads(self.models_dir, self.detail.repo_id, gf, mm)
        except hf_hub.HubError as e:
            logger.warning("ダウンロード計画を作れません: %s", e)
            return []

    def _refresh_download_ui(self):
        d = self.detail
        gf = self._selected_file()
        has_files = bool(d and gf)
        downloading_here = bool(self.dl_worker and d and self._dl_repo == d.repo_id)
        self.quant_combo.setVisible(has_files)
        self.quant_combo.setEnabled(not downloading_here)
        self.chk_mmproj.setEnabled(not downloading_here)
        self.progress_box.setVisible(downloading_here)
        self.btn_download.setVisible(has_files and not downloading_here)
        if not has_files:
            self.chk_mmproj.hide()
            self.lbl_dl_hint.setText("このリポジトリには、ダウンロードできる GGUF ファイルがありません"
                                     "（分割ファイルが欠けている、または対応していない形式です）。")
            return
        if downloading_here:
            self.lbl_dl_hint.setText("")
            return
        items = self._build_items()
        remaining = [i for i in items if not hf_hub.item_complete(i)]
        folder = f"models/{d.author}/{d.name}/"
        if self.dl_worker:
            self.btn_download.setEnabled(False)
            self.btn_download.setText("他のモデルをダウンロード中…")
            self.lbl_dl_hint.setText(self._dl_notice or "")
        elif not remaining:
            self.btn_download.setEnabled(False)
            self.btn_download.setText("✔ ダウンロード済み")
            self.lbl_dl_hint.setText(self._dl_notice or f"{folder} に保存済みです。左の「モデルの選択」から選べます。")
        else:
            self.btn_download.setEnabled(True)
            self.btn_download.setText(f"⬇ ダウンロード  {hf_hub.format_size(sum(i.size for i in remaining))}")
            self.lbl_dl_hint.setText(self._dl_notice or f"保存先: {folder}（中断しても、再度押すと続きから再開します）")

    def on_download_clicked(self):
        if self.dl_worker is not None or not self.detail:
            return
        items = self._build_items()
        if not items or all(hf_hub.item_complete(i) for i in items):
            return
        self._dl_notice = ""
        self._dl_repo = self.detail.repo_id
        self._dl_main = items[0].dest
        worker = DownloadWorker(items)
        worker.progress.connect(self._on_dl_progress)
        worker.completed.connect(self._on_dl_completed)
        worker.cancelled.connect(self._on_dl_cancelled)
        worker.failed.connect(self._on_dl_failed)
        self.dl_worker = worker
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.lbl_progress.setText("⏳ 接続中…")
        self.btn_cancel.setEnabled(True)
        self._refresh_download_ui()
        self._start(worker)

    def cancel_download(self):
        if self.dl_worker:
            self.dl_worker.stop()
            self.btn_cancel.setEnabled(False)
            self.lbl_progress.setText("中止しています…")

    def _on_dl_progress(self, done: float, total: float, speed: float):
        if total > 0:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(done / total * 1000))
            text = f"⬇ {hf_hub.format_size(done)} / {hf_hub.format_size(total)}  ·  {done / total * 100:.0f}%"
            if speed > 0:
                text += f"  ·  {hf_hub.format_size(speed)}/s"
                eta = (total - done) / speed
                text += f"  ·  残り約 {int(eta // 60)}分" if eta >= 60 else f"  ·  残り約 {int(eta)}秒"
        else:
            self.progress_bar.setRange(0, 0)
            text = f"⬇ {hf_hub.format_size(done)}"
        self.lbl_progress.setText(text)

    def _end_download(self):
        self.dl_worker = None
        self._dl_repo = None
        self._refresh_download_ui()

    def _on_dl_completed(self):
        rel = os.path.relpath(self._dl_main, self.models_dir).replace("\\", "/")
        self._dl_notice = ""
        self._end_download()
        self.models_changed.emit(rel)

    def _on_dl_cancelled(self):
        self._dl_notice = "中止しました。途中まで保存してあるので、もう一度押すと続きから再開します。"
        self._end_download()

    def _on_dl_failed(self, message: str):
        self._dl_notice = ""
        self._end_download()
        QMessageBox.warning(self, "ダウンロードに失敗しました", message)

    # ------------------------------------------------------------------ その他
    def _copy_repo_id(self):
        if self.detail:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(self.detail.repo_id)
            QToolTip.showText(self.cursor().pos(), "📋 リポジトリ名をコピーしました", self)

    def _open_web(self):
        if self.detail:
            QDesktopServices.openUrl(QUrl(f"{hf_hub.HF_BASE}/{self.detail.repo_id}"))