import datetime
import html
import logging
import os
import re
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, QThread, QTimer, Qt, pyqtSignal, QUrl
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

import attachments
import future_fx
import gguf_meta
import llm_engine
import rag_index
import rag_store
import storage
import theme_manager
from chat_view import ChatView
from latex_render import convert_inline_math
from markdown_render import (
    extract_code_blocks,
    parse_think_content,
    split_blocks,
    strip_markdown,
)

logger = logging.getLogger(__name__)

# --- モダンカラーパレット ---
CLR_BG = "#1c1d22"              # メイン背景 (チャットエリア)
CLR_SIDEBAR = "#121317"         # サイドバー背景
CLR_TEXT = "#e3e4e9"            # メインテキスト
CLR_SUBTEXT = "#9a9ca8"         # サブテキスト・時間
CLR_USER_BUBBLE = "#5b63f0"     # ユーザーバブル (アクセントブルー)
CLR_AI_BUBBLE = "#25262d"       # AIバブル
CLR_INPUT_BG = "#25262d"        # 入力エリア背景
CLR_INPUT_BORDER = "#363842"    # 入力エリア枠線
CLR_WARNING = "#e8b84a"         # 警告色
CLR_STOP_BTN = "#e5484d"        # 中断ボタン (アクセントレッド)

INPUT_QSS = f"""
    QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
        background-color: {CLR_INPUT_BG};
        color: {CLR_TEXT};
        border: 1px solid {CLR_INPUT_BORDER};
        border-radius: 8px;
        padding: 5px 10px;
        font-size: 13px;
        selection-background-color: {CLR_USER_BUBBLE};
    }}
    QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QLineEdit:hover {{ border-color: {CLR_USER_BUBBLE}; }}
    QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {{ border-color: {CLR_USER_BUBBLE}; }}
    QComboBox::drop-down {{ border: none; }}
    QComboBox QAbstractItemView {{
        background-color: {CLR_SIDEBAR}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER};
        selection-background-color: #2d2f38; selection-color: #ffffff; outline: 0; padding: 4px;
    }}
"""
TOOL_BTN_QSS = f"""
    QPushButton {{
        background-color: {CLR_INPUT_BG};
        color: {CLR_TEXT};
        border: 1px solid {CLR_INPUT_BORDER};
        border-radius: 8px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{ background-color: #2d2f38; border-color: {CLR_USER_BUBBLE}; }}
    QPushButton:pressed {{ background-color: #202127; }}
"""
LOAD_BTN_QSS = TOOL_BTN_QSS + "QPushButton:disabled { color: #80828f; }"
# サイドバーの大ボタン（新しいチャット / プロジェクト）: 同じ形・同じ高さにそろえ、どちらか一方だけが目立たないようにする
SIDEBAR_BTN_QSS = f"""
    QPushButton {{
        background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER};
        border-radius: 10px; font-weight: bold; font-size: 13px; text-align: left; padding: 0px 14px;
    }}
    QPushButton:hover {{ background-color: #262a5e; border-color: {CLR_USER_BUBBLE}; color: #ffffff; }}
"""
SIDEBAR_ACCENT_BTN_QSS = SIDEBAR_BTN_QSS + f"""
    QPushButton {{ background-color: #20245a; border-color: #3d44ad; text-align: center; }}
    QPushButton:hover {{ background-color: #2c3282; border-color: {CLR_USER_BUBBLE}; }}
"""
# 入力欄の「＋」ボタン（角丸の四角。ホバーで青）
ATTACH_BTN_QSS = f"""
    QPushButton {{ background-color: #2d2f38; color: {CLR_TEXT}; border: 1px solid #3d404c;
                   border-radius: 12px; font-size: 22px; font-weight: bold; }}
    QPushButton:hover {{ background-color: #262a5e; border-color: {CLR_USER_BUBBLE}; color: #ffffff; }}
    QPushButton:disabled {{ color: #5a5c68; }}
"""
MENU_QSS = """
    QMenu { background-color: #121317; color: #e3e4e9; border: 1px solid #363842; border-radius: 8px; padding: 6px; }
    QMenu::item { padding: 7px 20px; border-radius: 6px; }
    QMenu::item:selected { background-color: #262a5e; color: #ffffff; }
    QMenu::item:disabled { color: #5a5c68; }
    QMenu::separator { height: 1px; background: #363842; margin: 4px 8px; }
"""
DIALOG_QSS = f"""
    QDialog {{ background-color: {CLR_BG}; }}
    QLabel {{ color: {CLR_TEXT}; }}
    QCheckBox {{ color: {CLR_TEXT}; }}
    QTextEdit {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT};
                 border: 1px solid {CLR_INPUT_BORDER}; border-radius: 6px; font-size: 13px; }}
    QPushButton {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT};
                   border: 1px solid {CLR_INPUT_BORDER}; border-radius: 6px; padding: 6px 16px; }}
    QPushButton:hover {{ background-color: #2d2f38; }}
"""


RADIO_QSS = f"""
    QRadioButton {{ color: {CLR_TEXT}; font-size: 15px; font-weight: bold; spacing: 10px; background: transparent; }}
    QRadioButton::indicator {{ width: 22px; height: 22px; border-radius: 3px; border: 1px solid #3d404c; background-color: {CLR_INPUT_BORDER}; }}
    QRadioButton::indicator:hover {{ border-color: {CLR_USER_BUBBLE}; }}
    QRadioButton::indicator:checked {{ background-color: {CLR_USER_BUBBLE}; border-color: {CLR_USER_BUBBLE}; }}
"""


CHIP_QSS = f"""
    QPushButton {{
        background-color: {CLR_INPUT_BG}; color: {CLR_TEXT};
        border: 1px solid {CLR_INPUT_BORDER}; border-radius: 12px; padding: 4px 12px; font-size: 12px;
    }}
    QPushButton:hover {{ background-color: #262a5e; border-color: {CLR_USER_BUBBLE}; }}
"""


def _pair(label: QLabel, widget: QWidget) -> QWidget:
    """ラベルと入力部品を一組にする（ツールバーが折り返してもラベルだけ離れない）"""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    lay.addWidget(label)
    lay.addWidget(widget)
    return box


def rich_tip(text: str) -> str:
    """長い説明を自動で折り返すツールチップ（リッチテキスト）にする"""
    return "<p style='margin: 0;'>" + html.escape(text).replace("\n", "<br>") + "</p>"


def _make_mem_label() -> QLabel:
    lbl = QLabel("")
    lbl.setWordWrap(True)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setStyleSheet(
        f"color: {CLR_SUBTEXT}; font-size: 11px; background-color: #0e0f12; "
        f"border: 1px solid {CLR_INPUT_BORDER}; border-radius: 8px; padding: 6px 10px;"
    )
    lbl.hide()
    return lbl


def _set_mem(lbl: QLabel, text: str) -> None:
    """メモリ見積りは RAM / VRAM の 1 行だけを表示し、内訳と注意書きはホバーで見せる"""
    lines = text.split("\n") if text else []
    lbl.setText("📊 " + lines[1] if len(lines) > 1 else "")
    lbl.setToolTip(rich_tip(text) if text else "")
    lbl.setVisible(bool(text))


def _gb(n: float) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


def memory_note(model_path: Optional[str], values: Dict[str, Any]) -> str:
    """Ctx・GPU Layers から予想されるメモリ消費の説明文を作る"""
    if not model_path:
        return ""
    full = os.path.join(storage.MODELS_DIR, model_path)
    try:
        size = os.path.getsize(full)
    except OSError:
        return ""
    ck, cv = str(values.get("cache_type_k") or ""), str(values.get("cache_type_v") or "")
    est = gguf_meta.estimate_memory(
        gguf_meta.read_gguf_meta(full), size, int(values.get("n_ctx", 4096)), int(values.get("n_gpu_layers", 0)), ck, cv,
        bool(values.get("offload_kqv", True)),
    )
    lines = [
        "📊 予想メモリ消費（概算）",
        f"RAM ≈ {_gb(est['ram'])}　/　VRAM ≈ {_gb(est['vram'])}",
    ]
    if est["kv"] is not None:
        kv_tag = f"（K:{ck.upper() or 'F16'} / V:{cv.upper() or 'F16'}）" if (ck or cv) else ""
        lines.append(
            f"内訳: モデル {_gb(est['weights'])} ・ KVキャッシュ {_gb(est['kv'])}{kv_tag} ・ 作業領域 約{_gb(est['overhead'])}"
        )
    else:
        lines.append(f"内訳: モデル {_gb(est['weights'])} ・ 作業領域 約{_gb(est['overhead'])}（このモデルの KV キャッシュは見積れません）")
    lines.append("※ 画像入力(mmproj)・OS・他のアプリは含みません。実測と大きくずれることがあります。")
    return "\n".join(lines)


def _make_label(text: str, left_margin: int = 10) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color: {CLR_SUBTEXT}; font-weight: bold; font-size: 12px; margin-left: {left_margin}px;"
    )
    return lbl


# モデルごとの既定値として管理する項目（設定画面で編集）。チャット側ではこれを上書きできる
# 詳細設定: 設定画面のモデル別既定値でのみ変更できる（チャットのヘッダー・チャット設定・プロジェクト設定には出さない）
ADVANCED_KEYS = (
    "n_threads", "n_batch", "n_ubatch", "rope_freq_base", "rope_freq_scale",
    "offload_kqv", "use_mlock", "use_mmap", "flash_attn", "seed",
    "reasoning_budget_message", "chat_template",
)
MODEL_SETTING_KEYS = (
    "n_ctx", "temperature", "top_p", "top_k", "min_p", "repeat_penalty",
    "n_gpu_layers", "cache_type_k", "cache_type_v", "enable_thinking", "max_think_tokens", "system_prompt",
) + ADVANCED_KEYS
THINK_KEYS = ("enable_thinking", "max_think_tokens", "reasoning_budget_message")   # 思考モデルのときだけ表示する項目
WIDE_KEYS = ("system_prompt", "chat_template")   # ラベルの下に、幅いっぱいの入力欄を置く項目
OVERRIDE_LABELS = {
    "n_ctx": "Ctx", "temperature": "Temp", "top_p": "Top-P", "top_k": "Top-K", "min_p": "Min-P",
    "repeat_penalty": "Repeat", "n_gpu_layers": "GPU Layers",
    "cache_type_k": "Kキャッシュ量子化", "cache_type_v": "Vキャッシュ量子化",
    "enable_thinking": "思考", "max_think_tokens": "最大思考トークン数",
    "system_prompt": "システムプロンプト",
}
PARAM_LABELS = {
    "n_ctx": "Ctx:", "temperature": "Temp:", "top_p": "Top-P:", "top_k": "Top-K:",
    "min_p": "Min-P:", "repeat_penalty": "Repeat:", "n_gpu_layers": "GPU Layers:",
    "cache_type_k": "K キャッシュ量子化タイプ:", "cache_type_v": "V キャッシュ量子化タイプ:",
    "enable_thinking": "思考:", "max_think_tokens": "最大思考トークン数:",
    "system_prompt": "システムプロンプト:",
    "n_threads": "CPU スレッド数:", "n_batch": "評価バッチサイズ (n_batch):", "n_ubatch": "物理バッチサイズ (n_ubatch):",
    "rope_freq_base": "RoPE 周波数ベース:", "rope_freq_scale": "RoPE 周波数スケール:",
    "offload_kqv": "KV キャッシュを GPU メモリにオフロード:", "use_mlock": "モデルをメモリに保持 (mlock):",
    "use_mmap": "mmap() で読み込む:", "flash_attn": "Flash Attention:", "seed": "Seed:",
    "reasoning_budget_message": "思考の上限に達したときのメッセージ:", "chat_template": "チャットテンプレート (Jinja2):",
}

# コンテキスト長の候補。モデルの学習時コンテキスト長（GGUF から検出）を上限にして絞り込む
CTX_STEPS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
DEFAULT_CTX_MAX = 131072     # モデルから検出できなかった場合の上限
DEFAULT_GPU_MAX = 999        # 同上（GPU レイヤー数）
# モデルに依存しない（数学的に決まる）サンプリング系の範囲: (最小, 最大)
FIXED_RANGES = {
    "temperature": (0.0, 2.0),
    "top_p": (0.01, 1.0),
    "top_k": (0, 200),
    "min_p": (0.0, 1.0),
    "repeat_penalty": (0.5, 2.0),
    "max_think_tokens": (0, 32768),
}
RANGED_KEYS = ("n_ctx", "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "n_gpu_layers", "max_think_tokens")
ATTACH_CTX_WARN_RATIO = 0.6   # 添付ファイルの推定トークン数が Ctx のこの割合を超えたら確認する

# RAG（資料検索）のグローバル設定（app_settings["rag"]）
RAG_SETTING_DEFAULTS: Dict[str, Any] = {
    "embed_model": "",       # 埋め込みモデル（models フォルダからの相対パス。空は未設定）
    "embed_gpu": False,      # 埋め込みに GPU を使うか
    "top_k": 6,              # 検索で使う上位の部分の数
    "auto_full": True,       # 資料が少ないときは検索せず全文を入れる
    "unload_gen": False,     # 処理の間は生成モデルを解放する（メモリ最優先・再ロードで遅くなる）
    "query_prefix": "",      # 空: モデル名から自動判定 / none: 付けない
    "doc_prefix": "",
}


def coerce_rag_settings(raw: Any) -> Dict[str, Any]:
    """保存された RAG 設定を想定の型へ整える（壊れた値は既定値へ戻す）"""
    src = raw if isinstance(raw, dict) else {}
    out = dict(RAG_SETTING_DEFAULTS)
    for key, default in RAG_SETTING_DEFAULTS.items():
        if key not in src:
            continue
        try:
            if isinstance(default, bool):
                out[key] = bool(src[key])
            elif isinstance(default, int):
                out[key] = int(src[key])
            else:
                out[key] = str(src[key])
        except (TypeError, ValueError):
            pass
    out["top_k"] = min(max(out["top_k"], 1), 20)
    return out


def coerce_setting(key: str, value: Any) -> Any:
    """設定値を既定値と同じ型へ変換する（手編集などで壊れた値は既定値へ戻す）"""
    default = llm_engine.DEFAULT_CONFIG[key]
    if key in ("cache_type_k", "cache_type_v"):
        text = str(value or "").strip().lower()
        return text if text in llm_engine.CACHE_TYPES else ""   # 不正な値は「変更しない」へ戻す
    try:
        if isinstance(default, bool):
            return bool(value)
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        return default


def ctx_choices(meta: Optional["gguf_meta.ModelMeta"]) -> List[int]:
    """モデルごとに選べるコンテキスト長の一覧（学習時コンテキスト長を超えないもの）"""
    hi = meta.n_ctx_train if meta and meta.n_ctx_train else DEFAULT_CTX_MAX
    choices = [v for v in CTX_STEPS if v <= hi]
    if hi not in choices:
        choices.append(hi)
    return sorted(choices)


def setting_range(key: str, meta: Optional["gguf_meta.ModelMeta"]) -> tuple:
    """設定項目の (最小, 最大)。Ctx と GPU Layers だけモデルのヘッダから検出した値で変わる"""
    if key == "n_ctx":
        choices = ctx_choices(meta)
        return choices[0], choices[-1]
    if key == "n_gpu_layers":
        hi = meta.max_gpu_layers if meta and meta.max_gpu_layers else DEFAULT_GPU_MAX
        return -1, hi
    return FIXED_RANGES[key]


def clamp_setting(key: str, value: Any, meta: Optional["gguf_meta.ModelMeta"]) -> Any:
    """値をそのモデルで設定できる範囲に収める"""
    lo, hi = setting_range(key, meta)
    clamped = min(max(value, lo), hi)
    return round(float(clamped), 2) if isinstance(clamped, float) else int(clamped)


def range_note(meta: Optional["gguf_meta.ModelMeta"]) -> str:
    """検出結果の説明文（つまみの範囲の根拠を利用者に見せる）"""
    if meta is None or (meta.n_ctx_train is None and meta.n_layers is None):
        return "モデルのファイルから範囲を検出できませんでした。標準の範囲を表示しています。"
    parts = []
    if meta.architecture:
        parts.append(f"種類 {meta.architecture}")
    if meta.n_ctx_train:
        parts.append(f"学習時コンテキスト長 {meta.n_ctx_train:,}")
    if meta.n_layers:
        parts.append(f"レイヤー数 {meta.n_layers}")
    text = "検出: " + " / ".join(parts)
    rec = "、".join(f"{OVERRIDE_LABELS[k]} {v:g}" for k, v in meta.recommended.items() if k in OVERRIDE_LABELS)
    if rec:
        text += f"\nモデル作者の推奨値: {rec}"
    return text


class GripHandle(QSplitterHandle):
    """境目の中央に小さなつまみ（角丸の短い線）を描く分割ハンドル。ホバーでわずかに明るくなる"""

    def paintEvent(self, event):  # pylint: disable=invalid-name
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme_manager.qcolor("#6b6e80" if self.underMouse() else "#3a3d49"))
        w, h = 44, 4
        painter.drawRoundedRect(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), 2, 2)
        painter.end()

    def enterEvent(self, event):  # pylint: disable=invalid-name
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):  # pylint: disable=invalid-name
        self.update()
        super().leaveEvent(event)


class GripSplitter(QSplitter):
    def createHandle(self):  # pylint: disable=invalid-name
        return GripHandle(self.orientation(), self)


class WheelGuard(QObject):
    """フォーカスの無いスライダー・数値入力・コンボボックスへのホイール操作を無効化する。

    スクロール中に値が勝手に変わるのを防ぐ。イベントは親（スクロール領域）へ渡すので、ページは普通にスクロールできる。
    QSlider はフォーカスがあっても常に無効（つまみのドラッグ・クリック・キー操作で変更する）。
    """

    def eventFilter(self, obj, event):  # pylint: disable=invalid-name
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QWidget):
            if isinstance(obj, QSlider) or not obj.hasFocus():
                event.ignore()
                return True
        return super().eventFilter(obj, event)


_WHEEL_GUARD: Optional[WheelGuard] = None


def guard_wheel(*widgets: QWidget) -> None:
    global _WHEEL_GUARD  # pylint: disable=global-statement
    if _WHEEL_GUARD is None:
        _WHEEL_GUARD = WheelGuard()
    for w in widgets:
        w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)   # ホイールだけではフォーカスを奪わない
        w.installEventFilter(_WHEEL_GUARD)


def render_icon(directory: str, name: str, size: int, draw) -> str:
    """アイコンを 1x と 2x（@2x）で書き出し、1x のパスを返す。draw(painter) は size×size の座標系で描く"""
    for scale, suffix in ((1, ""), (2, "@2x")):
        pm = QPixmap(size * scale, size * scale)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        draw(painter)
        painter.end()
        if not pm.save(os.path.join(directory, f"{name}{suffix}.png"), "PNG"):
            raise OSError(os.path.join(directory, f"{name}{suffix}.png"))
    return os.path.join(directory, f"{name}.png").replace("\\", "/")


_SPIN_QSS = ""


def spin_button_qss() -> str:
    """数値入力の ▲▼ ボタンを明示的に定義する。

    パディング付きの QSS だけだと、Qt が計算するボタンの当たり判定がずれて下ボタンが反応しないことがある。
    ボタン領域と矢印画像（実行時に生成）を指定して、見た目と当たり判定を一致させる。
    """
    global _SPIN_QSS  # pylint: disable=global-statement
    if _SPIN_QSS:
        return _SPIN_QSS
    icons: Dict[str, str] = {}
    try:
        icon_dir = os.path.join(storage.DATA_DIR, "icons")
        os.makedirs(icon_dir, exist_ok=True)
        for name, up in (("up", True), ("down", False)):
            def draw(p, up=up):
                pen = QPen(QColor("#b4b4be"), 1.6)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen)
                pts = [QPointF(2, 6.5), QPointF(5, 3.5), QPointF(8, 6.5)] if up \
                    else [QPointF(2, 3.5), QPointF(5, 6.5), QPointF(8, 3.5)]
                p.drawPolyline(QPolygonF(pts))
            icons[name] = render_icon(icon_dir, f"spin_{name}", 10, draw)
    except OSError as e:
        logger.warning("スピンボタン画像を作れませんでした: %s", e)
        icons = {}
    arrows = ""
    if icons:
        arrows = (
            f'QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{icons["up"]}"); width: 10px; height: 10px; }}'
            f'QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{icons["down"]}"); width: 10px; height: 10px; }}'
        )
    _SPIN_QSS = f"""
        QSpinBox, QDoubleSpinBox {{ padding: 5px 26px 5px 8px; }}
        QSpinBox::up-button, QDoubleSpinBox::up-button {{
            subcontrol-origin: border; subcontrol-position: top right; width: 22px;
            background-color: #30323c; border-left: 1px solid {CLR_INPUT_BORDER};
            border-top-right-radius: 6px;
        }}
        QSpinBox::down-button, QDoubleSpinBox::down-button {{
            subcontrol-origin: border; subcontrol-position: bottom right; width: 22px;
            background-color: #30323c; border-left: 1px solid {CLR_INPUT_BORDER};
            border-top: 1px solid {CLR_INPUT_BORDER}; border-bottom-right-radius: 6px;
        }}
        QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
        QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background-color: #383a45; }}
        QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
        QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{ background-color: #3d404c; }}
        {arrows}
    """
    return _SPIN_QSS


class FlowLayout(QLayout):
    """幅に応じて折り返すレイアウト（ツールバーが狭いウィンドウでも潰れないようにする）"""

    def __init__(self, parent=None, hspacing: int = 8, vspacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._h = hspacing
        self._v = vspacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):  # pylint: disable=invalid-name
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):  # pylint: disable=invalid-name
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):  # pylint: disable=invalid-name
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def hasHeightForWidth(self):  # pylint: disable=invalid-name
        return True

    def heightForWidth(self, width):  # pylint: disable=invalid-name
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):  # pylint: disable=invalid-name
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):  # pylint: disable=invalid-name
        return self.minimumSize()

    def minimumSize(self):  # pylint: disable=invalid-name
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return QSize(size.width() + m.left() + m.right(), size.height() + m.top() + m.bottom())

    def _do_layout(self, rect, test_only: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = area.x(), area.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width()
            if next_x > area.right() + 1 and line_h > 0:
                x = area.x()
                y += line_h + self._v
                next_x = x + hint.width()
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x + self._h
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


SLIDER_QSS = f"""
    QSlider::groove:horizontal {{ height: 4px; background: #3a3c47; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {CLR_USER_BUBBLE}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: #f0f0f4; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
    QSlider::handle:horizontal:hover {{ background: #ffffff; }}
    QSlider::sub-page:horizontal:disabled {{ background: #3a3a44; }}
    QSlider::handle:horizontal:disabled {{ background: #80828f; }}
"""


class SliderField(QWidget):
    """つまみ（スライダー）+ 数値入力 + 範囲表示をまとめた入力部品。

    choices を渡すと離散値（コンテキスト長など）、渡さなければ step 刻みの連続値になる。
    範囲はモデルごとに set_range / set_choices で差し替えられる。
    """

    valueChanged = pyqtSignal(object)

    def __init__(self, minimum, maximum, step=1, decimals=0, choices=None, special_text="", parent=None):
        super().__init__(parent)
        self._decimals = decimals
        self._step = step
        self._min = minimum
        self._max = maximum
        self._special_text = special_text
        self._choices: Optional[List[int]] = sorted(set(choices)) if choices else None
        self._hint = ""
        self._base_tip = ""
        self._busy = False
        self._value: Any = self._choices[0] if self._choices else minimum

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setStyleSheet(SLIDER_QSS)
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.slider.setMinimumWidth(80)
        self.spin: Optional[QWidget] = None
        self.readout: Optional[QLabel] = None
        if self._choices is not None:
            self.readout = QLabel()
            self.readout.setFixedWidth(84)
            self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.readout.setStyleSheet(f"color: {CLR_TEXT}; font-size: 13px; font-weight: bold;")
        else:
            self.spin = QDoubleSpinBox() if decimals else QSpinBox()
            self.spin.setRange(minimum, maximum)
            self.spin.setSingleStep(step)
            if decimals:
                self.spin.setDecimals(decimals)
            if special_text:
                self.spin.setSpecialValueText(f"{special_text} ({minimum})")
            self.spin.setFixedWidth(132 if special_text else 96)   # 「無制限 (0)」などが切れないように
            self.spin.setStyleSheet(INPUT_QSS + spin_button_qss())
            self.spin.valueChanged.connect(self._on_spin)
        self.slider.valueChanged.connect(self._on_slider)
        guard_wheel(self.slider, *([self.spin] if self.spin is not None else []))

        self.range_label = QLabel()
        self.range_label.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 10px;")
        self.range_label.hide()   # 範囲の表示はホバー（ツールチップ）へ移した
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.slider, stretch=1)
        row.addWidget(self.spin if self.spin is not None else self.readout)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(row)
        layout.addWidget(self.range_label)

        self._rebuild_slider()
        self._apply(self._normalize(self._value), emit=False)

    # -- 内部 ---------------------------------------------------------------------
    def _fmt(self, value) -> str:
        if self._special_text and value == self._min:
            return f"{value}（{self._special_text}）"
        if self._choices is not None:
            return f"{int(value):,}"
        return f"{value:.{self._decimals}f}" if self._decimals else str(int(value))

    def _positions(self) -> int:
        if self._choices is not None:
            return max(0, len(self._choices) - 1)
        return max(0, int(round((self._max - self._min) / self._step)))

    def _pos_to_value(self, pos: int):
        if self._choices is not None:
            return self._choices[max(0, min(pos, len(self._choices) - 1))]
        value = self._min + pos * self._step
        return round(value, self._decimals) if self._decimals else int(round(value))

    def _value_to_pos(self, value) -> int:
        if self._choices is not None:
            return min(range(len(self._choices)), key=lambda i: abs(self._choices[i] - value))
        pos = int(round((value - self._min) / self._step))
        return max(0, min(pos, self._positions()))

    def _normalize(self, value):
        if self._choices is not None:
            value = int(value)
            if value not in self._choices:        # 範囲内の中間値（旧設定など）は、表示と実際の値がずれないよう選択肢に加える
                self._choices = sorted(set(self._choices + [value]))
                self._rebuild_slider()
            return value
        value = min(max(value, self._min), self._max)
        return round(float(value), self._decimals) if self._decimals else int(round(value))

    def _rebuild_slider(self):
        self._busy = True
        try:
            self.slider.setRange(0, self._positions())
            if self.spin is not None:
                self.spin.setRange(self._min, self._max)
        finally:
            self._busy = False
        text = f"範囲: {self._fmt(self._choices[0] if self._choices else self._min)} 〜 " \
               f"{self._fmt(self._choices[-1] if self._choices else self._max)}"
        self.range_label.setText(text + (f"　{self._hint}" if self._hint else ""))
        self._refresh_tip()

    def _apply(self, value, emit: bool):
        changed = value != self._value
        self._value = value
        self._busy = True
        try:
            self.slider.setValue(self._value_to_pos(value))
            if self.spin is not None:
                self.spin.setValue(value)
            if self.readout is not None:
                self.readout.setText(self._fmt(value))
        finally:
            self._busy = False
        if changed and emit:
            self.valueChanged.emit(value)

    def _on_slider(self, pos: int):
        if not self._busy:
            self._apply(self._pos_to_value(pos), emit=True)

    def _on_spin(self, value):
        if not self._busy:
            self._apply(self._normalize(value), emit=True)

    # -- 公開 API -------------------------------------------------------------------
    def value(self):
        return self._value

    def setValue(self, value):  # pylint: disable=invalid-name
        self._apply(self._normalize(value), emit=True)

    def set_range(self, minimum, maximum):
        self._min, self._max = minimum, maximum
        self._rebuild_slider()
        self._apply(self._normalize(self._value), emit=False)

    def set_choices(self, choices):
        """選択肢を差し替える。現在値が新しい範囲に無ければ最も近い選択肢へ寄せる（古い値を選択肢に再追加しない）"""
        self._choices = sorted(set(int(c) for c in choices))
        self._rebuild_slider()
        nearest = min(self._choices, key=lambda c: abs(c - int(self._value)))
        self._apply(nearest, emit=False)

    def set_hint(self, text: str):
        self._hint = text
        self._rebuild_slider()

    def setToolTip(self, text: str):  # pylint: disable=invalid-name
        self._base_tip = text
        self._refresh_tip()

    def _refresh_tip(self):
        """説明文 + 範囲（旧: 常時表示の範囲ラベル）を、つまみ・数値入力へのホバーで見せる"""
        parts = [self._base_tip] if self._base_tip else []
        parts.append(self.range_label.text())
        tip = rich_tip("\n".join(p for p in parts if p))
        QWidget.setToolTip(self, tip)
        self.slider.setToolTip(tip)
        if self.spin is not None:
            self.spin.setToolTip(tip)
        if self.readout is not None:
            self.readout.setToolTip(tip)


CACHE_TYPE_INFO = [
    # (値, 表示名, 説明)  品質が高い順。メモリ比は f16 に対する 1 要素あたりのバイト数の比
    ("q8_0", "Q8_0", "高品質・メモリ約 53%"),
    ("q5_1", "Q5_1", "メモリ約 38%"),
    ("q5_0", "Q5_0", "メモリ約 34%"),
    ("q4_1", "Q4_1", "メモリ約 31%"),
    ("q4_0", "Q4_0", "最小・メモリ約 28%"),
]
_CHECK_ICON: Optional[str] = None


def check_icon_url() -> str:
    """チェックボックスの ✓ 画像を実行時に生成してパスを返す（失敗時は空文字。✓ 無しでも青塗りで判別できる）"""
    global _CHECK_ICON  # pylint: disable=global-statement
    if _CHECK_ICON is not None:
        return _CHECK_ICON
    url = ""
    try:
        icon_dir = os.path.join(storage.DATA_DIR, "icons")
        os.makedirs(icon_dir, exist_ok=True)
        def draw(p):
            pen = QPen(QColor("#ffffff"), 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPolyline(QPolygonF([QPointF(3.2, 7.6), QPointF(5.9, 10.2), QPointF(10.8, 4.4)]))
        url = render_icon(icon_dir, "check", 14, draw)
    except OSError as e:
        logger.warning("チェック画像を作れませんでした: %s", e)
    _CHECK_ICON = url
    return url


def style_checkbox(box: QCheckBox, font_px: int = 13) -> None:
    """アプリ共通のチェックボックス外観（青塗り + ✓）"""
    icon = check_icon_url()
    checked_image = f'image: url("{icon}");' if icon else ""
    box.setCursor(Qt.CursorShape.PointingHandCursor)
    box.setStyleSheet(f"""
        QCheckBox {{ color: {CLR_TEXT}; font-size: {font_px}px; spacing: 6px; background: transparent; }}
        QCheckBox::indicator {{
            width: 16px; height: 16px; border-radius: 4px;
            border: 1px solid #3d404c; background-color: {CLR_INPUT_BORDER};
        }}
        QCheckBox::indicator:hover {{ border-color: {CLR_USER_BUBBLE}; }}
        QCheckBox::indicator:checked {{
            background-color: {CLR_USER_BUBBLE}; border-color: {CLR_USER_BUBBLE}; {checked_image}
        }}
    """)


def set_think_rows_visible(form: QFormLayout, widgets: Dict[str, QWidget], visible: bool) -> None:
    """思考に関する項目（ラベルごと）を、思考モデルのときだけ表示する"""
    for key in THINK_KEYS:
        widget = widgets.get(key)
        if widget is None:
            continue
        widget.setVisible(visible)
        label = form.labelForField(widget)
        if label is not None:
            label.setVisible(visible)


class CacheTypeField(QWidget):
    """KV キャッシュ量子化の入力部品: 「有効」チェック + Experimental 表示 + タイプ選択（押すとメニューが開く）。

    値: チェックなし → ""（標準の f16 のまま） / チェックあり → "q8_0" などのタイプ名
    """

    valueChanged = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._type = CACHE_TYPE_INFO[0][0]
        self._busy = False

        self.check = QCheckBox("有効")
        self.check.setCursor(Qt.CursorShape.PointingHandCursor)
        icon = check_icon_url()
        checked_image = f'image: url("{icon}");' if icon else ""
        self.check.setStyleSheet(f"""
            QCheckBox {{ color: {CLR_TEXT}; font-size: 13px; spacing: 8px; }}
            QCheckBox::indicator {{
                width: 18px; height: 18px; border-radius: 4px;
                border: 1px solid #3d404c; background-color: {CLR_INPUT_BORDER};
            }}
            QCheckBox::indicator:hover {{ border-color: {CLR_USER_BUBBLE}; }}
            QCheckBox::indicator:checked {{
                background-color: {CLR_USER_BUBBLE}; border-color: {CLR_USER_BUBBLE}; {checked_image}
            }}
        """)
        self.badge = QLabel("Experimental")
        self.badge.setStyleSheet(
            f"color: {CLR_SUBTEXT}; background-color: {CLR_INPUT_BORDER}; border-radius: 8px; "
            "padding: 2px 8px; font-family: Consolas, 'Courier New', monospace; font-size: 10px;"
        )
        self.button = QPushButton()
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.setStyleSheet(
            TOOL_BTN_QSS
            + "QPushButton { font-weight: bold; min-width: 64px; }"
            + "QPushButton:disabled { color: #5a5c68; background-color: #1d1e23; }"
        )
        self.check.toggled.connect(self._on_toggled)
        self.button.clicked.connect(self._open_menu)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.check)
        row.addWidget(self.badge)
        row.addStretch(1)
        row.addWidget(self.button)
        self._refresh()

    def _refresh(self):
        self.button.setEnabled(self.check.isChecked())
        label = {key: name for key, name, _ in CACHE_TYPE_INFO}[self._type]
        self.button.setText(f"{label}  ▾")

    def _on_toggled(self, _checked: bool):
        if self._busy:
            return
        self._refresh()
        self.valueChanged.emit(self.value())

    def _open_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        for key, name, desc in CACHE_TYPE_INFO:
            action = menu.addAction(f"{'✔ ' if key == self._type else '　 '}{name}　{desc}")
            action.setData(key)
        # ボタンの右端に揃えて、すぐ下へ開く
        x = self.button.width() - menu.sizeHint().width()
        chosen = menu.exec(self.button.mapToGlobal(QPoint(x, self.button.height() + 2)))
        if chosen is not None and chosen.data():
            key = str(chosen.data())
            if key != self._type:
                self._type = key
                self._refresh()
                self.valueChanged.emit(self.value())

    # -- 公開 API -------------------------------------------------------------------
    def value(self) -> str:
        return self._type if self.check.isChecked() else ""

    def setValue(self, value):  # pylint: disable=invalid-name
        key = str(value or "").strip().lower()
        before = self.value()
        self._busy = True
        try:
            if key in llm_engine.CACHE_TYPES:
                self._type = key
                self.check.setChecked(True)
            else:
                self.check.setChecked(False)   # 選択中のタイプは残す（再度チェックした時に戻る）
            self._refresh()
        finally:
            self._busy = False
        if self.value() != before:
            self.valueChanged.emit(self.value())

    def setToolTip(self, text: str):  # pylint: disable=invalid-name
        super().setToolTip(text)
        for w in (self.check, self.badge, self.button):
            w.setToolTip(text)


class ModelComboBox(QComboBox):
    """ドロップダウンを開く直前に通知するコンボボックス（モデル一覧を自動で最新にするため）"""

    aboutToShowPopup = pyqtSignal()

    def showPopup(self):  # pylint: disable=invalid-name
        self.aboutToShowPopup.emit()
        super().showPopup()


class SystemPromptField(QWidget):
    """システムプロンプトの入力欄 + 「💾 保存」ボタン + 保存状態の表示。

    編集内容は従来どおり即座に反映される（valueChanged）。保存ボタンは、その時点の内容をファイルへ確実に書き込む（save_requested）。
    """
    valueChanged = pyqtSignal(object)
    save_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._dirty = False
        self.edit = QTextEdit()
        self.edit.setAcceptRichText(False)
        self.edit.setPlaceholderText("例: 日本語で簡潔に回答してください")
        self.edit.setMinimumHeight(120)
        self.edit.setStyleSheet(
            f"QTextEdit {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; "
            f"border: 1px solid {CLR_INPUT_BORDER}; border-radius: 6px; font-size: 13px; }}"
        )
        self.lbl_state = QLabel("")
        self.lbl_state.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        self.btn_save = QPushButton("💾 保存")
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 4px 14px; font-size: 12px; }")
        self.btn_save.setToolTip("システムプロンプトを今すぐ保存します（このチャットでメッセージを送信したときも、自動で保存されます）")
        self.btn_save.clicked.connect(self.save_requested.emit)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.edit)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.lbl_state, stretch=1)
        row.addWidget(self.btn_save)
        lay.addLayout(row)
        self.edit.textChanged.connect(self._on_text)

    def _set_dirty(self, dirty: bool):
        self._dirty = dirty
        self.lbl_state.setText("● 未保存の変更があります" if dirty else "")
        self.lbl_state.setStyleSheet(f"color: {CLR_WARNING if dirty else CLR_SUBTEXT}; font-size: 11px;")

    def _on_text(self):
        if not self._busy:
            self._set_dirty(True)
        self.valueChanged.emit(self.value())

    def mark_saved(self):
        self._set_dirty(False)
        if self.edit.toPlainText().strip():
            self.lbl_state.setText("✔ 保存済み")

    def value(self) -> str:
        return self.edit.toPlainText().strip()

    def setValue(self, value):  # pylint: disable=invalid-name
        text = str(value or "")
        if self.edit.toPlainText().strip() != text.strip():
            self._busy = True
            try:
                self.edit.setPlainText(text)
            finally:
                self._busy = False
            self._set_dirty(False)

    def setToolTip(self, text: str):  # pylint: disable=invalid-name
        super().setToolTip(text)
        self.edit.setToolTip(text)


class ChatTemplateField(QWidget):
    """チャットテンプレート（Jinja2）の入力欄。空欄ならモデル内蔵のテンプレートを使う。

    「内蔵のテンプレートを読み込む」で、モデルに入っているテンプレートを欄へ写して、書き換えの出発点にできる。
    """
    valueChanged = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._builtin: Optional[str] = None
        self._busy = False
        self.edit = QPlainTextEdit()
        self.edit.setPlaceholderText("空欄: モデルに内蔵されたチャットテンプレートを使います")
        self.edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.edit.setMinimumHeight(150)
        self.edit.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER}; "
            "border-radius: 6px; padding: 6px; font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 12px; }"
            f"QPlainTextEdit:focus {{ border-color: {CLR_USER_BUBBLE}; }}"
        )
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        self.btn_builtin = QPushButton("内蔵のテンプレートを読み込む")
        self.btn_builtin.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_builtin.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 4px 12px; font-size: 12px; } QPushButton:disabled { color: #5a5c68; }")
        self.btn_builtin.clicked.connect(self._load_builtin)
        self.btn_clear = QPushButton("空にする（内蔵を使う）")
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 4px 12px; font-size: 12px; }")
        self.btn_clear.clicked.connect(self.edit.clear)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.edit)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.btn_builtin)
        row.addWidget(self.btn_clear)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(self.lbl_state)
        self.edit.textChanged.connect(self._on_text)
        self._refresh_state()

    def _on_text(self):
        self._refresh_state()
        self.valueChanged.emit(self.value())

    def _refresh_state(self):
        text = self.edit.toPlainText()
        self.btn_builtin.setEnabled(bool(self._builtin))
        self.btn_clear.setEnabled(bool(text.strip()))
        if text.strip():
            self.lbl_state.setText("上書き中: 次の送信から、この内容でプロンプトを組み立てます（画像入力中は反映されません）。"
                                   "構文が不正なときは、送信時にエラーになります。")
        elif self._builtin:
            self.lbl_state.setText(f"モデル内蔵のテンプレートを使用中（{len(self._builtin):,} 文字）")
        else:
            self.lbl_state.setText("このモデルには内蔵のチャットテンプレートがありません（標準の形式で組み立てます）")

    def _load_builtin(self):
        if self._builtin:
            self.edit.setPlainText(self._builtin)

    def set_builtin(self, template: Optional[str]):
        """モデル内蔵のテンプレート（GGUF のヘッダから取得したもの）。ボタンと説明文の表示に使う"""
        self._builtin = template or None
        self._refresh_state()

    def value(self) -> str:
        text = self.edit.toPlainText()
        return text if text.strip() else ""

    def setValue(self, value):  # pylint: disable=invalid-name
        text = str(value or "")
        if self.edit.toPlainText() != text:
            self._busy = True
            try:
                self.edit.setPlainText(text)
            finally:
                self._busy = False
        self._refresh_state()

    def setToolTip(self, text: str):  # pylint: disable=invalid-name
        super().setToolTip(text)
        self.edit.setToolTip(text)


def _make_spin(minimum: float, maximum: float, step: float, special: str = "", decimals: int = 0, width: int = 150) -> QWidget:
    """詳細設定用の数値入力（最小値のときに special を表示する。例: 0 → 「自動」）"""
    box: Any = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        box.setDecimals(decimals)
        box.setRange(float(minimum), float(maximum))
    else:
        box.setRange(int(minimum), int(maximum))
    box.setSingleStep(step)
    if special:
        box.setSpecialValueText(special)
    box.setFixedWidth(width)
    box.setStyleSheet(INPUT_QSS + spin_button_qss())
    guard_wheel(box)
    return box


def _make_check(tip: str, text: str = "有効") -> QCheckBox:
    box = QCheckBox(text)
    style_checkbox(box)
    box.setToolTip(rich_tip(tip))
    return box


def make_advanced_widgets() -> Dict[str, QWidget]:
    """詳細設定の入力部品（設定画面のモデル別既定値でのみ使う。キーは ADVANCED_KEYS）"""
    w: Dict[str, QWidget] = {}

    threads = SliderField(0, max(1, os.cpu_count() or 8), step=1, special_text="自動")
    threads.setToolTip(
        "推論に使う CPU スレッド数。0（自動）は論理コア数をすべて使います。\n"
        "物理コア数に減らすと速くなる・PC が重くならない場合があります（環境しだい）。変更時はモデルを再ロードします。"
    )
    w["n_threads"] = threads

    batch = SliderField(32, 8192, choices=[32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    batch.setToolTip(
        "プロンプトを一度に処理するトークン数（n_batch）。大きいほどプロンプト処理が速くなりますが、作業メモリが増えます。\n"
        "既定は 512。変更時はモデルを再ロードします。"
    )
    w["n_batch"] = batch

    ubatch = SliderField(32, 4096, choices=[32, 64, 128, 256, 512, 1024, 2048, 4096])
    ubatch.setToolTip(
        "実際に 1 回の計算へ流すトークン数（n_ubatch）。評価バッチサイズ以下に収めてください（超える分は自動で切り詰めます）。\n"
        "既定は 512。変更時はモデルを再ロードします。"
    )
    w["n_ubatch"] = ubatch

    rope_base = _make_spin(0, 10_000_000, 1000, special="自動 (モデルの値)", width=170)
    rope_base.setToolTip(rich_tip(
        "RoPE の周波数ベース。0 はモデルの値を使います。\n"
        "学習時より長いコンテキストを使うときなど、意図があるときだけ変更してください。変更時はモデルを再ロードします。"
    ))
    w["rope_freq_base"] = rope_base

    rope_scale = _make_spin(0.0, 16.0, 0.05, special="自動 (モデルの値)", decimals=2, width=170)
    rope_scale.setToolTip(rich_tip(
        "RoPE の周波数スケール。0 はモデルの値を使います（例: 0.5 でコンテキストを約 2 倍に引き伸ばす線形スケーリング）。\n"
        "品質が落ちることがあります。変更時はモデルを再ロードします。"
    ))
    w["rope_freq_scale"] = rope_scale

    w["offload_kqv"] = _make_check(
        "KV キャッシュを GPU のメモリに置きます（GPU Layers が 0 のときは関係ありません）。\n"
        "VRAM が足りないときはオフにすると、KV キャッシュが RAM に載ります（遅くなります）。変更時はモデルを再ロードします。"
    )
    w["use_mlock"] = _make_check(
        "モデルを RAM に固定し、OS によるスワップアウトを防ぎます。\n"
        "常に RAM を占有し続けるため、RAM に余裕がないとロードに失敗したり PC が重くなります。既定はオフ。変更時はモデルを再ロードします。"
    )
    w["use_mmap"] = _make_check(
        "モデルをファイルのメモリマップとして読み込みます（ロードが速く、必要な部分だけがメモリに載ります）。\n"
        "既定はオン。変更時はモデルを再ロードします。"
    )
    w["flash_attn"] = _make_check(
        "Flash Attention を使います。メモリ使用量が減り、速くなる場合があります（環境・モデルしだい）。\n"
        "V キャッシュを量子化している場合は、この設定に関係なく自動でオンになります。変更時はモデルを再ロードします。"
    )

    seed = _make_spin(-1, 2_147_483_647, 1, special="ランダム (-1)", width=170)
    seed.setToolTip(rich_tip("乱数シード。-1 は毎回ランダム。固定すると、同じ入力・同じ設定で同じ回答を得やすくなります。再ロードは不要です。"))
    w["seed"] = seed

    message = QLineEdit()
    message.setPlaceholderText("空欄: 既定の文（I've used up my thinking budget, so I'll answer now.）")
    message.setStyleSheet(INPUT_QSS)
    message.setToolTip(rich_tip(
        "「最大思考トークン数」に達して思考を打ち切るとき、思考の末尾へ差し込む文です。\n"
        "思考モデルで、最大思考トークン数を 0 以外にしているときだけ使われます。"
    ))
    w["reasoning_budget_message"] = message

    template = ChatTemplateField()
    template.setToolTip(rich_tip(
        "チャットテンプレート（Jinja2）。空欄ならモデルに内蔵のものを使います。\n"
        "モデルが想定と違う形式でプロンプトを組み立てているときなどに上書きします。"
        "上書きしたテンプレートで思考タグ（<think>）を扱う場合は、思考の制御もこのテンプレートを基準に行います。"
    ))
    w["chat_template"] = template
    return w


def make_param_widgets(with_ctx_temp: bool) -> Dict[str, QWidget]:
    """チャット設定パネルと既定値ページで共用する入力ウィジェット群を作る（キーは設定名）"""
    w: Dict[str, QWidget] = {}
    if with_ctx_temp:
        ctx = SliderField(CTX_STEPS[0], DEFAULT_CTX_MAX, choices=ctx_choices(None))
        ctx.setToolTip("コンテキスト長。大きいほどメモリを消費します。変更後はモデルを再ロードします")
        w["n_ctx"] = ctx
        temp = SliderField(*FIXED_RANGES["temperature"], step=0.05, decimals=2)
        temp.setToolTip("0.0: 厳密・論理的 ~ 1.0+: 創造的")
        w["temperature"] = temp

    top_p = SliderField(*FIXED_RANGES["top_p"], step=0.01, decimals=2)
    top_p.setToolTip("累積確率がこの値に達するまでの候補だけから選ぶ。小さいほど保守的")
    w["top_p"] = top_p

    top_k = SliderField(*FIXED_RANGES["top_k"], step=1)
    top_k.setToolTip("確率上位K個の候補だけから選ぶ。0 で無効")
    w["top_k"] = top_k

    min_p = SliderField(*FIXED_RANGES["min_p"], step=0.01, decimals=2)
    min_p.setToolTip("最有力候補の確率のこの割合に満たない候補を除外。0 で無効")
    w["min_p"] = min_p

    repeat = SliderField(*FIXED_RANGES["repeat_penalty"], step=0.05, decimals=2)
    repeat.setToolTip("繰り返し抑制。1.0 でペナルティなし。同じ文が繰り返される場合は 1.1〜1.2 に")
    w["repeat_penalty"] = repeat

    gpu = SliderField(-1, DEFAULT_GPU_MAX, step=1, special_text="全レイヤー")
    gpu.setToolTip(
        "GPUに載せるレイヤー数。0: CPUのみ / -1: 全レイヤーGPU\n"
        "VRAM不足でエラーになる場合は値を減らしてください。変更時はモデルを再ロードします。\n"
        "※ llama-cpp-python が GPU 対応ビルドでないと効果がありません。"
    )
    w["n_gpu_layers"] = gpu

    cache_k = CacheTypeField()
    cache_k.setToolTip(
        "K キャッシュ（アテンションのキー）を量子化してメモリを節約します。実験的な機能で、精度が下がることがあります。\n"
        "チェックなし: 標準 (f16)。変更時はモデルを再ロードします。"
    )
    w["cache_type_k"] = cache_k

    cache_v = CacheTypeField()
    cache_v.setToolTip(
        "V キャッシュ（アテンションのバリュー）を量子化してメモリを節約します。実験的な機能です。\n"
        "V の量子化には Flash Attention が必要なため、有効にすると自動でオンにします。\n"
        "対応していない環境やモデルではロードに失敗することがあります。変更時はモデルを再ロードします。"
    )
    w["cache_type_v"] = cache_v

    think = QCheckBox("思考してから回答する")
    style_checkbox(think)
    think.setToolTip(
        "オン: 思考してから回答します（時間はかかりますが、複雑な質問に強くなります）\n"
        "オフ: 思考を省略してすぐに回答します\n"
        "思考に対応したモデル（チャットテンプレートが <think> を扱うモデル）だけで有効です。\n"
        "※ 画像入力中は llama-cpp-python のハンドラを使うため反映されません。"
    )
    w["enable_thinking"] = think

    max_think = SliderField(*FIXED_RANGES["max_think_tokens"], step=256, special_text="無制限")
    max_think.setToolTip(
        "思考に使えるトークン数の上限。上限に達すると思考を打ち切り、そこから回答を生成します。\n"
        "0 で無制限。思考をオフにしている間は無効です。画像入力中は反映されません。"
    )
    think.toggled.connect(max_think.setEnabled)
    w["max_think_tokens"] = max_think

    w["system_prompt"] = SystemPromptField()
    return w


def add_param_rows(form: QFormLayout, widgets: Dict[str, QWidget]) -> None:
    for key, widget in widgets.items():
        if key in WIDE_KEYS:
            form.addRow(_make_label(PARAM_LABELS[key], 0))
            form.addRow(widget)
        else:
            form.addRow(_make_label(PARAM_LABELS[key], 0), widget)


def connect_param_changed(widget: QWidget, slot) -> None:
    if isinstance(widget, (SliderField, CacheTypeField, SystemPromptField, ChatTemplateField)):
        widget.valueChanged.connect(slot)
    elif isinstance(widget, QComboBox):
        widget.currentIndexChanged.connect(slot)
    elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.valueChanged.connect(slot)
    elif isinstance(widget, QCheckBox):
        widget.stateChanged.connect(slot)
    else:
        widget.textChanged.connect(slot)  # type: ignore[attr-defined]


def widget_value(widget: QWidget) -> Any:
    if isinstance(widget, (SliderField, CacheTypeField, SystemPromptField, ChatTemplateField)):
        return widget.value()
    if isinstance(widget, QLineEdit):
        return widget.text().strip()
    if isinstance(widget, QComboBox):
        return int(widget.currentText())
    if isinstance(widget, QDoubleSpinBox):
        return round(float(widget.value()), 2)
    if isinstance(widget, QSpinBox):
        return int(widget.value())
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    return widget.toPlainText().strip()  # type: ignore[attr-defined]


def set_widget_value(widget: QWidget, value: Any) -> None:
    """ウィジェットへ値を反映する（呼び出し側でシグナル抑止フラグを立てること）"""
    if isinstance(widget, (SliderField, CacheTypeField, SystemPromptField, ChatTemplateField)):
        widget.setValue(value)
    elif isinstance(widget, QLineEdit):
        if widget.text() != str(value):
            widget.setText(str(value))
    elif isinstance(widget, QComboBox):
        text = str(int(value))
        if widget.findText(text) < 0:
            widget.addItem(text)
        widget.setCurrentIndex(widget.findText(text))
    elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.setValue(value)
    elif isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
    elif widget.toPlainText() != value:  # type: ignore[attr-defined]
        widget.setPlainText(value)  # type: ignore[attr-defined]


def format_model_display_name(rel_path: str) -> str:
    """モデル相対パスを表示用文字列に整形する"""
    parts = rel_path.split("/")
    filename = parts[-1].replace(".gguf", "")
    if len(parts) >= 2:
        return f"{filename}  ({parts[0]})"
    return filename


def model_files_for_deletion(models_dir: str, rel_path: str) -> List[str]:
    """モデルを削除するとき対象になるファイル。分割 GGUF は全シャード、同じフォルダに他のモデルが無ければ mmproj も含める"""
    full = os.path.abspath(os.path.join(models_dir, rel_path))
    folder, name = os.path.dirname(full), os.path.basename(full)
    try:
        siblings = sorted(os.listdir(folder))
    except OSError:
        return [full] if os.path.isfile(full) else []
    targets = [full]
    m = re.match(r"^(.+)-\d+-of-(\d+)\.gguf$", name, re.IGNORECASE)
    if m:
        pat = re.compile(rf"^{re.escape(m.group(1))}-\d+-of-{m.group(2)}\.gguf$", re.IGNORECASE)
        targets = [os.path.join(folder, f) for f in siblings if pat.match(f)]
    others = [f for f in siblings if f.lower().endswith(".gguf") and not f.startswith("mmproj-")
              and os.path.join(folder, f) not in targets]
    if not others:
        targets += [os.path.join(folder, f) for f in siblings if f.startswith("mmproj-") and f.lower().endswith(".gguf")]
    return [t for t in targets if os.path.isfile(t)]


_REASONING_RE = re.compile(r"(?<![a-z0-9])(r1|qwq|think\w*|reasoner|reasoning)(?![a-z0-9])")


def is_reasoning_model(model_name: str) -> bool:
    """思考モデルかどうか判定するユーティリティ関数（'deepseek' 単独では判定しない）"""
    if not model_name:
        return False
    return bool(_REASONING_RE.search(model_name.lower()))


# ---------------------------------------------------------------------------
# メッセージ → HTML（完了済みメッセージは lru_cache で再パースを避ける）
# ---------------------------------------------------------------------------
def build_time_label(msg: Dict[str, Any]):
    """保存済みメッセージのメタ情報から表示用ラベルと中断フラグを作る"""
    parts = []
    if "load_dur" in msg:
        parts.append(f"⚙ {msg['load_dur']}s")
    if "think_dur" in msg:
        parts.append(f"🧠 思考 {msg['think_dur']}s")
    if "ans_dur" in msg:
        parts.append(f"⏱️ 回答 {msg['ans_dur']}s")
    elif "gen_dur" in msg:
        parts.append(f"⏱ {msg['gen_dur']}s")
    if "tok_s" in msg:
        parts.append(f"🚀 {msg['tok_s']} tok/s")
    is_stopped = bool(msg.get("stopped", False))
    if is_stopped:
        parts.append("🛑 中断")
    return " | ".join(parts), is_stopped


THINK_PREVIEW_LINES = 3
THINK_PREVIEW_CHARS = 100


def _think_preview(text: str, tail: bool):
    """折りたたみ表示用の数行を取り出す。戻り値: (行のリスト, 全体の行数)。

    思考中は最新の数行（tail=True）、思考が終わったら最初の数行を返す。
    プレビューでは Markdown 記号を外し、数式は Unicode へ変換する。
    """
    lines: List[str] = []
    for raw in convert_inline_math(text).splitlines():
        line = re.sub(r"[`*#>]+", "", raw).strip()
        if line:
            lines.append(line)
    picked = lines[-THINK_PREVIEW_LINES:] if tail else lines[:THINK_PREVIEW_LINES]
    picked = [ln if len(ln) <= THINK_PREVIEW_CHARS else ln[:THINK_PREVIEW_CHARS - 1] + "…" for ln in picked]
    return picked, len(lines)


@lru_cache(maxsize=1024)
def cached_parts(content: str) -> tuple:
    """本文を ("md", HTML) と ("code", 言語, コード) の並びにする（コードブロックは変換せずそのまま）"""
    return tuple(split_blocks(content))


def refs_tuple(rag: Optional[Dict[str, Any]]) -> tuple:
    """メッセージに保存した参照資料 → (モード, ((資料名, 位置, 見出し, 抜粋), ...))。キャッシュできるよう tuple にする"""
    if not isinstance(rag, dict):
        return "", ()
    items = []
    for r in rag.get("refs") or []:
        if isinstance(r, dict):
            items.append((str(r.get("file", "")), str(r.get("part", "")), str(r.get("heading", "")), str(r.get("text", ""))))
    return str(rag.get("mode", "")), tuple(items)


def build_user_spec(idx: int, content: str, images: tuple, editable: bool, files: tuple = ()) -> Dict[str, Any]:
    """ChatView へ渡すユーザー発言の表示データ（見た目は chat_view.py が決める）"""
    def short(name: str) -> str:
        return name if len(name) <= 26 else name[:25] + "…"

    chips = tuple(("img", i, f"🖼 {short(os.path.basename(p))}") for i, p in enumerate(images)) + tuple(
        ("file", i, f"📄 {short(name)} ({chars:,}文字{'・先頭のみ' if truncated else ''})")
        for i, (name, chars, truncated) in enumerate(files)
    )
    return {"role": "user", "idx": idx, "parts": cached_parts(content), "chips": chips, "editable": editable}


def build_assistant_spec(idx: int, content: str, time_label: str, is_timeout: bool,
                         is_stopped: bool, live: bool, think_expanded: bool = False,
                         refs_mode: str = "", refs: tuple = (), refs_expanded: bool = False) -> Dict[str, Any]:
    """ChatView へ渡す AI 応答の表示データ。

    思考プロセス: 折りたたみ中は数行のプレビュー（思考中は最新 3 行 / 完了後は最初の 3 行）、展開中は全文を Markdown 表示する
    """
    thinking_text, answer_text, is_thinking = parse_think_content(content)
    think = None
    if thinking_text is not None and (thinking_text.strip() or is_thinking):
        if think_expanded:
            think = {"expanded": True, "is_thinking": is_thinking, "lines": (), "more": 0,
                     "parts": cached_parts(thinking_text)}
        else:
            lines, total = _think_preview(thinking_text, tail=is_thinking)
            more = total - THINK_PREVIEW_LINES if (not is_thinking and total > THINK_PREVIEW_LINES) else 0
            think = {"expanded": False, "is_thinking": is_thinking, "lines": tuple(lines), "more": more, "parts": ()}
    return {
        "role": "assistant", "idx": idx, "think": think,
        "answer_parts": cached_parts(answer_text),
        "time_label": time_label, "time_style": "timeout" if is_timeout else ("stopped" if is_stopped else ""),
        "live": live,
        "refs": {"mode": refs_mode, "items": refs, "expanded": refs_expanded} if refs else None,
    }


@lru_cache(maxsize=1024)
def cached_user_spec(idx: int, content: str, images: tuple, editable: bool, files: tuple = ()) -> Dict[str, Any]:
    return build_user_spec(idx, content, images, editable, files)


@lru_cache(maxsize=1024)
def cached_assistant_spec(idx: int, content: str, time_label: str, is_stopped: bool,
                          think_expanded: bool = False, refs_mode: str = "", refs: tuple = (),
                          refs_expanded: bool = False) -> Dict[str, Any]:
    return build_assistant_spec(idx, content, time_label, False, is_stopped, False, think_expanded,
                                refs_mode, refs, refs_expanded)


# ---------------------------------------------------------------------------
# スレッド / 入力 / ダイアログ
# ---------------------------------------------------------------------------
class StreamWorker(QThread):
    chunk_received = pyqtSignal(str)
    finished_signal = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    notice = pyqtSignal(str)
    usage = pyqtSignal(int, int)
    progress = pyqtSignal(float)
    rag_result = pyqtSignal(object)     # 資料の検索結果 {"mode": ..., "refs": [...]}

    def __init__(self, model_filename: str, messages: list, config: Dict[str, Any],
                 rag: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.model_filename = model_filename
        self.messages = messages
        self.config = config
        self.rag = rag               # rag_index.retrieve へ渡す引数。None なら資料の検索はしない
        self._is_cancelled = False

    def stop(self):
        """推論スレッドに中断（キャンセルフラグ）を通知する"""
        self._is_cancelled = True

    def is_cancelled(self) -> bool:
        return self._is_cancelled

    def run(self):
        try:
            messages = self.messages
            if self.rag:
                # 資料の検索（埋め込みモデルのロード → 質問のベクトル化 → 解放 → DB 検索）。生成モデルのロードより先に行う
                self.status_changed.emit("retrieving")
                result = rag_index.retrieve(**self.rag, is_cancelled=self.is_cancelled)
                self.rag_result.emit({"mode": result.mode, "refs": result.refs})
                if self.is_cancelled():
                    self.finished_signal.emit("")
                    return
                messages = rag_index.inject_context(messages, result.context)
            full_response = llm_engine.chat_stream(
                self.model_filename,
                messages,
                self.chunk_received.emit,
                config=self.config,
                on_status_change=self.status_changed.emit,
                is_cancelled=self.is_cancelled,
                on_notice=self.notice.emit,
                on_usage=self.usage.emit,
                on_progress=self.progress.emit,
            )
            self.finished_signal.emit(full_response)
        except Exception as e:  # pylint: disable=broad-exception-caught
            # スレッド内の例外はシグナル経由でUIスレッドへ渡すため、全例外を捕捉する
            logger.exception("推論スレッドで例外が発生しました")
            self.error_occurred.emit(str(e))


class ModelLoadWorker(QThread):
    """モデルだけを先に読み込むスレッド（プロンプトを書いている間にロードを済ませるため）"""
    loaded = pyqtSignal(float)
    error_occurred = pyqtSignal(str)
    progress = pyqtSignal(float)

    def __init__(self, model_filename: str, config: Dict[str, Any]):
        super().__init__()
        self.model_filename = model_filename
        self.config = config

    def stop(self):
        """終了処理用の共通インターフェース（ロード処理そのものは途中で中断できない）"""

    def run(self):
        started = time.time()
        try:
            llm_engine.get_or_load_model(
                self.model_filename,
                n_ctx=self.config["n_ctx"],
                n_gpu_layers=self.config["n_gpu_layers"],
                use_vision=self.config["use_vision"],
                cache_type_k=self.config["cache_type_k"],
                cache_type_v=self.config["cache_type_v"],
                on_progress=self.progress.emit,
                options=self.config,
            )
            self.loaded.emit(time.time() - started)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("モデルの先読みで例外が発生しました")
            self.error_occurred.emit(str(e))


class RagIndexWorker(QThread):
    """RAG 用資料のインデックス作成（追加 / 再構築）をバックグラウンドで行う"""
    progress = pyqtSignal(str, int, int)     # 表示文, 完了チャンク数, 全チャンク数（0 は不明）
    finished_ok = pyqtSignal(object)         # rag_index.IndexReport
    failed = pyqtSignal(str)

    def __init__(self, mode: str, db_path: str, embed_cfg: Dict[str, Any], paths: Optional[List[str]] = None):
        super().__init__()
        self.mode = mode
        self.db_path = db_path
        self.embed_cfg = embed_cfg
        self.paths = paths or []
        self._cancel = False

    def stop(self):
        """中止を通知する（いま処理中のまとまりが終わった時点で止まる。保存済みのファイルは残る）"""
        self._cancel = True

    def run(self):
        try:
            if self.mode == "rebuild":
                report = rag_index.rebuild(self.db_path, self.embed_cfg, lambda: self._cancel, self.progress.emit)
            else:
                report = rag_index.index_paths(self.db_path, self.paths, self.embed_cfg,
                                               lambda: self._cancel, self.progress.emit)
            self.finished_ok.emit(report)
        except rag_store.RagError as e:
            self.failed.emit(str(e))
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("インデックス作成で例外が発生しました")
            self.failed.emit(f"予期しないエラー: {e}")


class PromptInputEdit(QTextEdit):
    submit_requested = pyqtSignal()
    focus_changed = pyqtSignal(bool)
    image_pasted = pyqtSignal(object)    # Ctrl+V でクリップボードの画像が貼り付けられた（QImage）

    def canInsertFromMimeData(self, source):  # pylint: disable=invalid-name
        return bool(source is not None and source.hasImage()) or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source):  # pylint: disable=invalid-name
        # テキストも一緒にあるとき（Word・Web からのコピー）は、従来どおりテキストを貼り付ける
        if source is not None and source.hasImage() and not source.hasText():
            data = source.imageData()
            image = data.toImage() if isinstance(data, QPixmap) else data
            if isinstance(image, QImage) and not image.isNull():
                self.image_pasted.emit(image)
                return
        super().insertFromMimeData(source)

    def focusInEvent(self, e):  # pylint: disable=invalid-name
        super().focusInEvent(e)
        self.focus_changed.emit(True)

    def focusOutEvent(self, e):  # pylint: disable=invalid-name
        super().focusOutEvent(e)
        self.focus_changed.emit(False)

    def keyPressEvent(self, e):
        # Ctrl + Enter で送信
        if e is not None and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) \
                and (e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.submit_requested.emit()
            return
        super().keyPressEvent(e)


class CollapsibleSection(QWidget):
    """見出しをクリックして本文を開閉できる設定項目"""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self._title = title
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)   # 余白があっても縦に伸びない
        self.header = QPushButton()
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setStyleSheet(f"""
            QPushButton {{
                background-color: {CLR_INPUT_BG}; color: {CLR_TEXT};
                border: 1px solid {CLR_INPUT_BORDER}; border-radius: 6px;
                padding: 8px 10px; text-align: left; font-weight: bold; font-size: 13px;
            }}
            QPushButton:hover {{ background-color: #262a5e; border-color: {CLR_USER_BUBBLE}; }}
        """)
        self.body = QFrame()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 8, 4, 4)
        self.body_layout.setSpacing(8)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)

        self.header.toggled.connect(self._on_toggled)
        self._on_toggled(expanded)

    def set_title(self, title: str):
        self._title = title
        self._on_toggled(self.header.isChecked())

    def _on_toggled(self, expanded: bool):
        self.body.setVisible(expanded)
        self.header.setText(("▾  " if expanded else "▸  ") + self._title)


# ---------------------------------------------------------------------------
# プロジェクト用の部品
# ---------------------------------------------------------------------------
CHAT_ROW_QSS = (
    "QFrame#chatRow { background-color: #1f2026; border: 1px solid #30323c; border-radius: 10px; }"
    "QFrame#chatRow[hover=\"true\"] { background-color: #262830; border: 1px solid #3a3d49; }"
)


def clear_layout(lay) -> None:
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget() if item is not None else None
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


def chat_time_label(chat_id: str, now: Optional[datetime.datetime] = None) -> str:
    """チャット ID（YYYYMMDD_HHMMSS[_n]）から「3時間前」などの表示を作る"""
    try:
        dt = datetime.datetime.strptime(chat_id[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return ""
    sec = max(0.0, ((now or datetime.datetime.now()) - dt).total_seconds())
    if sec < 3600:
        return "たった今" if sec < 60 else f"{int(sec // 60)}分前"
    if sec < 86400:
        return f"{int(sec // 3600)}時間前"
    days = int(sec // 86400)
    if days == 1:
        return "昨日"
    if days < 30:
        return f"{days}日前"
    return dt.strftime("%Y/%m/%d")


NAV_HEADER_QSS = f"""
    QPushButton {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER};
                   border-radius: 10px; font-weight: bold; font-size: 13px; text-align: left; padding: 8px 14px; }}
    QPushButton:hover {{ background-color: #262a5e; border-color: {CLR_USER_BUBBLE}; color: #ffffff; }}
    QPushButton:checked {{ background-color: #20245a; border-color: #3d44ad; color: #ffffff; }}
"""
NAV_ITEM_QSS = f"""
    QPushButton {{ background-color: transparent; color: {CLR_TEXT}; border: 1px solid #24262d; border-radius: 8px;
                   text-align: left; padding: 0px 10px; font-size: 13px; }}
    QPushButton:hover {{ background-color: #262830; border-color: #3a3d49; }}
    QPushButton:checked {{ background-color: #2d2f38; color: #ffffff; border-color: #4b4e5e; }}
"""


class NavItem(QPushButton):
    """左メニューのモデル 1 件（縦に並べる。長い名前は右端を省略し、全文はホバーで見せる）"""

    context_requested = pyqtSignal(QPoint)

    def contextMenuEvent(self, event):  # pylint: disable=invalid-name
        self.context_requested.emit(event.globalPos())

    def __init__(self, text: str):
        super().__init__()
        self._text = text
        self._marked = False
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setToolTip(text)
        self.setStyleSheet(NAV_ITEM_QSS)
        self._elide()

    def set_marked(self, on: bool):
        if on != self._marked:
            self._marked = on
            self._elide()

    def _elide(self):
        full = ("✔ " if self._marked else "") + self._text
        shown = self.fontMetrics().elidedText(full, Qt.TextElideMode.ElideRight, max(24, self.width() - 26))
        if shown != self.text():
            self.setText(shown)

    def resizeEvent(self, e):  # pylint: disable=invalid-name
        super().resizeEvent(e)
        self._elide()


class ModelNavList(QWidget):
    """モデルを縦に並べた一覧（ドロップダウンの代わり。選択中のものだけが強調される）"""
    selected = pyqtSignal(str)
    context_requested = pyqtSignal(str, QPoint)     # (モデルのパス, 右クリックしたグローバル座標)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: Dict[str, NavItem] = {}
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(10, 2, 0, 4)
        self._lay.setSpacing(4)

    def set_items(self, items: List[tuple], current: Optional[str] = None, marked: Optional[str] = None,
                  empty_text: str = ""):
        """items: [(パス, 表示名)]"""
        clear_layout(self._lay)
        self._items = {}
        for path, text in items:
            btn = NavItem(text)
            btn.clicked.connect(lambda _checked=False, p=path: self._on_clicked(p))
            btn.context_requested.connect(lambda pos, p=path: self.context_requested.emit(p, pos))
            self._lay.addWidget(btn)
            self._items[path] = btn
        if not items and empty_text:
            lbl = QLabel(empty_text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; background: transparent;")
            self._lay.addWidget(lbl)
        self.set_current(current)
        self.set_marked(marked)

    def set_current(self, path: Optional[str]):
        for key, btn in self._items.items():
            btn.setChecked(key == path)

    def set_marked(self, path: Optional[str]):
        for key, btn in self._items.items():
            btn.set_marked(key == path)

    def _on_clicked(self, path: str):
        self.set_current(path)    # 押した行が自動で解除されないよう、選択状態を戻す
        self.selected.emit(path)


class ChatRow(QFrame):
    """プロジェクト画面のチャット一覧 1 件ぶん（角丸の枠。ホバーで青・クリックで開く・右クリックでメニュー）"""
    clicked = pyqtSignal()
    menu_requested = pyqtSignal(QPoint)

    def __init__(self, title: str, when: str):
        super().__init__()
        self.setObjectName("chatRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("hover", False)
        self.setStyleSheet(CHAT_ROW_QSS)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(12)
        name = QLabel(title)
        name.setStyleSheet(f"color: {CLR_TEXT}; font-size: 14px; background: transparent;")
        name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(name, stretch=1)
        ago = QLabel(when)
        ago.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; background: transparent;")
        lay.addWidget(ago)

    def _set_hover(self, on: bool):
        self.setProperty("hover", on)
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)

    def enterEvent(self, event):  # pylint: disable=invalid-name
        self._set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event):  # pylint: disable=invalid-name
        self._set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):  # pylint: disable=invalid-name
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):  # pylint: disable=invalid-name
        self.menu_requested.emit(event.globalPos())


class TextAttachDialog(QDialog):
    """「テキストを追加」: その場で入力、またはコピーしたテキストを貼り付けて添付する"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("テキストを追加")
        self.setStyleSheet(DIALOG_QSS)
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        lay.setSpacing(8)
        lay.addWidget(QLabel("名前（任意。添付の一覧に表示されます）:"))
        self.edit_name = QLineEdit("貼り付けテキスト")
        self.edit_name.setStyleSheet(INPUT_QSS)
        lay.addWidget(self.edit_name)
        lay.addWidget(QLabel("テキスト（入力、または貼り付け）:"))
        self.edit_text = QPlainTextEdit()
        self.edit_text.setPlaceholderText("ここへ入力、または Ctrl+V で貼り付け")
        self.edit_text.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; "
            f"border: 1px solid {CLR_INPUT_BORDER}; border-radius: 8px; font-size: 13px; padding: 6px; }}"
            f"QPlainTextEdit:hover, QPlainTextEdit:focus {{ border-color: {CLR_USER_BUBBLE}; }}"
        )
        lay.addWidget(self.edit_text, stretch=1)
        self.lbl_count = QLabel("0 文字")
        self.lbl_count.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        lay.addWidget(self.lbl_count)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.setStyleSheet(TOOL_BTN_QSS)
        self.btn_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.btn_ok.setText("追加")
        self.btn_ok.setEnabled(False)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("キャンセル")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.edit_text.textChanged.connect(self._on_text)
        self.edit_text.setFocus()

    def _on_text(self):
        text = self.edit_text.toPlainText()
        self.lbl_count.setText(f"{len(text):,} 文字")
        self.btn_ok.setEnabled(bool(text.strip()))

    def result_values(self):
        return (self.edit_name.text().strip() or "貼り付けテキスト"), self.edit_text.toPlainText()


PREVIEW_BTN_QSS = f"""
    QPushButton {{ background-color: {CLR_INPUT_BG}; color: {CLR_TEXT}; border: 1px solid {CLR_INPUT_BORDER};
                   border-radius: 8px; padding: 6px 16px; }}
    QPushButton:hover {{ background-color: #2d2f38; border-color: #4b4e5e; }}
"""


class AttachmentPreviewDialog(QDialog):
    """添付ファイル（テキスト）・画像の内容を読み取り専用で見せる。青いハイライトは使わない"""

    def __init__(self, name: str, text: str = "", truncated: bool = False, image_path: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(name)
        self.setStyleSheet(DIALOG_QSS)
        self.resize(780, 580)
        self._text = text
        lay = QVBoxLayout(self)
        lay.setSpacing(8)
        head = QLabel(("🖼 " if image_path else "📄 ") + name)
        head.setStyleSheet(f"color: {CLR_TEXT}; font-size: 14px; font-weight: bold;")
        lay.addWidget(head)
        self.btn_copy: Optional[QPushButton] = None
        if image_path:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
            scroll.setStyleSheet("QScrollArea { background-color: #0e0f12; border: 1px solid #30323c; border-radius: 8px; }")
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("background: transparent;")
            pix = QPixmap(image_path)
            if pix.isNull():
                label.setText("画像を読み込めません（ファイルが移動・削除された可能性があります）")
                label.setStyleSheet(f"background: transparent; color: {CLR_SUBTEXT};")
            else:
                label.setPixmap(pix.scaledToWidth(min(pix.width(), 740), Qt.TransformationMode.SmoothTransformation))
            scroll.setWidget(label)
            lay.addWidget(scroll, stretch=1)
            info = f"{pix.width()} × {pix.height()} px" if not pix.isNull() else ""
        else:
            edit = QPlainTextEdit()
            edit.setReadOnly(True)
            edit.setPlainText(text)
            edit.setStyleSheet(
                "QPlainTextEdit { background-color: #0e0f12; color: #e3e4e9; border: 1px solid #30323c; border-radius: 8px; "
                "padding: 8px; font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 13px; "
                "selection-background-color: #4b4e5e; selection-color: #ffffff; }"
            )
            lay.addWidget(edit, stretch=1)
            info = f"{len(text):,} 文字" + ("・大きいため先頭部分のみを保存しています" if truncated else "")
        lbl = QLabel(info)
        lbl.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        lay.addWidget(lbl)
        row = QHBoxLayout()
        row.addStretch(1)
        if not image_path:
            self.btn_copy = QPushButton("📋 コピー")
            self.btn_copy.setStyleSheet(PREVIEW_BTN_QSS)
            self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_copy.clicked.connect(self._copy)
            row.addWidget(self.btn_copy)
        btn_close = QPushButton("閉じる")
        btn_close.setStyleSheet(PREVIEW_BTN_QSS)
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        lay.addLayout(row)

    def _copy(self):
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._text)
        if self.btn_copy is not None:
            self.btn_copy.setText("✔ コピーしました")


class ModelChip(QFrame):
    """「埋め込みモデル：モデル名」を囲む角丸の枠。ホバーで全体がわずかに明るくなる（枠線は青にしない）。
    左クリック → clicked / 右クリック → context_requested(グローバル座標)"""
    clicked = pyqtSignal()
    context_requested = pyqtSignal(QPoint)

    def __init__(self):
        super().__init__()
        self.setObjectName("modelChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self.label)
        self.set_state("", True)

    def set_state(self, text: str, ok: bool):
        color = CLR_TEXT if ok else CLR_WARNING
        self.label.setText(text + "  ▾")
        self.label.setStyleSheet(f"background: transparent; color: {color}; font-size: 12px;")
        border, hover_border = ("#30323c", "#454857") if ok else ("#6b5a2a", "#8a7436")
        self.setStyleSheet(
            f"QFrame#modelChip {{ background-color: #17181d; border: 1px solid {border}; border-radius: 10px; }}"
            f"QFrame#modelChip:hover {{ background-color: #23242c; border: 1px solid {hover_border}; }}"
        )

    def mousePressEvent(self, event):  # pylint: disable=invalid-name
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):  # pylint: disable=invalid-name
        self.context_requested.emit(event.globalPos())


class SidebarFrame(QFrame):
    """サイズが変わったときに知らせる左サイドバー（プロジェクト欄の高さを 1/4 までに保つため）"""
    resized = pyqtSignal()

    def resizeEvent(self, e):  # pylint: disable=invalid-name
        super().resizeEvent(e)
        self.resized.emit()


class ProjectHome(QWidget):
    """プロジェクトのトップ画面（中央）: タイトル・プロンプト入力（添付つき）・過去のチャット一覧"""
    submitted = pyqtSignal(str)
    chat_opened = pyqtSignal(str)
    chat_menu_requested = pyqtSignal(str, QPoint)
    more_requested = pyqtSignal(QPoint)
    panel_requested = pyqtSignal()
    attach_requested = pyqtSignal(object)    # 「＋」ボタン（メニューの表示位置の基準）
    image_pasted = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background-color: {CLR_BG};")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(0)

        bar = QHBoxLayout()
        bar.addStretch(1)
        self.btn_panel = QPushButton("⚙ プロジェクト設定 ▸")
        self.btn_panel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel.setToolTip("プロジェクトの設定を右側に開きます")
        self.btn_panel.setStyleSheet(TOOL_BTN_QSS)
        self.btn_panel.clicked.connect(self.panel_requested.emit)
        bar.addWidget(self.btn_panel)
        self.btn_more = QPushButton("⋮")
        self.btn_more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_more.setFixedSize(32, 30)
        self.btn_more.setToolTip("名前の変更・削除")
        self.btn_more.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 0; font-weight: bold; }")
        self.btn_more.clicked.connect(lambda: self.more_requested.emit(
            self.btn_more.mapToGlobal(QPoint(0, self.btn_more.height() + 2))))
        bar.addWidget(self.btn_more)
        outer.addLayout(bar)

        mid = QHBoxLayout()
        mid.addStretch(1)
        column = QWidget()
        column.setMaximumWidth(780)
        column.setStyleSheet("background: transparent;")
        mid.addWidget(column, stretch=100)
        mid.addStretch(1)
        outer.addLayout(mid, stretch=1)

        col = QVBoxLayout(column)
        col.setContentsMargins(0, 8, 0, 0)
        col.setSpacing(10)
        self.lbl_title = QLabel("")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet("color: #ffffff; font-size: 26px; font-weight: bold;")
        col.addWidget(self.lbl_title)
        self.lbl_sub = QLabel("")
        self.lbl_sub.setWordWrap(True)
        self.lbl_sub.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px;")
        col.addWidget(self.lbl_sub)

        self.input_frame = QFrame()
        self.input_frame.setObjectName("homeInput")
        self._style_input(False)
        in_lay = QVBoxLayout(self.input_frame)
        in_lay.setContentsMargins(12, 10, 10, 8)
        in_lay.setSpacing(8)
        self.attach_bar = QWidget()
        self.attach_bar.setStyleSheet("background: transparent;")
        self.attach_layout = FlowLayout(self.attach_bar, hspacing=6, vspacing=6)
        self.attach_bar.hide()
        in_lay.addWidget(self.attach_bar)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_attach = QPushButton("+")
        self.btn_attach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_attach.setToolTip("このチャットだけに付く添付（画像・ファイル・テキスト）")
        self.btn_attach.setFixedSize(40, 40)
        self.btn_attach.setStyleSheet(ATTACH_BTN_QSS)
        self.btn_attach.clicked.connect(lambda: self.attach_requested.emit(self.btn_attach))
        row.addWidget(self.btn_attach, alignment=Qt.AlignmentFlag.AlignBottom)
        self.input_box = PromptInputEdit()
        self.input_box.setPlaceholderText("このプロジェクトで新しいチャットを始める…")
        self.input_box.setAcceptRichText(False)
        self.input_box.setFixedHeight(76)
        self.input_box.setStyleSheet(
            f"QTextEdit {{ background-color: transparent; color: {CLR_TEXT}; border: none; font-size: 14px; }}"
        )
        self.input_box.submit_requested.connect(self._submit)
        self.input_box.focus_changed.connect(self._style_input)
        self.input_box.image_pasted.connect(self.image_pasted.emit)
        row.addWidget(self.input_box, stretch=1)
        self.btn_send = QPushButton("➤")
        self.btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send.setFixedSize(40, 40)
        self.btn_send.setStyleSheet("""
            QPushButton { background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6870ff, stop:1 #4b52d8);
                          color: white; font-size: 16px; border: 1px solid #7d84ff; border-radius: 12px; }
            QPushButton:hover { background-color: #7c84ff; border-color: #b4b9ff; }
            QPushButton:disabled { background-color: #3d404c; color: #80828f; border-color: #4b4e5e; }
        """)
        self.btn_send.clicked.connect(self._submit)
        row.addWidget(self.btn_send, alignment=Qt.AlignmentFlag.AlignBottom)
        in_lay.addLayout(row)
        hint = QLabel("Ctrl + Enter で送信すると、このプロジェクト内に新しいチャットを作ります。添付はそのチャットだけに付きます")
        hint.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; background: transparent;")
        in_lay.addWidget(hint)
        col.addWidget(self.input_frame)

        self.lbl_list = QLabel("最近の項目")
        self.lbl_list.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; font-weight: bold; margin-top: 12px;")
        col.addWidget(self.lbl_list)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } "
                             "QScrollArea > QWidget > QWidget { background: transparent; }")
        host = QWidget()
        self.rows = QVBoxLayout(host)
        self.rows.setContentsMargins(0, 0, 8, 0)
        self.rows.setSpacing(6)
        scroll.setWidget(host)
        col.addWidget(scroll, stretch=1)

    def _style_input(self, focused: bool = False):
        border = CLR_USER_BUBBLE if focused else CLR_INPUT_BORDER
        self.input_frame.setStyleSheet(
            f"QFrame#homeInput {{ background-color: {CLR_INPUT_BG}; border: 1px solid {border}; border-radius: 16px; }}"
        )

    def _submit(self):
        if self.btn_send.isEnabled():
            self.submitted.emit(self.input_box.toPlainText().strip())   # 本文が空でも、添付があれば受け付ける（判定は呼び出し側）

    def clear_input(self):
        self.input_box.clear()

    def set_busy(self, busy: bool):
        self.btn_send.setEnabled(not busy)
        self.btn_send.setToolTip("生成中は新しいチャットを始められません" if busy else "")

    def set_project(self, name: str, subtitle: str, chats: List[tuple]):
        """chats: [(chat_id, タイトル, 時刻表示)]（新しい順）"""
        self.lbl_title.setText(f"📁 {name}")
        self.lbl_sub.setText(subtitle)
        clear_layout(self.rows)
        if not chats:
            empty = QLabel("まだチャットがありません。上の入力欄から最初のチャットを始めましょう。")
            empty.setWordWrap(True)
            empty.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 13px; padding: 12px 4px;")
            self.rows.addWidget(empty)
        for chat_id, title, when in chats:
            row = ChatRow(title, when)
            row.clicked.connect(lambda cid=chat_id: self.chat_opened.emit(cid))
            row.menu_requested.connect(lambda pos, cid=chat_id: self.chat_menu_requested.emit(cid, pos))
            self.rows.addWidget(row)
        self.rows.addStretch(1)


class ProjectFilesBox(QWidget):
    """プロジェクト共通の添付資料の一覧（追加・チェックして一括削除）。プロジェクト設定とチャット内設定で共用する"""
    add_clicked = pyqtSignal()
    remove_selected = pyqtSignal(list)     # 削除する資料の番号（files の添字）

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checks: List[QCheckBox] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(6)
        title = _make_label("📎 プロジェクト共通の添付資料（全文を常に注入）", 0)
        title.setToolTip(rich_tip(
            "このプロジェクトの全チャットから参照される資料です（テキスト系ファイルのみ）。\n"
            "内容は常にコンテキストへ含まれるため、大きなファイルは Ctx を圧迫します。\n"
            "チャット画面から個別に添付したファイルは、そのチャットの会話だけに残ります。\n"
            "チェックを入れて「選択した資料を削除」で、まとめて削除できます。"
        ))
        lay.addWidget(title)
        self.chk_all = QCheckBox("すべて選択")
        style_checkbox(self.chk_all, font_px=12)
        self.chk_all.toggled.connect(self._on_all_toggled)
        lay.addWidget(self.chk_all)
        self.rows_host = QWidget()
        self.rows = QVBoxLayout(self.rows_host)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(4)
        lay.addWidget(self.rows_host)
        self.lbl_total = QLabel("")
        self.lbl_total.setWordWrap(True)
        self.lbl_total.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        lay.addWidget(self.lbl_total)
        self.btn_delete = QPushButton("🗑 選択した資料を削除")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_delete.clicked.connect(lambda: self.remove_selected.emit(
            [i for i, c in enumerate(self._checks) if c.isChecked()]))
        lay.addWidget(self.btn_delete)
        self.btn_add = QPushButton("＋ ファイルを追加（全文を常に注入）")
        self.btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add.setStyleSheet(TOOL_BTN_QSS)
        self.btn_add.clicked.connect(self.add_clicked.emit)
        lay.addWidget(self.btn_add)

    def _on_all_toggled(self, on: bool):
        for c in self._checks:
            c.blockSignals(True)
            c.setChecked(on)
            c.blockSignals(False)
        self._update_delete()

    def _update_delete(self):
        n = sum(1 for c in self._checks if c.isChecked())
        self.btn_delete.setEnabled(n > 0)
        self.btn_delete.setText(f"🗑 選択した資料を削除（{n}件）" if n else "🗑 選択した資料を削除")

    def set_files(self, files: List[Dict[str, Any]]):
        clear_layout(self.rows)
        self._checks = []
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(False)
        self.chk_all.blockSignals(False)
        for f in files:
            name = str(f.get("name", ""))
            chars = len(str(f.get("text", "")))
            shown = name if len(name) <= 22 else name[:21] + "…"
            row = QFrame()
            row.setObjectName("fileRow")
            row.setStyleSheet(
                f"QFrame#fileRow {{ background-color: {CLR_INPUT_BG}; border: 1px solid {CLR_INPUT_BORDER}; border-radius: 8px; }}"
                f"QFrame#fileRow:hover {{ border: 1px solid {CLR_USER_BUBBLE}; }}"
                "QLabel { background: transparent; border: none; }"
            )
            h = QHBoxLayout(row)
            h.setContentsMargins(10, 6, 10, 6)
            h.setSpacing(6)
            cb = QCheckBox(f"📄 {shown}")
            style_checkbox(cb, font_px=12)
            cb.setToolTip(f"{name}（{chars:,}文字{'・先頭のみ' if f.get('truncated') else ''}）")
            cb.toggled.connect(lambda _on: self._update_delete())
            self._checks.append(cb)
            h.addWidget(cb, stretch=1)
            size = QLabel(f"{chars:,}文字")
            size.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
            h.addWidget(size)
            self.rows.addWidget(row)
        if files:
            tokens = sum(attachments.estimate_tokens(str(f.get("text", ""))) for f in files)
            self.lbl_total.setText(f"{len(files)} 件 ・ 推定 約 {tokens:,} トークン（常にコンテキストへ含まれます）")
        else:
            self.lbl_total.setText("まだ添付されていません")
        self.chk_all.setVisible(bool(files))
        self.btn_delete.setVisible(bool(files))
        self._update_delete()
        self.btn_add.setEnabled(len(files) < attachments.MAX_PROJECT_FILES)


class RagFilesBox(QWidget):
    """プロジェクトの「RAG 用の資料」: 埋め込みモデル名・インデックスの状態・資料の一覧・追加 / 削除 / 再構築。
    プロジェクト設定とチャット内設定で共用する。モデル名のラベルを右クリックすると、グローバル設定へ移動できる"""
    add_clicked = pyqtSignal()
    remove_selected = pyqtSignal(list)      # 削除する資料の ID（DB 上の files.id）
    add_folder_clicked = pyqtSignal()
    rebuild_clicked = pyqtSignal()
    cancel_clicked = pyqtSignal()
    settings_requested = pyqtSignal()
    model_chosen = pyqtSignal(str)          # このプロジェクトの埋め込みモデル（"" は既定に従う）

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checks: List[tuple] = []      # (チェックボックス, files.id)
        self._choices_provider: Any = None  # () -> ([(パス, 表示名)], 現在のプロジェクト個別の選択)
        self._busy = False
        self._has_files = False
        self._needs_rebuild = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(6)
        title = _make_label("🔎 RAG 用の資料（検索して必要な部分だけ使う）", 0)
        title.setWordWrap(True)
        title.setToolTip(rich_tip(
            "資料を細かく分けて索引（インデックス）を作り、質問ごとに関係する部分だけをコンテキストへ入れます。\n"
            "大きな資料でもコンテキストをほとんど使いません。\n"
            "資料が小さいとき（コンテキストの約 35% 以内）は、検索せず全文を入れます。"
            "「要約して」などの依頼では、各資料の冒頭・末尾の抜粋も加えます。\n"
            "回答の下の「📚 参照した資料」で、使われた箇所を確認できます。\n"
            "対象はテキスト系ファイル（txt / md / docx / pdf / ソースコードなど）です。"
        ))
        lay.addWidget(title)
        self.chip = ModelChip()
        self.chip.setToolTip(rich_tip("クリック: このプロジェクトの埋め込みモデルを選ぶ\n右クリック: 埋め込みモデルの設定を開く"))
        self.chip.clicked.connect(self._on_model_click)
        self.chip.context_requested.connect(self._on_model_menu)
        lay.addWidget(self.chip)
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        lay.addWidget(self.lbl_state)

        self.chk_all = QCheckBox("すべて選択")
        style_checkbox(self.chk_all, font_px=12)
        self.chk_all.toggled.connect(self._on_all_toggled)
        lay.addWidget(self.chk_all)
        self.rows_host = QWidget()
        self.rows = QVBoxLayout(self.rows_host)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(4)
        lay.addWidget(self.rows_host)

        self.progress_box = QWidget()
        pv = QVBoxLayout(self.progress_box)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(4)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.bar.setStyleSheet(
            "QProgressBar { background-color: #3a3c47; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }"
            f"QProgressBar::chunk {{ background-color: {CLR_USER_BUBBLE}; border-radius: 3px; }}"
        )
        pv.addWidget(self.bar)
        prow = QHBoxLayout()
        self.lbl_progress = QLabel("")
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.setStyleSheet(f"color: {CLR_TEXT}; font-size: 11px;")
        prow.addWidget(self.lbl_progress, stretch=1)
        self.btn_cancel = QPushButton("中止")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_cancel.clicked.connect(self.cancel_clicked.emit)
        prow.addWidget(self.btn_cancel)
        pv.addLayout(prow)
        self.progress_box.hide()
        lay.addWidget(self.progress_box)

        self.btn_delete = QPushButton("🗑 選択した資料を削除")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_delete.clicked.connect(lambda: self.remove_selected.emit([fid for cb, fid in self._checks if cb.isChecked()]))
        lay.addWidget(self.btn_delete)
        self.btn_rebuild = QPushButton("🔄 インデックスを再構築")
        self.btn_rebuild.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rebuild.setToolTip(rich_tip(
            "保存済みの資料を、現在の埋め込みモデルで索引し直します。\n"
            "埋め込みモデルを変えたときは必要です（途中で中止しても、元の索引は残ります）。"))
        self.btn_rebuild.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_rebuild.clicked.connect(self.rebuild_clicked.emit)
        lay.addWidget(self.btn_rebuild)
        self.btn_add = QPushButton("＋ RAG 用ファイルを追加")
        self.btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_add.clicked.connect(self.add_clicked.emit)
        lay.addWidget(self.btn_add)
        self.btn_add_folder = QPushButton("📁 フォルダを追加（サブフォルダも含む）")
        self.btn_add_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_folder.setToolTip(rich_tip(
            "選んだフォルダと、その下のすべてのサブフォルダにあるファイルをまとめて RAG 用の資料へ追加します。\n"
            "txt / md / docx / pdf / pptx / xlsx / ソースコードなど、読み取れるものだけを対象にし、画像・実行ファイル・圧縮ファイルなどは除外します。"))
        self.btn_add_folder.setStyleSheet(TOOL_BTN_QSS + "QPushButton:disabled { color: #5a5c68; }")
        self.btn_add_folder.clicked.connect(self.add_folder_clicked.emit)
        lay.addWidget(self.btn_add_folder)

    def set_choices_provider(self, provider):
        self._choices_provider = provider

    def _on_model_menu(self, global_pos):
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        action = menu.addAction("⚙ 埋め込みモデルの設定を開く")
        if menu.exec(global_pos) == action:
            self.settings_requested.emit()

    def _on_model_click(self):
        if self._busy or self._choices_provider is None:
            return
        choices, current = self._choices_provider()
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        for path, label in choices:
            action = menu.addAction(("✔ " if path == current else "　 ") + label)
            action.setData(path)
        menu.addSeparator()
        act_settings = menu.addAction("⚙ 埋め込みモデルの設定を開く")
        menu.setMinimumWidth(self.chip.width())
        chosen = menu.exec(self.chip.mapToGlobal(QPoint(0, self.chip.height() + 2)))
        if chosen is None:
            return
        if chosen == act_settings:
            self.settings_requested.emit()
        else:
            self.model_chosen.emit(str(chosen.data() or ""))

    def _on_all_toggled(self, on: bool):
        for cb, _ in self._checks:
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._refresh_buttons()

    def _refresh_buttons(self):
        n = sum(1 for cb, _ in self._checks if cb.isChecked())
        self.btn_delete.setVisible(self._has_files)
        self.btn_delete.setEnabled(n > 0 and not self._busy)
        self.btn_delete.setText(f"🗑 選択した資料を削除（{n}件）" if n else "🗑 選択した資料を削除")
        self.btn_rebuild.setVisible(self._has_files)
        self.btn_rebuild.setEnabled(not self._busy)
        self.btn_rebuild.setText("🔄 インデックスを再構築（必要です）" if self._needs_rebuild else "🔄 インデックスを再構築")
        self.btn_add.setEnabled(not self._busy)
        self.btn_add_folder.setEnabled(not self._busy)
        self.chk_all.setVisible(self._has_files)

    def set_info(self, model_text: str, model_ok: bool, files: List[Dict[str, Any]], state_text: str,
                 state_warn: bool, needs_rebuild: bool):
        self.chip.set_state(model_text, model_ok)
        self.lbl_state.setText(state_text)
        self.lbl_state.setStyleSheet(f"color: {CLR_WARNING if state_warn else CLR_SUBTEXT}; font-size: 11px;")
        self._needs_rebuild = needs_rebuild
        self._has_files = bool(files)
        clear_layout(self.rows)
        self._checks = []
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(False)
        self.chk_all.blockSignals(False)
        for f in files:
            name = str(f.get("name", ""))
            shown = name if len(name) <= 22 else name[:21] + "…"
            row = QFrame()
            row.setObjectName("ragRow")
            row.setStyleSheet(
                f"QFrame#ragRow {{ background-color: {CLR_INPUT_BG}; border: 1px solid {CLR_INPUT_BORDER}; border-radius: 8px; }}"
                f"QFrame#ragRow:hover {{ border: 1px solid {CLR_USER_BUBBLE}; }}"
                "QLabel { background: transparent; border: none; }"
            )
            h = QHBoxLayout(row)
            h.setContentsMargins(10, 6, 10, 6)
            h.setSpacing(6)
            cb = QCheckBox(f"🔎 {shown}")
            style_checkbox(cb, font_px=12)
            cb.setToolTip(f"{name}（{f.get('n_chars', 0):,}文字・{f.get('n_chunks', 0):,}部分）")
            cb.toggled.connect(lambda _on: self._refresh_buttons())
            self._checks.append((cb, int(f["id"])))
            h.addWidget(cb, stretch=1)
            size = QLabel(f"{f.get('n_chunks', 0):,}部分")
            size.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
            h.addWidget(size)
            self.rows.addWidget(row)
        self._refresh_buttons()

    def set_busy(self, busy: bool, progress: Optional[tuple] = None):
        """インデックス作成中の表示。progress: (表示文, 進捗 0.0〜1.0 / None=不明)"""
        self._busy = busy
        self.progress_box.setVisible(busy)
        if busy and progress:
            text, fraction = progress
            self.lbl_progress.setText(text)
            if fraction is None:
                self.bar.setRange(0, 0)
            else:
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(fraction * 1000))
            self.btn_cancel.setEnabled(not text.startswith("中止"))
        self._refresh_buttons()


# ---------------------------------------------------------------------------
# メインウィンドウ
# ---------------------------------------------------------------------------
class LocalLlmAppUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Local GGUF AI Desktop")
        self.resize(1200, 800)
        self.setMinimumSize(420, 320)   # 小さく縮められるように（分割表示・スナップ用）
        self.setStyleSheet(f"background-color: {CLR_BG};")

        self.current_chat_id: Optional[str] = None
        self.chat_history = []
        self.chats_map: Dict[str, Dict[str, Any]] = {}

        # バックグラウンド生成の専用ターゲット情報
        self.generating_chat_id: Optional[str] = None
        self.gen_config: Dict[str, Any] = {}   # 生成開始時点の設定スナップショット（保存時に使う）
        self.current_ai_response = ""
        self.chunk_count = 0
        self.notice_text = ""
        self.usage_info = None

        self.start_time = 0.0
        self.load_end_time = None
        self.thinking_end_time = None
        self.is_generating = False
        self.current_status = "idle"
        self.last_chunk_time = 0.0  # タイムアウト検知用
        self.worker: Optional[StreamWorker] = None
        self.regen_backup: Optional[tuple] = None  # (chat_id, 再生成で取り除いた末尾メッセージ) 失敗時に復元する
        self.workers = set()        # 実行中スレッドの参照を保持（GCで破棄されるのを防ぐ）
        self.load_worker: Optional[ModelLoadWorker] = None   # モデル先読み中のスレッド
        self.load_started = 0.0
        self.load_fraction: Optional[float] = None   # ロード進捗 0.0〜1.0（ロード中だけ値を持つ）
        self._load_qss = ""
        self.load_timer = QTimer(self)               # 先読み中の経過時間をボタンへ表示する
        self.load_timer.setInterval(500)
        self.load_timer.timeout.connect(self.on_load_tick)

        self._live_dirty = False
        self._last_loading_tick = -1
        self._loading_settings = True   # 起動/復元中は設定の自動保存を抑止する

        self._gpu_warned = False                     # GPU 非対応ビルドの案内は一度だけ出す
        self.pending_images = []
        self.pending_files: List[Dict[str, Any]] = []   # 添付予定のテキスト系ファイル（抽出済みの本文を保持）
        self.app_settings = storage.load_settings()

        # 設定の優先順位: チャット画面での操作(chat_overrides) > モデルごとの個人設定 > 旧グローバル値 > 初期値
        self.chat_overrides: Dict[str, Any] = {}
        self.can_vision = False                      # 現在のモデルが画像入力に対応しているか（mmproj の有無）
        self.can_think = False                       # 現在のモデルが思考に対応しているか（チャットテンプレートで判定）
        self.think_expanded: set = set()             # 全文を開いている思考プロセスのメッセージ番号（表示中のチャットのみ）
        self._last_gen_model: Optional[str] = None   # 直前の生成で使ったモデル / 画像入力の有無（切り替え案内用）
        self._last_gen_vision: Optional[bool] = None
        self._active_model: Optional[str] = None
        self._panel_loading = False                  # チャット設定パネルへ値を流し込み中は変更イベントを無視する
        self._toolbar_loading = False                # ツールバー(Ctx/Temp)へ値を流し込み中は変更イベントを無視する
        self._defaults_loading = False               # 既定値ページへ値を流し込み中は変更イベントを無視する
        self._nav_open: Optional[str] = None             # 設定画面の左メニューで開いている見出し（"llm" / "embed" / None）
        self.defaults_model: Optional[str] = None    # 既定値ページで編集中のモデル
        self.hub_page: Any = None                    # Hugging Face モデル検索画面（初めて開くときに作る）
        self.current_project_id: Optional[str] = None   # 開いているプロジェクト（通常のチャットでは None）
        self.projects_map: Dict[str, Dict[str, Any]] = {}
        self.rag_worker: Optional[RagIndexWorker] = None    # RAG のインデックス作成中のスレッド
        self._rag_project_id: Optional[str] = None          # インデックス作成の対象プロジェクト
        self._rag_progress: Optional[tuple] = None          # (表示文, 進捗 0.0〜1.0 / None)
        self._rag_pending: Optional[tuple] = None           # 生成の完了後に始めるジョブ (ジョブ, 続きのジョブ)
        self._after_index: Any = None                       # インデックス作成の完了後に実行する処理（待たせた送信）
        self._rag_loading = False                           # RAG 設定へ値を流し込み中は変更イベントを無視する
        self.current_rag: Optional[Dict[str, Any]] = None   # 生成中の応答が参照した資料
        self.refs_expanded: set = set()                     # 参照した資料を開いているメッセージ番号
        self._proj_loading = False                   # プロジェクト設定パネルへ値を流し込み中は変更イベントを無視する
        self._dirty_projects: set = set()            # 保存待ちのプロジェクト ID
        self._pasted_images: set = set()             # Ctrl+V で貼り付けた（まだ送信していない）画像ファイル
        self._project_save_timer = QTimer(self)      # プロジェクト設定の変更は 0.5 秒まとめて保存する
        self._project_save_timer.setSingleShot(True)
        self._project_save_timer.setInterval(500)
        self._project_save_timer.timeout.connect(self.flush_project)
        self._panel_save_timer = QTimer(self)        # チャット設定の変更は 0.5 秒まとめて履歴ファイルへ保存する
        self._panel_save_timer.setSingleShot(True)
        self._panel_save_timer.setInterval(500)
        self._panel_save_timer.timeout.connect(self.flush_panel_chat)
        self._defaults_save_timer = QTimer(self)     # 既定値の変更は 0.5 秒まとめて settings.json へ保存する
        self._defaults_save_timer.setSingleShot(True)
        self._defaults_save_timer.setInterval(500)
        self._defaults_save_timer.timeout.connect(self.flush_settings)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.on_timer_tick)

        self.init_ui()
        future_fx.install(self)   # 近未来テーマの背景・枠線の演出（ダークのときは何もしない）
        self.setup_shortcuts()

        self.reload_models()
        self.sync_toolbar()
        self.refresh_settings_panel()
        self._loading_settings = False

        self.refresh_project_list()
        self.refresh_history_list()
        self.reset_chat()
        QTimer.singleShot(0, self.reset_input_height)

    # ------------------------------------------------------------------ UI構築
    def reset_input_height(self):
        """入力欄を標準の高さへ戻す（境目のドラッグで変えた高さを、起動時の状態にそろえる）"""
        total = sum(self.chat_split.sizes())
        if total > 0:
            self.chat_split.setSizes([max(120, total - 100), 100])

    def setup_shortcuts(self):
        """便利操作用のショートカットキー登録"""
        self.shortcut_new = QShortcut(QKeySequence("Ctrl+N"), self)
        self.shortcut_new.activated.connect(self.reset_chat)

    def init_ui(self):
        main_widget = QWidget()
        self.stack = QStackedWidget()          # 0: チャット画面 / 1: 設定画面（アプリ内の別画面）
        self.stack.addWidget(main_widget)
        self.setCentralWidget(self.stack)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet("QSplitter::handle { background-color: #343a78; width: 1px; } QSplitter::handle:hover { background-color: #5b63f0; }")
        main_layout.addWidget(splitter)

        # --- ① 左側サイドバー ---
        sidebar_frame = SidebarFrame()
        self.sidebar_frame = sidebar_frame
        sidebar_frame.setStyleSheet(f"background-color: {CLR_SIDEBAR}; border: none;")
        sidebar_frame.setMinimumWidth(180)
        sidebar_frame.setMaximumWidth(380)
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setContentsMargins(15, 16, 15, 16)
        sidebar_layout.setSpacing(10)

        proj_row = QHBoxLayout()
        proj_row.setSpacing(6)
        self.btn_projects = QPushButton("▾  📁 プロジェクト")
        self.btn_projects.setCheckable(True)
        self.btn_projects.setChecked(True)
        self.btn_projects.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_projects.setToolTip("プロジェクト一覧の表示・非表示")
        self.btn_projects.setStyleSheet(SIDEBAR_BTN_QSS)
        self.btn_projects.setFixedHeight(32)
        self.btn_projects.toggled.connect(self.on_projects_toggled)
        proj_row.addWidget(self.btn_projects, stretch=1)
        self.btn_new_project = QPushButton("＋")
        self.btn_new_project.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_project.setFixedSize(32, 32)
        self.btn_new_project.setToolTip("新しいプロジェクトを作成")
        self.btn_new_project.setStyleSheet(TOOL_BTN_QSS + "QPushButton { padding: 0; border-radius: 10px; font-size: 16px; font-weight: bold; }")
        self.btn_new_project.clicked.connect(self.create_project_dialog)
        proj_row.addWidget(self.btn_new_project)
        sidebar_layout.addLayout(proj_row)

        self.project_list = QListWidget()
        self.project_list.setStyleSheet(f"""
            QListWidget {{ background-color: transparent; color: {CLR_TEXT}; border: none; font-size: 13px; outline: none; }}
            QListWidget::item {{ padding: 5px 10px; margin-bottom: 3px; border-radius: 8px; border: 1px solid #24262d; }}
            QListWidget::item:selected {{ background-color: #2d2f38; color: #ffffff; border: 1px solid #4b4e5e; }}
            QListWidget::item:hover:!selected {{ background-color: #262830; border: 1px solid #3a3d49; }}
        """)
        self.project_list.setToolTip("クリックでプロジェクトを開く / 右クリックで名前変更・削除")
        self.project_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.project_list.itemClicked.connect(self.on_project_item_clicked)
        self.project_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.project_list.customContextMenuRequested.connect(self.show_project_menu)
        sidebar_layout.addWidget(self.project_list)
        sidebar_frame.resized.connect(self.update_project_list_height)

        btn_new_chat = QPushButton("＋ 新しいチャット")
        btn_new_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_new_chat.setFixedHeight(32)
        btn_new_chat.setToolTip("新しいチャットを開始 (Ctrl+N)")
        btn_new_chat.setStyleSheet(SIDEBAR_ACCENT_BTN_QSS)
        btn_new_chat.clicked.connect(self.reset_chat)
        sidebar_layout.addWidget(btn_new_chat)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("🔍 履歴を検索")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.setStyleSheet(INPUT_QSS + "QLineEdit { padding: 1px 10px; }")
        self.search_box.setFixedHeight(24)
        self.search_box.textChanged.connect(lambda _: self.refresh_history_list())
        sidebar_layout.addWidget(self.search_box)

        lbl_history = QLabel("会話履歴")
        lbl_history.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; font-weight: bold;")
        lbl_history.setWordWrap(True)
        lbl_history.setToolTip("右クリックで名前変更・削除・エクスポート")
        sidebar_layout.addWidget(lbl_history)

        self.history_list = QListWidget()
        self.history_list.setStyleSheet(f"""
            QListWidget {{
                background-color: transparent;
                color: {CLR_TEXT};
                border: none;
                font-size: 13px;
                outline: none;
            }}
            QListWidget::item {{
                padding: 6px 10px;
                margin-bottom: 3px;
                border-radius: 8px;
                border: 1px solid #24262d;
            }}
            QListWidget::item:selected {{ background-color: #2d2f38; color: #ffffff; border: 1px solid #4b4e5e; }}
            QListWidget::item:hover:!selected {{ background-color: #262830; border: 1px solid #3a3d49; }}
        """)
        self.history_list.setToolTip("右クリックで名前変更・削除・エクスポート")
        self.history_list.itemClicked.connect(self.on_history_selected)
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self.show_history_menu)
        sidebar_layout.addWidget(self.history_list)

        self.btn_open_settings = QPushButton("⚙ 設定")
        self.btn_open_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_settings.setFixedHeight(29)
        self.btn_open_settings.setToolTip("モデルごとのデフォルト設定（Ctx・Temp など）を編集します")
        self.btn_open_settings.setStyleSheet(TOOL_BTN_QSS)
        self.btn_open_settings.clicked.connect(self.open_defaults_page)
        sidebar_layout.addWidget(self.btn_open_settings)
        splitter.addWidget(sidebar_frame)

        # --- ② 右側メインエリア ---
        main_frame = QFrame()
        main_frame.setStyleSheet(f"background-color: {CLR_BG}; border: none;")
        main_area_layout = QVBoxLayout(main_frame)
        main_area_layout.setContentsMargins(20, 20, 20, 20)
        main_area_layout.setSpacing(8)

        # ツールバー: モデル / Ctx / Temp / 設定パネル開閉
        row1 = FlowLayout(hspacing=8, vspacing=6)   # 幅が足りなければ折り返す

        self.model_selector = ModelComboBox()
        self.model_selector.aboutToShowPopup.connect(self.refresh_model_list)
        self.model_selector.setStyleSheet(INPUT_QSS + "QComboBox { min-width: 200px; }")
        self.model_selector.currentIndexChanged.connect(self.on_model_changed)
        row1.addWidget(_pair(_make_label("使用モデル:", 0), self.model_selector))

        self.ctx_selector = QComboBox()
        self.ctx_selector.addItems(["2048", "4096", "8192", "16384", "32768"])
        self.ctx_selector.setCurrentText("4096")
        self.ctx_selector.setToolTip("このチャットだけに有効です（既定値は左下の「設定」で変更）。変更後の次回の送信時に反映されます（モデルを再ロードします）")
        self.ctx_selector.setStyleSheet(INPUT_QSS)
        self.ctx_selector.currentIndexChanged.connect(self.on_toolbar_changed)
        row1.addWidget(_pair(_make_label("Ctx:", 0), self.ctx_selector))

        self.temp_spinbox = QDoubleSpinBox()
        self.temp_spinbox.setRange(0.0, 2.0)
        self.temp_spinbox.setSingleStep(0.1)
        self.temp_spinbox.setValue(0.7)
        self.temp_spinbox.setDecimals(2)
        self.temp_spinbox.setToolTip("0.0: 厳密・論理的 ~ 1.0+: 創造的")
        self.temp_spinbox.setStyleSheet(INPUT_QSS + spin_button_qss())
        self.temp_spinbox.valueChanged.connect(self.on_toolbar_changed)
        row1.addWidget(_pair(_make_label("Temp:", 0), self.temp_spinbox))

        self.btn_load_model = QPushButton("📥 モデルをロード")
        self.btn_load_model.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_model.setMinimumWidth(150)
        self.btn_load_model.setStyleSheet(LOAD_BTN_QSS)
        self._load_qss = LOAD_BTN_QSS
        self.btn_load_model.clicked.connect(self.on_load_button_clicked)
        self.btn_load_model.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_load_model.customContextMenuRequested.connect(self.show_load_menu)
        row1.addWidget(self.btn_load_model)


        self.btn_chat_settings_open = QPushButton("⚙ チャット設定 ▸")
        self.btn_chat_settings_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_chat_settings_open.setToolTip("このチャットだけの設定を右側に開きます")
        self.btn_chat_settings_open.setStyleSheet(TOOL_BTN_QSS)
        self.btn_chat_settings_open.clicked.connect(lambda: self.toggle_settings_panel(True))
        row1.addWidget(self.btn_chat_settings_open)

        main_area_layout.addLayout(row1)
        guard_wheel(self.model_selector, self.ctx_selector, self.temp_spinbox)

        # モデルメタデータ情報 / 使用状況
        info_row = QHBoxLayout()
        self.btn_back_project = QPushButton("📁 プロジェクトへ")
        self.btn_back_project.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back_project.setToolTip("プロジェクトのトップへ戻ります")
        self.btn_back_project.setStyleSheet(TOOL_BTN_QSS + "QPushButton { font-size: 12px; padding: 4px 12px; }")
        self.btn_back_project.clicked.connect(self.back_to_project_home)
        self.btn_back_project.hide()
        info_row.addWidget(self.btn_back_project)
        self.lbl_model_info = QLabel("モデル情報: -")
        self.lbl_model_info.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        self.lbl_model_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)   # 長い文字で最小幅を押し上げない
        info_row.addWidget(self.lbl_model_info)
        info_row.addStretch()
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        info_row.addWidget(self.lbl_status)
        main_area_layout.addLayout(info_row)

        # チャット表示エリア（メッセージごとに角丸の吹き出しを並べる。リンク形式の操作は anchorClicked で受ける）
        self.chat_display = ChatView()
        self.chat_display.anchorClicked.connect(self.on_anchor_clicked)
        self.chat_display.questionRequested.connect(self.on_selection_question)
        self.chat_display.setMinimumHeight(120)
        # チャット表示と入力欄の境目をドラッグすると、入力欄の高さを変えられる（長いプロンプトを見渡せる）
        self.chat_split = GripSplitter(Qt.Orientation.Vertical)
        self.chat_split.setChildrenCollapsible(False)
        self.chat_split.setHandleWidth(12)
        self.chat_split.addWidget(self.chat_display)
        main_area_layout.addWidget(self.chat_split, stretch=1)
        bottom_host = QWidget()
        bottom_lay = QVBoxLayout(bottom_host)
        bottom_lay.setContentsMargins(0, 0, 0, 0)
        bottom_lay.setSpacing(8)

        # 添付バー（添付時のみ表示。ファイルごとのチップをクリックで、そのファイルだけ解除）
        self.attach_bar = QWidget()
        self.attach_layout = FlowLayout(self.attach_bar, hspacing=6, vspacing=6)
        self.attach_bar.hide()
        bottom_lay.addWidget(self.attach_bar)

        # プロンプト入力エリア
        input_container = QFrame()
        input_container.setObjectName("inputContainer")
        self.input_container = input_container
        self._style_input_container(False)
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(28)
        shadow.setColor(QColor(0, 0, 0, 140))
        shadow.setOffset(0, 6)
        self.input_shadow = shadow
        input_container.setGraphicsEffect(shadow)

        input_layout = QHBoxLayout(input_container)
        input_layout.setContentsMargins(15, 10, 10, 10)
        input_layout.setSpacing(10)

        self.btn_attach = QPushButton("+")
        self.btn_attach.setToolTip("添付（画像・ファイル・テキスト）")
        self.btn_attach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_attach.setFixedSize(45, 45)
        self.btn_attach.setStyleSheet(ATTACH_BTN_QSS)
        self.btn_attach.clicked.connect(lambda: self.show_attach_menu(self.btn_attach))
        # 📎 の上に「思考」チェックボックス（思考モデルのときだけ表示）
        self.chk_think = QCheckBox("🧠 思考")
        style_checkbox(self.chk_think, font_px=12)
        self.chk_think.setToolTip(
            "オン: 思考してから回答 / オフ: 思考せずにすぐ回答\nこのチャットだけの設定です（既定値は左下の「設定」）"
        )
        self.chk_think.toggled.connect(self.on_think_toggled)
        self.chk_think.hide()
        self.chk_memory = QCheckBox("🧠 メモリ")
        style_checkbox(self.chk_memory, font_px=12)
        self.chk_memory.setChecked(True)
        self.chk_memory.setToolTip("オン: 保存したユーザー情報を回答のコンテキストに含めます。オフ: この回答では参照しません。")
        attach_col = QWidget()
        attach_col.setStyleSheet("background: transparent;")   # 入力コンテナの色を透過させる
        col_layout = QVBoxLayout(attach_col)
        col_layout.setContentsMargins(0, 0, 0, 0)
        col_layout.setSpacing(4)
        col_layout.addWidget(self.chk_think, alignment=Qt.AlignmentFlag.AlignHCenter)
        col_layout.addWidget(self.chk_memory, alignment=Qt.AlignmentFlag.AlignHCenter)
        col_layout.addWidget(self.btn_attach, alignment=Qt.AlignmentFlag.AlignHCenter)
        input_layout.addWidget(attach_col, alignment=Qt.AlignmentFlag.AlignBottom)

        self.input_box = PromptInputEdit()
        self.input_box.setPlaceholderText("メッセージを入力…")
        self.input_box.setStyleSheet(f"""
            QTextEdit {{
                background-color: transparent;
                color: {CLR_TEXT};
                border: none;
                font-size: 14px;
            }}
        """)
        self.input_box.setToolTip("Ctrl + Enter で送信")
        self.input_box.setAcceptRichText(False)  # 貼り付けで文字色・背景が持ち込まれ読めなくなるのを防ぐ
        self.input_box.setMinimumHeight(60)
        self.input_box.submit_requested.connect(self.send_message)
        self.input_box.image_pasted.connect(self.on_image_pasted)
        self.input_box.focus_changed.connect(self._style_input_container)
        input_layout.addWidget(self.input_box)

        self.btn_send = QPushButton("➤")
        self.btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send.setFixedSize(45, 45)
        self.btn_send.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6870ff, stop:1 #4b52d8);
                color: white;
                font-size: 18px;
                border: 1px solid #7d84ff;
                border-radius: 12px;
            }
            QPushButton:hover { background-color: #7c84ff; border-color: #b4b9ff; }
            QPushButton:disabled {
                background-color: #3d404c;
                color: #80828f;
            }
        """)
        self.btn_send.clicked.connect(self.send_message)
        input_layout.addWidget(self.btn_send, alignment=Qt.AlignmentFlag.AlignBottom)

        self.btn_stop = QPushButton("🛑")
        self.btn_stop.setToolTip("生成を停止する")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setFixedSize(45, 45)
        self.btn_stop.setStyleSheet(f"""
            QPushButton {{
                background-color: {CLR_STOP_BTN};
                color: white;
                font-size: 18px;
                border-radius: 12px;
            }}
            QPushButton:hover {{ background-color: #cf3d42; }}
        """)
        self.btn_stop.clicked.connect(self.stop_generation)
        self.btn_stop.hide()
        input_layout.addWidget(self.btn_stop, alignment=Qt.AlignmentFlag.AlignBottom)

        bottom_lay.addWidget(input_container)
        self.chat_split.addWidget(bottom_host)
        self.chat_split.setStretchFactor(0, 1)
        self.chat_split.setStretchFactor(1, 0)
        handle = self.chat_split.handle(1)
        if handle is not None:
            handle.setToolTip("ドラッグして入力欄の高さを変えられます")
        # 中央は「チャット画面」と「プロジェクトのトップ画面」を切り替える
        self.main_frame = main_frame
        self.project_home = ProjectHome()
        self.project_home.submitted.connect(self.on_project_home_submit)
        self.project_home.chat_opened.connect(self.open_chat)
        self.project_home.chat_menu_requested.connect(self.show_project_chat_menu)
        self.project_home.more_requested.connect(self.show_project_more_menu)
        self.project_home.panel_requested.connect(lambda: self.show_right_panel("project"))
        self.project_home.attach_requested.connect(lambda b: self.show_attach_menu(b, below=True))
        self.project_home.image_pasted.connect(self.on_image_pasted)
        self.center_stack = QStackedWidget()
        self.center_stack.addWidget(main_frame)
        self.center_stack.addWidget(self.project_home)
        splitter.addWidget(self.center_stack)

        # --- ③ 右側のパネル: チャット内設定 / プロジェクト設定（どちらか一方だけ表示） ---
        self.settings_panel = self.build_settings_panel()
        splitter.addWidget(self.settings_panel)
        self.project_panel = self.build_project_panel()
        splitter.addWidget(self.project_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setStretchFactor(3, 0)
        splitter.setSizes([280, 920, 0, 0])
        splitter.setCollapsible(0, True)    # 幅が足りないときはサイドバーを畳める
        splitter.setCollapsible(1, False)
        splitter.setCollapsible(2, True)
        splitter.setCollapsible(3, True)
        self.splitter = splitter
        self.show_right_panel(None, resize=False)

        # --- 設定画面（左下の「⚙ 設定」で開く、アプリ内の別画面） ---
        self.defaults_page = self.build_defaults_page()
        self.stack.addWidget(self.defaults_page)

    # ------------------------------------------------------------------ 設定
    def _model_store(self) -> Dict[str, Any]:
        """app_settings 内のモデル別設定テーブルを返す（壊れていれば作り直す）"""
        store = self.app_settings.get("model_settings")
        if not isinstance(store, dict):
            store = {}
            self.app_settings["model_settings"] = store
        return store

    def get_model_settings(self, model_path: str) -> Dict[str, Any]:
        """モデルごとの既定値を返す。優先順位: モデル個別の保存値 > 旧グローバル保存値 > 初期値"""
        stored = self._model_store().get(model_path or "")
        if not isinstance(stored, dict):
            stored = {}
        out: Dict[str, Any] = {}
        for key in MODEL_SETTING_KEYS:
            if key in stored:
                raw = stored[key]
            elif key in self.app_settings:
                raw = self.app_settings[key]
            else:
                raw = llm_engine.DEFAULT_CONFIG[key]
            out[key] = coerce_setting(key, raw)
        return out

    def meta_for(self, model_path: Optional[str]) -> Optional["gguf_meta.ModelMeta"]:
        """モデルのヘッダから範囲情報を取得する（重みはロードしない。結果はキャッシュされる）"""
        if not model_path:
            return None
        return gguf_meta.read_gguf_meta(os.path.join(storage.MODELS_DIR, model_path))

    def clamp_to_model(self, values: Dict[str, Any], model_path: Optional[str]) -> Dict[str, Any]:
        meta = self.meta_for(model_path)
        out = dict(values)
        for key in RANGED_KEYS:
            if key in out:
                out[key] = clamp_setting(key, out[key], meta)
        return out

    def current_project(self) -> Optional[Dict[str, Any]]:
        return self.projects_map.get(self.current_project_id) if self.current_project_id else None

    def project_overrides_for(self, model_path: str) -> Dict[str, Any]:
        """開いているプロジェクトの設定のうち、model_path のモデルで有効なもの。

        プロジェクトの既定モデルと同じモデルなら全項目、別のモデルへ変えたチャットではシステムプロンプトだけが引き継がれる
        （それ以外は、変更後のモデルの既定値へ切り替わる）。
        """
        proj = self.current_project()
        if not proj:
            return {}
        overrides = proj.get("overrides")
        overrides = overrides if isinstance(overrides, dict) else {}
        if proj.get("model") == model_path:
            return {k: v for k, v in overrides.items() if k in MODEL_SETTING_KEYS}
        return {k: v for k, v in overrides.items() if k == "system_prompt"}

    def effective_settings(self, model_path: Optional[str] = None,
                           chat_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """実効設定: モデルの既定値 → プロジェクトの設定 → このチャットでの上書き の順に重ね、そのモデルの範囲に収める"""
        if model_path is None:
            model_path = self.model_selector.currentData() or ""
        if chat_overrides is None:
            chat_overrides = self.chat_overrides
        eff = self.get_model_settings(model_path)
        for source in (self.project_overrides_for(model_path), chat_overrides):
            for key, value in source.items():
                if key in MODEL_SETTING_KEYS:
                    eff[key] = coerce_setting(key, value)
        return self.clamp_to_model(eff, model_path)

    def collect_config(self) -> Dict[str, Any]:
        """推論用 config を収集する（モデルの既定値 + プロジェクトの設定 + このチャットの上書き）"""
        eff = self.effective_settings()
        eff["use_vision"] = bool(self.can_vision and self.history_has_images())   # 画像があるチャットだけ自動でオン
        cfg = {**eff, "overrides": dict(self.chat_overrides)}   # overrides は履歴ファイルに保存される
        if self.current_project_id:
            cfg["project_id"] = self.current_project_id          # プロジェクト内のチャットの印（履歴ファイルに保存される）
        return cfg

    def history_has_images(self) -> bool:
        """このチャットの履歴に画像が含まれているか（含まれていれば画像入力用に読み込む）"""
        return any(m.get("images") for m in self.chat_history if m.get("role") == "user")

    def sync_toolbar(self):
        """ツールバーの Ctx / Temp を実効設定に合わせる（上書きとしては記録しない）。Ctx の選択肢はモデルごとに変わる"""
        eff = self.effective_settings()
        meta = self.meta_for(self.model_selector.currentData())
        choices = ctx_choices(meta)
        if eff["n_ctx"] not in choices:
            choices = sorted(choices + [eff["n_ctx"]])
        self._toolbar_loading = True
        try:
            self.ctx_selector.blockSignals(True)
            self.ctx_selector.clear()
            self.ctx_selector.addItems([str(c) for c in choices])
            self.ctx_selector.setCurrentIndex(choices.index(eff["n_ctx"]))
            self.ctx_selector.blockSignals(False)
            set_widget_value(self.temp_spinbox, eff["temperature"])
            self.chk_think.setChecked(bool(eff["enable_thinking"]))
            self.chk_think.setVisible(self.can_think)
        finally:
            self._toolbar_loading = False
        self.update_load_button()

    def on_think_toggled(self, checked: bool):
        """入力欄の「思考」チェック。このチャットの上書きとして記録する（モデルの再ロードは不要）"""
        if self._toolbar_loading:
            return
        if bool(checked) != bool(self.effective_settings()["enable_thinking"]):
            self.chat_overrides["enable_thinking"] = bool(checked)
        self.refresh_settings_panel()
        self._panel_save_timer.start()

    def on_toolbar_changed(self, *_):
        """ツールバーでの Ctx / Temp の操作は、このチャットの上書きとして最優先で扱う"""
        if self._toolbar_loading:
            return
        eff = self.effective_settings()
        n_ctx = widget_value(self.ctx_selector)
        temp = widget_value(self.temp_spinbox)
        if n_ctx != eff["n_ctx"]:
            self.chat_overrides["n_ctx"] = n_ctx
        if abs(temp - eff["temperature"]) > 1e-9:
            self.chat_overrides["temperature"] = temp
        self.refresh_settings_panel()
        self._panel_save_timer.start()

    def persist_chat(self, chat_id: str, model_path: str, history: list, cfg: Dict[str, Any]) -> bool:
        extra = {k: v for k, v in cfg.items() if k not in ("n_ctx", "temperature") and k not in ADVANCED_KEYS}
        extra["settings_version"] = 2   # v2: n_ctx / temperature も「上書き」として overrides に記録する
        return storage.save_chat_history(
            chat_id, model_path, history,
            n_ctx=cfg["n_ctx"], temperature=cfg["temperature"], **extra
        )

    def save_current_settings(self, *_):
        """最後に使ったモデルを保存する（起動中・チャット復元中は抑止）"""
        if self._loading_settings or self.model_selector.count() == 0:
            return
        model = self.model_selector.currentData()
        if model and self.app_settings.get("last_model") != model:
            self.app_settings["last_model"] = model
            storage.save_settings(self.app_settings)

    def apply_chat_config(self, chat_data: Dict[str, Any]):
        """保存済みチャットのモデル・パラメータをUIへ復元する（設定の自動保存は行わない）"""
        previous = self._loading_settings
        self._loading_settings = True
        try:
            saved_model = chat_data.get("model")
            if saved_model:
                for i in range(self.model_selector.count()):
                    if self.model_selector.itemData(i) == saved_model:
                        self.model_selector.setCurrentIndex(i)
                        break
            self.chat_overrides = self.overrides_from_chat(chat_data)
            self.sync_toolbar()
            self.refresh_settings_panel()
        finally:
            self._loading_settings = previous

    def on_model_changed(self, *_):
        """モデル選択変更時にメタデータプレビューとVision可否を更新"""
        model_path = self.model_selector.currentData()
        if model_path:
            info = llm_engine.get_model_info(model_path)
            self.lbl_model_info.setText(
                f"📁 ファイルサイズ: {info.get('size', '不明')} | 👁️ マルチモーダル: {info.get('multimodal', 'なし')}"
            )
            can_vision = llm_engine.has_vision(model_path)
            can_think = llm_engine.supports_thinking(model_path)
            self.lbl_model_info.setText(self.lbl_model_info.text() + f" | 🧠 思考: {'対応' if can_think else 'なし'}")
            if can_think != self.can_think or model_path != self._active_model:
                logger.info("思考モデル判定: %s -> %s（チャットテンプレートの <think> / enable_thinking の有無）",
                            model_path, can_think)
        else:
            self.lbl_model_info.setText("モデル情報: なし")
            can_vision = False
            can_think = False
        self.can_vision = can_vision
        self.can_think = can_think
        if model_path != self._active_model:
            keep: Dict[str, Any] = {}
            if self.current_project_id and self._active_model and model_path and not self._loading_settings:
                # プロジェクト内のチャットでモデルを変えたとき、システムプロンプトは変更前の内容を維持する
                old_sp = self.effective_settings(self._active_model, self.chat_overrides)["system_prompt"]
                if old_sp != self.effective_settings(model_path, {})["system_prompt"]:
                    keep = {"system_prompt": old_sp}
            self._active_model = model_path
            self.chat_overrides = keep   # モデルを切り替えたら、新しいモデルの既定値から始める
        self.sync_toolbar()
        self.refresh_settings_panel()
        self.save_current_settings()

    def refresh_model_list(self):
        """モデル一覧を開くたびに models フォルダを再スキャンする（モデル・mmproj の追加や削除を自動で反映）"""
        if self.is_generating:
            return
        models = llm_engine.get_gguf_models()
        shown = [self.model_selector.itemData(i) for i in range(self.model_selector.count())
                 if self.model_selector.itemData(i)]
        if models != shown:
            self.reload_models()
        elif models:
            self.on_model_changed()   # 同じモデルなら上書き設定は消えない。mmproj の有無などだけ更新される

    def reload_models(self):
        """モデル一覧を再読込する。現在の選択（無ければ前回使用モデル）を維持する"""
        prev = self.model_selector.currentData() or self.app_settings.get("last_model")
        models = llm_engine.get_gguf_models()

        self.model_selector.blockSignals(True)
        self.model_selector.clear()
        if models:
            for rel_path in models:
                self.model_selector.addItem(format_model_display_name(rel_path), userData=rel_path)
            if prev in models:
                self.model_selector.setCurrentIndex(models.index(prev))
        else:
            self.model_selector.addItem("models/内に.ggufがありません", userData="")
        self.model_selector.blockSignals(False)

        if models:
            self.on_model_changed()
        else:
            self.can_vision = False
            self.can_think = False
            self.sync_toolbar()
            self.refresh_settings_panel()
            self.lbl_model_info.setText("⚠ 'models' フォルダ内に .gguf ファイルを配置してください。")
        if self.stack.currentWidget() is self.defaults_page:
            self.refresh_defaults_models()
        if self.current_project_id:
            self.refresh_project_panel()
            self.refresh_project_home()

    # ------------------------------------------------------------------ チャット設定パネル（右側）
    @staticmethod
    def overrides_from_chat(chat_data: Dict[str, Any]) -> Dict[str, Any]:
        """保存済みチャットから、このチャットでの上書き設定を復元する。

        旧形式の履歴は保存されていた値をそのままそのチャットの設定として扱い、
        v2 より前の履歴では Ctx / Temp も保存値を維持する（開き直しで挙動が変わらないように）。
        """
        saved = chat_data.get("overrides")
        source = saved if isinstance(saved, dict) else chat_data
        out = {k: source[k] for k in MODEL_SETTING_KEYS if k in source}
        if chat_data.get("settings_version", 1) < 2:
            for key in ("n_ctx", "temperature"):
                if key in chat_data:
                    out[key] = chat_data[key]
        return out

    def build_settings_panel(self) -> QFrame:
        panel = QFrame()
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(520)
        panel.setStyleSheet(f"background-color: {CLR_SIDEBAR}; border: none;")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 16, 12, 12)
        outer.setSpacing(8)

        self.btn_settings = QPushButton("⚙ チャット設定 ▾")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.setToolTip("クリックで閉じて、元のチャット画面に戻ります")
        self.btn_settings.setStyleSheet(
            TOOL_BTN_QSS + "QPushButton { font-weight: bold; font-size: 14px; padding: 8px 10px; text-align: left; }"
        )
        self.btn_settings.clicked.connect(lambda: self.toggle_settings_panel(False))
        outer.addWidget(self.btn_settings)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # サブ領域（右パネル）はサイドバーと同じ深い黒を見せる。スクロール内部はメインの背景色を継承しないよう透過する
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } "
                             "QScrollArea > QWidget > QWidget { background: transparent; }")
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 6, 0)
        content_layout.setSpacing(10)

        section = CollapsibleSection("このチャットの設定", expanded=True)
        section.header.hide()   # 開閉は上の「⚙ チャット設定」ボタンで行う
        body = section.body_layout

        self.lbl_panel_model = QLabel("")
        self.lbl_panel_model.setWordWrap(True)
        self.lbl_panel_model.setStyleSheet(f"color: {CLR_TEXT}; font-size: 12px; font-weight: bold;")
        body.addWidget(self.lbl_panel_model)

        note = QLabel(
            "ここでの変更は、このチャットだけに有効です（モデルの既定値より優先されます）。"
            "既定値は左下の「⚙ 設定」で変更できます。Ctx・Temp は上部のツールバーでも変更できます。つまみの範囲は、モデルのファイルから検出した値です。"
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        note.hide()
        self._panel_note = note.text()   # ホバーで見せる
        body.addWidget(note)

        self.lbl_override = QLabel("")
        self.lbl_override.setWordWrap(True)
        self.lbl_override.setStyleSheet(f"color: {CLR_WARNING}; font-size: 11px;")
        self.lbl_override.hide()
        body.addWidget(self.lbl_override)

        self.lbl_panel_range = QLabel("")
        self.lbl_panel_range.setWordWrap(True)
        self.lbl_panel_range.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        self.lbl_panel_range.hide()
        body.addWidget(self.lbl_panel_range)

        self.lbl_panel_mem = _make_mem_label()
        body.addWidget(self.lbl_panel_mem)

        self.chat_widgets = make_param_widgets(with_ctx_temp=True)
        self.chat_widgets["system_prompt"].save_requested.connect(self.save_chat_system_prompt)  # type: ignore[attr-defined]
        form_host = QWidget()
        form = QFormLayout(form_host)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)   # ラベルを上、スライダーを下に置く
        add_param_rows(form, self.chat_widgets)
        for widget in self.chat_widgets.values():
            connect_param_changed(widget, self.on_panel_changed)
        self.panel_form = form_host
        self.panel_form_layout = form
        body.addWidget(form_host)

        btn_clear = QPushButton("このチャットの上書きを解除")
        btn_clear.setToolTip("このチャットだけの変更を取り消し、モデルのデフォルト設定に戻します（システムプロンプトは残します）")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.setStyleSheet(TOOL_BTN_QSS)
        btn_clear.clicked.connect(self.clear_chat_overrides)
        body.addWidget(btn_clear)

        self.chat_rag = self.make_rag_box()           # プロジェクト内のチャットでだけ表示する
        self.chat_rag.hide()
        body.addWidget(self.chat_rag)
        self.chat_proj_files = ProjectFilesBox()      # プロジェクト内のチャットでだけ表示する
        self.chat_proj_files.add_clicked.connect(self.add_project_files)
        self.chat_proj_files.remove_selected.connect(self.remove_project_files)
        self.chat_proj_files.hide()
        body.addWidget(self.chat_proj_files)

        content_layout.addWidget(section)
        content_layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)
        self.settings_scroll = scroll
        return panel

    def toggle_settings_panel(self, opened: bool, resize: bool = True):
        """右の設定パネルの開閉。開くとツールバーの「チャット設定」ボタンを隠し、パネルの見出しを押すと元に戻る"""
        self.show_right_panel("chat" if opened else None, resize)

    def show_right_panel(self, kind: Optional[str], resize: bool = True):
        """右側のパネルを切り替える。kind: "chat"（チャット内設定） / "project"（プロジェクト設定） / None（閉じる）"""
        self.settings_panel.setVisible(kind == "chat")
        self.project_panel.setVisible(kind == "project")
        self.btn_chat_settings_open.setVisible(kind != "chat")
        self.project_home.btn_panel.setVisible(kind != "project")
        if kind and resize:
            sizes = self.splitter.sizes()
            total = sum(sizes)
            width = min(420, max(280, total // 3))
            rest = max(200, total - sizes[0] - width)
            self.splitter.setSizes([sizes[0], rest, width if kind == "chat" else 0, width if kind == "project" else 0])

    def refresh_settings_panel(self):
        """実効設定（モデルの既定値 + このチャットの上書き）をパネルへ表示する"""
        model = self.model_selector.currentData() or ""
        eff = self.effective_settings()
        meta = self.meta_for(model)
        self._panel_loading = True
        try:
            self.apply_ranges(self.chat_widgets, meta)
            self.lbl_panel_range.setText(range_note(meta))
            self.lbl_panel_model.setToolTip(rich_tip(self._panel_note + "\n\n" + range_note(meta)))
            head = f"使用中のモデル: {self.model_selector.currentText()}" if model else "使用中のモデル: なし"
            proj = self.current_project()
            if proj:
                head = f"📁 {proj.get('name', '')}\n" + head
            self.lbl_panel_model.setText(head)
            self.chat_proj_files.setVisible(bool(proj))
            self.chat_rag.setVisible(bool(proj))
            if proj:
                self.chat_proj_files.set_files(proj.get("files") or [])
                self.refresh_rag_views()
            for key, widget in self.chat_widgets.items():
                set_widget_value(widget, eff[key])
            set_think_rows_visible(self.panel_form_layout, self.chat_widgets, self.can_think)
            _set_mem(self.lbl_panel_mem, memory_note(model, eff))
            self.panel_form.setEnabled(bool(model))
        finally:
            self._panel_loading = False
        self.update_override_note()
        self.update_load_button()

    @staticmethod
    def apply_ranges(widgets: Dict[str, QWidget], meta: Optional["gguf_meta.ModelMeta"]):
        """モデルのヘッダから検出した範囲を、Ctx / GPU Layers のつまみへ反映する"""
        ctx = widgets.get("n_ctx")
        if isinstance(ctx, SliderField):
            ctx.set_choices(ctx_choices(meta))
            ctx.set_hint(f"（学習時コンテキスト長 {meta.n_ctx_train:,}）" if meta and meta.n_ctx_train else "（標準の範囲）")
        gpu = widgets.get("n_gpu_layers")
        if isinstance(gpu, SliderField):
            lo, hi = setting_range("n_gpu_layers", meta)
            gpu.set_range(lo, hi)
            gpu.set_hint(f"（このモデルは {meta.n_layers} レイヤー）" if meta and meta.n_layers else "（標準の範囲）")

    def update_override_note(self):
        if not self.chat_overrides:
            self.lbl_override.hide()
            return
        names = "、".join(OVERRIDE_LABELS.get(k, k) for k in self.chat_overrides)
        self.lbl_override.setText(f"このチャットだけ、{names} をモデルの既定値から変更しています")
        self.lbl_override.show()

    def on_panel_changed(self, *_):
        """チャット設定パネルの編集は、このチャットの上書きとして記録する"""
        if self._panel_loading:
            return
        eff = self.effective_settings()
        changed = False
        for key, widget in self.chat_widgets.items():
            value = widget_value(widget)
            if value != eff[key]:
                self.chat_overrides[key] = value
                changed = True
        if changed:
            self.sync_toolbar()
            self.update_override_note()
            _set_mem(self.lbl_panel_mem, memory_note(self.model_selector.currentData() or "", self.effective_settings()))
            self._panel_save_timer.start()

    def clear_chat_overrides(self):
        self.chat_overrides = {k: v for k, v in self.chat_overrides.items() if k == "system_prompt"}   # システムプロンプトは残す
        self.sync_toolbar()
        self.refresh_settings_panel()
        self._panel_save_timer.start()

    def save_chat_system_prompt(self):
        """「💾 保存」: このチャットの設定（システムプロンプトを含む）を、まだメッセージが無いチャットでも履歴ファイルへ保存する"""
        model = self.model_selector.currentData()
        if not model:
            QMessageBox.warning(self, "モデル未選択", "モデルを選択してから保存してください。")
            return
        if self.is_generating:
            QMessageBox.information(self, "生成中", "生成が終わってから保存してください（送信時の設定は、すでに保存されています）。")
            return
        if not self.current_chat_id:
            self.current_chat_id = storage.new_chat_id()
        if self.persist_chat(self.current_chat_id, model, self.chat_history, self.collect_config()):
            self.chat_widgets["system_prompt"].mark_saved()  # type: ignore[attr-defined]
            self.refresh_history_list()
            self.update_input_state()
            self.lbl_status.setText("💾 このチャットの設定を保存しました")
        else:
            QMessageBox.warning(self, "保存できません", "保存に失敗しました。ログ (app_data/logs/app.log) を確認してください。")

    def save_project_settings_now(self):
        proj = self.current_project()
        if proj:
            self.save_project_now(proj["id"])
            self.lbl_status.setText("💾 プロジェクト設定を保存しました")

    def flush_panel_chat(self):
        """このチャットの設定変更を履歴ファイルへ保存する（生成中は保存しない）"""
        self._panel_save_timer.stop()
        model_path = self.model_selector.currentData()
        if self.current_chat_id and self.chat_history and not self.is_generating and model_path:
            self.persist_chat(self.current_chat_id, model_path, self.chat_history, self.collect_config())

    # ------------------------------------------------------------------ 設定画面（モデルごとの既定値）
    def build_defaults_page(self) -> QWidget:
        page = QWidget()
        page.setStyleSheet(f"background-color: {CLR_BG};")
        root = QHBoxLayout(page)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setStyleSheet("QSplitter::handle { background-color: #343a78; width: 1px; } QSplitter::handle:hover { background-color: #5b63f0; }")
        root.addWidget(split)

        # --- 左: 「チャットに戻る」「設定」の下にモデルの選択（常に表示。右側をスクロールしても動かない） ---
        left = QFrame()
        left.setStyleSheet(f"background-color: {CLR_SIDEBAR}; border: none;")
        left.setMinimumWidth(260)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(16, 20, 16, 16)
        lv.setSpacing(12)

        header = QHBoxLayout()
        btn_back = QPushButton("← チャットに戻る")
        btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_back.setStyleSheet(TOOL_BTN_QSS)
        btn_back.clicked.connect(self.close_defaults_page)
        header.addWidget(btn_back)
        title = QLabel("⚙ 設定")
        title.setStyleSheet(f"color: {CLR_TEXT}; font-size: 18px; font-weight: bold; margin-left: 8px;")
        header.addWidget(title)
        header.addStretch()
        lv.addLayout(header)

        scroll_nav = QScrollArea()
        scroll_nav.setWidgetResizable(True)
        scroll_nav.setFrameShape(QFrame.Shape.NoFrame)
        scroll_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_nav.setStyleSheet("QScrollArea { background: transparent; border: none; } "
                                 "QScrollArea > QWidget > QWidget { background: transparent; }")
        nav_host = QWidget()
        nv = QVBoxLayout(nav_host)
        nv.setContentsMargins(0, 0, 6, 0)
        nv.setSpacing(8)

        # LLM モデル設定（見出しを押すと、インストール済みの生成モデルが下に縦に並ぶ）
        self.btn_sec_llm = QPushButton()
        self.btn_sec_llm.setCheckable(True)
        self.btn_sec_llm.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sec_llm.setStyleSheet(NAV_HEADER_QSS)
        self.btn_sec_llm.setToolTip("チャットに使う生成モデルごとのデフォルト設定（Ctx・Temp など）")
        self.btn_sec_llm.clicked.connect(lambda: self.on_nav_header_clicked("llm"))
        nv.addWidget(self.btn_sec_llm)
        self.llm_box = QWidget()
        lb = QVBoxLayout(self.llm_box)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.setSpacing(4)
        self.llm_nav = ModelNavList()
        self.llm_nav.selected.connect(self.on_llm_model_picked)
        self.llm_nav.context_requested.connect(self.show_model_menu)
        lb.addWidget(self.llm_nav)
        self.lbl_def_info = QLabel("")
        self.lbl_def_info.setWordWrap(True)
        self.lbl_def_info.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px; margin-left: 10px;")
        lb.addWidget(self.lbl_def_info)
        nv.addWidget(self.llm_box)

        # 埋め込みモデル設定（RAG 用。埋め込み専用のモデルだけが並ぶ）
        self.btn_sec_embed = QPushButton()
        self.btn_sec_embed.setCheckable(True)
        self.btn_sec_embed.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sec_embed.setStyleSheet(NAV_HEADER_QSS)
        self.btn_sec_embed.setToolTip("RAG（資料検索）に使う埋め込みモデルの設定")
        self.btn_sec_embed.clicked.connect(lambda: self.on_nav_header_clicked("embed"))
        nv.addWidget(self.btn_sec_embed)
        self.embed_box = QWidget()
        eb = QVBoxLayout(self.embed_box)
        eb.setContentsMargins(0, 0, 0, 0)
        eb.setSpacing(4)
        self.embed_nav = ModelNavList()
        self.embed_nav.selected.connect(self.on_embed_model_picked)
        self.embed_nav.context_requested.connect(self.show_model_menu)
        eb.addWidget(self.embed_nav)
        nv.addWidget(self.embed_box)

        self.btn_theme = QPushButton("🎨 表示テーマ")
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setStyleSheet(TOOL_BTN_QSS)
        self.btn_theme.setToolTip("画面の配色（ダーク / 近未来）を切り替えます")
        self.btn_theme.clicked.connect(self.open_theme_page)
        nv.addWidget(self.btn_theme)

        self.btn_hub = QPushButton("🤗 Hugging Face からモデルを探す")
        self.btn_hub.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hub.setStyleSheet(TOOL_BTN_QSS)
        self.btn_hub.setToolTip(rich_tip(
            "Hugging Face で公開されている GGUF モデルを検索してダウンロードします。\n"
            "インターネットへ接続するのはこの画面を使っている間だけで、チャット内容は送信されません。"
        ))
        self.btn_hub.clicked.connect(self.open_hub_panel)
        nv.addWidget(self.btn_hub)
        nv.addStretch(1)
        scroll_nav.setWidget(nav_host)
        lv.addWidget(scroll_nav, stretch=1)
        self.set_nav_section(None)
        split.addWidget(left)

        # --- 右: デフォルト設定（スクロール） ---
        right = QWidget()
        outer = QVBoxLayout(right)
        outer.setContentsMargins(30, 24, 30, 20)
        outer.setSpacing(14)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.defaults_scroll = scroll
        content = QWidget()
        content.setMaximumWidth(680)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 8, 0)
        content_layout.setSpacing(12)

        self.sec_defaults = CollapsibleSection("デフォルト設定", expanded=True)
        body = self.sec_defaults.body_layout
        self.lbl_def_model = QLabel("")
        self.lbl_def_model.setWordWrap(True)
        self.lbl_def_model.setStyleSheet(f"color: {CLR_TEXT}; font-size: 13px; font-weight: bold;")
        body.addWidget(self.lbl_def_model)
        def_note = QLabel(
            "このモデルを読み込むときの既定値です（Ctx・Temp を含む）。"
            "チャット画面での操作は、そのチャットに限りこの値より優先されます。"
        )
        def_note.setWordWrap(True)
        def_note.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        def_note.hide()
        self._def_note = def_note.text()   # ホバーで見せる
        body.addWidget(def_note)
        self.lbl_def_range = QLabel("")
        self.lbl_def_range.setWordWrap(True)
        self.lbl_def_range.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        self.lbl_def_range.hide()
        body.addWidget(self.lbl_def_range)
        self.lbl_def_mem = _make_mem_label()
        body.addWidget(self.lbl_def_mem)

        self.def_widgets = make_param_widgets(with_ctx_temp=True)
        self.def_widgets["system_prompt"].save_requested.connect(self.flush_settings)  # type: ignore[attr-defined]
        self.def_form_host = QWidget()
        form = QFormLayout(self.def_form_host)
        self.def_form_layout = form
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        add_param_rows(form, self.def_widgets)
        for widget in self.def_widgets.values():
            connect_param_changed(widget, self.on_defaults_changed)
        body.addWidget(self.def_form_host)

        # 詳細設定（折りたたみ）。チャットのヘッダー・チャット設定・プロジェクト設定には出さず、この画面でだけ変更できる
        self.adv_widgets = make_advanced_widgets()
        self.def_widgets.update(self.adv_widgets)     # 保存・読み込みは、他の項目と同じ経路（モデルごとの既定値）で行う
        self.sec_adv = CollapsibleSection("詳細設定（上級者向け・この画面でのみ変更）", expanded=False)
        self.adv_form_host = QWidget()
        adv_form = QFormLayout(self.adv_form_host)
        self.adv_form_layout = adv_form
        adv_form.setContentsMargins(0, 0, 0, 0)
        adv_form.setSpacing(10)
        adv_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        adv_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        add_param_rows(adv_form, self.adv_widgets)
        for widget in self.adv_widgets.values():
            connect_param_changed(widget, self.on_defaults_changed)
        self.sec_adv.body_layout.addWidget(self.adv_form_host)
        body.addWidget(self.sec_adv)

        btn_reset = QPushButton("このモデルのデフォルト設定を初期値に戻す")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.setStyleSheet(TOOL_BTN_QSS)
        btn_reset.clicked.connect(self.reset_defaults)
        body.addWidget(btn_reset)
        self.lbl_def_hint = QLabel("")
        self.lbl_def_hint.setWordWrap(True)
        self.lbl_def_hint.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 13px; padding: 24px 4px;")
        content_layout.addWidget(self.lbl_def_hint)
        content_layout.addWidget(self.sec_defaults)
        content_layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

        # --- 右: 埋め込みモデル設定（RAG の設定だけを表示） ---
        embed_page = QWidget()
        eo = QVBoxLayout(embed_page)
        eo.setContentsMargins(30, 24, 30, 20)
        eo.setSpacing(14)
        escroll = QScrollArea()
        escroll.setWidgetResizable(True)
        escroll.setFrameShape(QFrame.Shape.NoFrame)
        escroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        escroll.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        econtent = QWidget()
        econtent.setMaximumWidth(680)
        el = QVBoxLayout(econtent)
        el.setContentsMargins(0, 0, 8, 0)
        el.setSpacing(12)
        self.sec_rag = self.build_rag_settings_section()
        el.addWidget(self.sec_rag)
        el.addStretch()
        escroll.setWidget(econtent)
        eo.addWidget(escroll, stretch=1)

        self.defaults_placeholder = QLabel("左のメニューから「LLMモデル設定」または「埋め込みモデル設定」を選んでください。")
        self.defaults_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.defaults_placeholder.setWordWrap(True)
        self.defaults_placeholder.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 13px;")
        self.llm_page = right
        self.embed_page = embed_page
        self.defaults_right = QStackedWidget()      # プレースホルダー / LLM モデル設定 / 埋め込みモデル設定 / Hugging Face 検索
        for stacked in (self.defaults_placeholder, self.llm_page, self.embed_page):
            self.defaults_right.addWidget(stacked)
        self.theme_page = self.build_theme_page()
        self.defaults_right.addWidget(self.theme_page)
        split.addWidget(self.defaults_right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 880])
        split.setCollapsible(1, False)
        return page

    def open_defaults_page(self, focus_rag: bool = False):
        """設定画面を開く。開いた直後は、どのモデルも選ばれていない状態（右はプレースホルダー）"""
        self.defaults_model = None
        self.refresh_defaults_models()
        if focus_rag:   # プロジェクトの「埋め込みモデル」ラベルの右クリックから来たときは、埋め込みモデル設定を開く
            self.set_nav_section("embed")
            self.defaults_right.setCurrentWidget(self.embed_page)
        else:
            self.set_nav_section(None)
            self.defaults_right.setCurrentWidget(self.defaults_placeholder)
        self.stack.setCurrentWidget(self.defaults_page)

    def set_nav_section(self, section: Optional[str]):
        """左メニューの見出しの開閉（アコーディオン。一度に開くのは 1 つだけ）"""
        self._nav_open = section
        for key, btn, box, title in (
            ("llm", self.btn_sec_llm, self.llm_box, "LLMモデル設定"),
            ("embed", self.btn_sec_embed, self.embed_box, "埋め込みモデル設定"),
        ):
            opened = key == section
            btn.setChecked(opened)
            btn.setText(("▾  " if opened else "▸  ") + title)
            box.setVisible(opened)

    def on_nav_header_clicked(self, key: str):
        if self._nav_open == key:
            self.set_nav_section(None)       # 開いている見出しをもう一度押すと、一覧だけを畳む
            return
        self.set_nav_section(key)
        self.refresh_defaults_models()       # 一覧を最新にする
        self.defaults_right.setCurrentWidget(self.llm_page if key == "llm" else self.embed_page)

    def on_llm_model_picked(self, path: str):
        self.defaults_right.setCurrentWidget(self.llm_page)
        self.load_defaults_for(path)

    def on_embed_model_picked(self, path: str):
        """左の一覧から埋め込みモデルを選ぶ（右の選択欄を変えるのと同じ）"""
        self.defaults_right.setCurrentWidget(self.embed_page)
        idx = self.rag_model_combo.findData(path)
        if idx >= 0:
            self.rag_model_combo.setCurrentIndex(idx)
        self.sync_embed_nav()

    def sync_embed_nav(self):
        """左の埋め込みモデル一覧の「使用中」表示を、保存された設定に合わせる"""
        cur = self.rag_settings()["embed_model"] or None
        self.embed_nav.set_current(cur)
        self.embed_nav.set_marked(cur)

    def set_llm_editing(self, on: bool, hint: str = ""):
        """LLM モデル設定ページ: モデルが選ばれているときだけ設定項目を出す（未選択なら案内文）"""
        self.sec_defaults.setVisible(on)
        self.def_form_host.setEnabled(on)
        self.lbl_def_info.setVisible(on)
        self.lbl_def_hint.setVisible(not on)
        if not on:
            self.lbl_def_hint.setText(hint or "左の「LLMモデル設定」の一覧からモデルを選ぶと、そのモデルのデフォルト設定を編集できます。")

    def show_model_menu(self, path: str, pos):
        """設定画面のモデル名を右クリック: 削除（設定画面でだけ行える）"""
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        action = menu.addAction("🗑 モデルを削除…")
        if menu.exec(pos) == action:
            self.delete_model(path)

    def delete_model(self, path: str):
        if self.is_generating or self.load_worker is not None or self.rag_worker is not None:
            QMessageBox.information(self, "削除できません",
                                    "生成・モデルのロード・インデックス作成の最中は削除できません。終わってからお試しください。")
            return
        root = os.path.abspath(storage.MODELS_DIR)
        full = os.path.abspath(os.path.join(root, path))
        try:
            inside = os.path.commonpath([root, full]) == root and full != root
        except ValueError:
            inside = False
        files = model_files_for_deletion(root, path) if inside else []
        if not files:
            QMessageBox.warning(self, "削除できません", "モデルのファイルが見つかりません。一覧を更新します。")
            self.reload_models()
            return

        def size_text(n: int) -> str:
            return f"{n / 1024 ** 3:.2f} GB" if n >= 1024 ** 3 else f"{n / 1024 ** 2:.1f} MB"

        listed = "\n".join(f"・{os.path.relpath(f, root)}（{size_text(os.path.getsize(f))}）" for f in files)
        notes = []
        if self.rag_settings()["embed_model"] == path:
            notes.append("・設定の既定の埋め込みモデルです（選択が解除されます）")
        for p in self.projects_map.values():
            if p.get("rag_model") == path:
                notes.append(f"・プロジェクト「{p['name']}」の埋め込みモデルです（既定に従う設定に戻ります）")
            if p.get("model") == path:
                notes.append(f"・プロジェクト「{p['name']}」の既定モデルです（「見つかりません」と表示されます）")
        text = f"次のファイルを完全に削除します（ごみ箱には入らず、元に戻せません）:\n{listed}"
        if notes:
            text += "\n\n" + "\n".join(notes)
        text += "\n\n削除しますか？"
        answer = QMessageBox.question(
            self, "モデルの削除", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        if llm_engine.is_any_model_loaded() and llm_engine.loaded_model_name() in {os.path.basename(f) for f in files}:
            llm_engine.unload_current_model()      # 読み込み中のファイルは Windows では削除できない
        errors = []
        for f in files:
            try:
                os.remove(f)
            except OSError as e:
                errors.append(f"・{os.path.basename(f)}: {e}")
        folder = os.path.dirname(full)
        while folder != root and os.path.commonpath([root, folder]) == root:   # 空になったフォルダを片付ける
            try:
                os.rmdir(folder)
            except OSError:
                break
            folder = os.path.dirname(folder)

        self._model_store().pop(path, None)
        if self.rag_settings()["embed_model"] == path:
            new = dict(self.rag_settings())
            new["embed_model"] = ""
            self.app_settings["rag"] = new
        for p in self.projects_map.values():
            if p.get("rag_model") == path:
                p["rag_model"] = ""
                self.save_project_now(p["id"])
        self.flush_settings()
        if self.defaults_model == path:
            self.defaults_model = None
            self.defaults_right.setCurrentWidget(self.defaults_placeholder)
        self.reload_models()
        self.refresh_rag_settings_ui()
        if self.hub_page is not None:
            self.hub_page._refresh_download_ui()  # pylint: disable=protected-access
        if errors:
            QMessageBox.warning(self, "削除できなかったファイル", "\n".join(errors))
        else:
            self.lbl_status.setText(f"🗑 モデルを削除しました: {format_model_display_name(path)}")

    # ------------------------------------------------------------------ 表示テーマ
    def build_theme_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(30, 24, 30, 20)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } "
                             "QScrollArea > QWidget > QWidget { background: transparent; }")
        host = QWidget()
        host.setMaximumWidth(680)
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(10)
        lay.addWidget(_make_label("🎨 表示テーマ", 0))
        info = {
            "dark": ("ダーク", "暗い配色です（従来の見た目）。"),
            "future": ("近未来（宇宙）",
                       "深宇宙の星雲を背景にした、角の無い半透明ガラスの配色です。絵文字は使いません。"
                       "モデルの読み込み・資料検索・思考・回答の生成に応じて、入力欄の枠線が光ります。"),
        }
        self.theme_radios: Dict[str, QRadioButton] = {}
        group = QButtonGroup(self)
        for key in theme_manager.THEMES:
            radio = QRadioButton(info[key][0])
            radio.setStyleSheet(RADIO_QSS)
            radio.setCursor(Qt.CursorShape.PointingHandCursor)
            radio.setChecked(key == theme_manager.mode())
            radio.toggled.connect(lambda on, k=key: on and self.set_ui_theme(k))
            group.addButton(radio)
            self.theme_radios[key] = radio
            lay.addWidget(radio)
            desc = QLabel(info[key][1])
            desc.setWordWrap(True)
            desc.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 12px; margin-left: 32px; margin-bottom: 6px;")
            lay.addWidget(desc)
        note = QLabel("切り替えは、すぐに反映されます。見た目だけが変わり、チャット・設定・モデルの動作には影響しません。")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        lay.addWidget(note)
        lay.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll, stretch=1)
        return page

    def open_theme_page(self):
        self.set_nav_section(None)
        self.defaults_right.setCurrentWidget(self.theme_page)

    def set_ui_theme(self, key: str):
        if key == theme_manager.mode():
            return
        theme_manager.set_mode(key)
        self.app_settings["ui_theme"] = key
        storage.save_settings(self.app_settings)
        theme_manager.restyle_all()
        future_fx.refresh(self)
        self.chat_display.clear()                       # 吹き出しは作り直す（色は表示データの中にあるため）
        if self.is_generating and self.current_chat_id == self.generating_chat_id:
            self.update_live_display()
        else:
            self.render_html_history(self.chat_history, force_bottom=True)
        self.refresh_history_list()
        self.refresh_project_list()
        self.refresh_defaults_models()

    def open_hub_panel(self):
        """右側を Hugging Face のモデル検索に切り替える（初回だけ画面を作る）"""
        if self.hub_page is None:
            try:
                from hf_browser import HubBrowserPage  # pylint: disable=import-outside-toplevel
                page = HubBrowserPage(storage.MODELS_DIR, self.workers)
            except ImportError as e:
                logger.exception("Hugging Face 画面を読み込めませんでした")
                QMessageBox.warning(
                    self, "Hugging Face 画面を開けません",
                    f"必要なファイルが見つかりません: {e}\n\n"
                    "hf_hub.py と hf_browser.py が、main.py・ui.py と同じフォルダにあるか確認してください。",
                )
                return
            page.models_changed.connect(self.on_hub_models_changed)
            self.defaults_right.addWidget(page)
            self.hub_page = page
        self.defaults_right.setCurrentWidget(self.hub_page)
        self.hub_page.activate()

    def close_hub_panel(self):
        self.defaults_right.setCurrentWidget(self.llm_page)

    def on_hub_models_changed(self, rel_path: str):
        """モデルのダウンロードが終わったら、モデル一覧へ反映する（生成中はコンボボックスを触らない）"""
        if self.is_generating:
            self.refresh_defaults_models()
        else:
            self.reload_models()
        self.refresh_rag_settings_ui()
        if not self.is_generating:
            self.lbl_status.setText(f"✅ モデルを追加しました: {format_model_display_name(rel_path)}")

    def close_defaults_page(self):
        if self._defaults_save_timer.isActive():
            self.flush_settings()
        self.stack.setCurrentIndex(0)

    def refresh_defaults_models(self):
        """インストール済みの生成モデルを左の一覧へ並べ直す（選択中のモデルがあれば維持。何も選ばれていなければ案内を出す）"""
        items = []
        for i in range(self.model_selector.count()):
            path = self.model_selector.itemData(i)
            if path:
                items.append((path, self.model_selector.itemText(i)))
        if self.defaults_model not in [p for p, _ in items]:
            self.defaults_model = None
        self.llm_nav.set_items(items, current=self.defaults_model,
                               empty_text="インストール済みのモデルがありません（models フォルダに .gguf を配置してください）")
        if self.defaults_model:
            self.load_defaults_for(self.defaults_model)
        else:
            _set_mem(self.lbl_def_mem, "")
            self.lbl_def_info.setText("")
            self.set_llm_editing(False, "" if items else "編集できるモデルがありません（models フォルダに .gguf を配置してください）")
        self.refresh_rag_settings_ui()

    def load_defaults_for(self, model_path: str):
        self.defaults_model = model_path
        self.set_llm_editing(True)
        meta = self.meta_for(model_path)
        values = self.clamp_to_model(self.get_model_settings(model_path), model_path)
        display = format_model_display_name(model_path)
        self._defaults_loading = True
        try:
            self.apply_ranges(self.def_widgets, meta)
            self.lbl_def_range.setText(range_note(meta))
            self.lbl_def_model.setToolTip(rich_tip(self._def_note + "\n\n" + range_note(meta)))
            for key, widget in self.def_widgets.items():
                set_widget_value(widget, values[key])
            can_think = llm_engine.supports_thinking(model_path)
            set_think_rows_visible(self.def_form_layout, self.def_widgets, can_think)
            set_think_rows_visible(self.adv_form_layout, self.adv_widgets, can_think)
            self.adv_widgets["chat_template"].set_builtin(meta.chat_template if meta else None)  # type: ignore[attr-defined]
            self.lbl_def_model.setText(f"編集中のモデル: {display}")
            _set_mem(self.lbl_def_mem, memory_note(model_path, values))
            info = llm_engine.get_model_info(model_path)
            self.lbl_def_info.setText(f"📁 {info.get('size', '不明')}　👁 {info.get('multimodal', 'なし')}")
        finally:
            self._defaults_loading = False

    def on_defaults_changed(self, *_):
        """既定値ページの編集をモデルごとの既定値として保存する"""
        if self._defaults_loading or not self.defaults_model:
            return
        old = self.clamp_to_model(self.get_model_settings(self.defaults_model), self.defaults_model)
        new = {key: widget_value(widget) for key, widget in self.def_widgets.items()}
        if new == old:
            return
        self._model_store()[self.defaults_model] = new
        _set_mem(self.lbl_def_mem, memory_note(self.defaults_model, self.clamp_to_model(new, self.defaults_model)))
        self._defaults_save_timer.start()
        self._refresh_after_defaults_change()

    def _refresh_after_defaults_change(self):
        """使用中のモデルの既定値が変わったら、ツールバーとチャット設定パネルへ反映する"""
        if self.defaults_model == self.model_selector.currentData():
            self.sync_toolbar()
            self.refresh_settings_panel()

    def reset_defaults(self):
        if not self.defaults_model:
            return
        answer = QMessageBox.question(
            self, "初期値に戻す",
            "このモデルのデフォルト設定を初期値に戻しますか？（システムプロンプトとチャットテンプレートは残します）",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        kept = {k: self.get_model_settings(self.defaults_model)[k] for k in ("system_prompt", "chat_template")}
        self._model_store()[self.defaults_model] = {k: llm_engine.DEFAULT_CONFIG[k] for k in MODEL_SETTING_KEYS}
        self._model_store()[self.defaults_model].update(kept)
        self.load_defaults_for(self.defaults_model)
        self._refresh_after_defaults_change()
        self.flush_settings()

    def flush_settings(self):
        """保留中の設定を今すぐ settings.json へ保存する"""
        self._defaults_save_timer.stop()
        storage.save_settings(self.app_settings)
        self.def_widgets["system_prompt"].mark_saved()  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ プロジェクト
    def update_back_button(self):
        """チャット画面の「プロジェクト名」ボタン（クリックでプロジェクトのトップへ戻る）"""
        proj = self.current_project()
        if not proj:
            return
        name = str(proj.get("name", ""))
        self.btn_back_project.setText("📁 " + (name if len(name) <= 28 else name[:27] + "…"))
        self.btn_back_project.setToolTip(f"プロジェクト「{name}」のトップへ戻ります")

    def show_chat_view(self, project_chat: bool):
        """中央をチャット画面へ戻す。プロジェクト内のチャットでは、チャット内設定パネルを閉じた状態で開く"""
        self.center_stack.setCurrentWidget(self.main_frame)
        self.btn_back_project.setVisible(project_chat)
        if project_chat:
            self.update_back_button()
        if project_chat:
            self.show_right_panel(None, resize=False)
        else:
            self.show_right_panel("chat" if not self.settings_panel.isHidden() else None, resize=False)

    def compose_system_prompt(self, system_prompt: str) -> str:
        """プロジェクト共通の資料 + システムプロンプト（プロジェクト外のチャットでは、システムプロンプトのまま）"""
        proj = self.current_project()
        context = attachments.format_project_context(proj.get("files") or []) if proj else ""
        if not context:
            return system_prompt
        return context + ("\n\n---\n" + system_prompt.strip() if system_prompt.strip() else "")

    def project_files_tokens(self) -> int:
        proj = self.current_project()
        if not proj:
            return 0
        return sum(attachments.estimate_tokens(str(f.get("text", ""))) for f in proj.get("files") or [])

    # --- サイドバーの一覧 ---
    def on_projects_toggled(self, expanded: bool):
        self.btn_projects.setText(("▾  " if expanded else "▸  ") + "📁 プロジェクト")
        self.project_list.setVisible(expanded and self.project_list.count() > 0)

    def refresh_project_list(self):
        loaded = storage.load_projects()
        # 保存待ちの編集を失わないよう、読み込み済みのプロジェクトは手元のオブジェクトを使い続ける
        self.projects_map = {p["id"]: self.projects_map.get(p["id"], p) for p in loaded}
        self.project_list.clear()
        for p in sorted(self.projects_map.values(), key=lambda x: (x["name"].lower(), x["id"])):
            item = QListWidgetItem(f"📁 {p['name']}")
            item.setData(Qt.ItemDataRole.UserRole, p["id"])
            item.setToolTip(p["name"])
            self.project_list.addItem(item)
        future_fx.sweep_list(self.project_list)
        self.update_project_list_height()
        self.sync_project_list_selection()

    def update_project_list_height(self):
        """プロジェクト欄の高さ: 項目数ぶん（1 件 31px）。ただしサイドバー全体の 1/3 までで、超えた分はスクロール"""
        rows = self.project_list.count()
        self.project_list.setVisible(self.btn_projects.isChecked() and rows > 0)
        if rows == 0:
            self.project_list.setFixedHeight(0)
            return
        content = rows * 31 + 6
        cap = max(31 + 6, self.sidebar_frame.height() // 3)
        self.project_list.setFixedHeight(min(content, cap))

    def sync_project_list_selection(self):
        """プロジェクトを開いている間だけ、サイドバーの該当プロジェクトを選択状態にする"""
        self.project_list.blockSignals(True)
        try:
            self.project_list.setCurrentItem(None)
            if self.current_project_id:
                for i in range(self.project_list.count()):
                    item = self.project_list.item(i)
                    if item.data(Qt.ItemDataRole.UserRole) == self.current_project_id:
                        self.project_list.setCurrentItem(item)
                        break
            if self.current_project_id:
                self.history_list.clearSelection()
                self.history_list.setCurrentItem(None)
        finally:
            self.project_list.blockSignals(False)

    def on_project_item_clicked(self, item):
        self.open_project(item.data(Qt.ItemDataRole.UserRole))

    def show_project_menu(self, pos):
        item = self.project_list.itemAt(pos)
        if item is None:
            return
        pid = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        act_open = menu.addAction("📂 開く")
        act_rename = menu.addAction("✏ 名前を変更")
        menu.addSeparator()
        act_delete = menu.addAction("🗑 削除")
        chosen = menu.exec(self.project_list.viewport().mapToGlobal(pos))
        if chosen == act_open:
            self.open_project(pid)
        elif chosen == act_rename:
            self.rename_project(pid)
        elif chosen == act_delete:
            self.delete_project(pid)

    def create_project_dialog(self):
        name, ok = QInputDialog.getText(self, "新しいプロジェクト", "プロジェクト名:")
        name = name.strip()
        if not ok or not name:
            return
        proj = storage.create_project(name, self.model_selector.currentData() or "")
        if proj is None:
            QMessageBox.warning(self, "作成できません", "プロジェクトを保存できませんでした。ログ (app_data/logs/app.log) を確認してください。")
            return
        self.projects_map[proj["id"]] = proj
        self.refresh_project_list()
        self.open_project(proj["id"])

    def rename_project(self, pid: str):
        proj = self.projects_map.get(pid)
        if not proj:
            return
        name, ok = QInputDialog.getText(self, "名前の変更", "プロジェクト名:", text=proj["name"])
        name = name.strip()
        if ok and name and name != proj["name"]:
            proj["name"] = name
            self.save_project_now(pid)
            self.refresh_project_list()
            if self.current_project_id == pid:
                self.refresh_project_home()
                self.refresh_settings_panel()
                self.update_back_button()

    def delete_project(self, pid: str):
        proj = self.projects_map.get(pid)
        if not proj:
            return
        if self.is_generating and self.chats_map.get(self.generating_chat_id or "", {}).get("project_id") == pid:
            QMessageBox.information(self, "生成中", "このプロジェクト内のチャットを生成中です。停止してから削除してください。")
            return
        count = sum(1 for c in self.chats_map.values() if c.get("project_id") == pid)
        reply = QMessageBox.question(
            self, "プロジェクトの削除",
            f"プロジェクト「{proj['name']}」と、その中のチャット {count} 件、共通の添付資料をすべて削除しますか？\n（元に戻せません）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        was_current = self.current_project_id == pid
        self._dirty_projects.discard(pid)
        storage.delete_project(pid)
        self.projects_map.pop(pid, None)
        if was_current:
            self.reset_chat()
        self.refresh_project_list()
        self.refresh_history_list()

    # --- プロジェクトのトップ画面 ---
    def open_project(self, pid: str):
        if pid not in self.projects_map:
            return
        self.current_project_id = pid
        self.current_chat_id = None
        self.chat_history = []
        self.think_expanded = set()
        self.refs_expanded = set()
        self.chat_overrides = {}
        self.clear_pending_attachments()
        self.stack.setCurrentIndex(0)
        self.chat_display.clear()
        self.btn_back_project.hide()
        self.center_stack.setCurrentWidget(self.project_home)
        self.refresh_project_panel()
        self.refresh_project_home()
        self.show_right_panel("project")   # プロジェクトを開いたときは、右のプロジェクト設定を開いた状態にする
        self.sync_project_list_selection()
        if not self.is_generating:
            self.usage_info = None
            self.update_status_label()
        self.update_input_state()
        self.project_home.input_box.setFocus()

    def back_to_project_home(self):
        if self.current_project_id:
            self.open_project(self.current_project_id)

    def refresh_project_home(self):
        proj = self.current_project()
        if not proj:
            return
        chats = sorted(
            (c for c in self.chats_map.values() if c.get("project_id") == proj["id"]),
            key=lambda c: c.get("id", ""), reverse=True,
        )
        model = proj.get("model") or ""
        sub = f"既定のモデル: {format_model_display_name(model) if model else '未選択'}　・　共通資料 {len(proj.get('files') or [])} 件"
        self.project_home.set_project(
            proj["name"], sub, [(c["id"], self.chat_title(c), chat_time_label(c["id"])) for c in chats]
        )

    def show_project_more_menu(self, pos):
        if not self.current_project_id:
            return
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        act_rename = menu.addAction("✏ 名前を変更")
        menu.addSeparator()
        act_delete = menu.addAction("🗑 プロジェクトを削除")
        chosen = menu.exec(pos)
        if chosen == act_rename:
            self.rename_project(self.current_project_id)
        elif chosen == act_delete:
            self.delete_project(self.current_project_id)

    def show_project_chat_menu(self, chat_id: str, pos):
        chat = self.chats_map.get(chat_id)
        if not chat:
            return
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        act_rename = menu.addAction("✏ 名前を変更")
        act_export = menu.addAction("📤 Markdownでエクスポート")
        menu.addSeparator()
        act_delete = menu.addAction("🗑 削除")
        chosen = menu.exec(pos)
        if chosen == act_rename:
            self.rename_chat(chat_id, chat)
        elif chosen == act_export:
            self.export_chat(chat)
        elif chosen == act_delete:
            self.delete_chat(chat_id)

    def on_project_home_submit(self, text: str):
        """プロジェクトのトップで確定したプロンプト: プロジェクト内に新しいチャットを作り、そのチャット画面へ移って生成を始める。
        トップで添付したファイル・画像・テキストは、この新しいチャットだけに付く"""
        proj = self.current_project()
        if not proj:
            return
        if not text and not self.pending_images and not self.pending_files:
            return
        if self.is_generating:
            QMessageBox.information(
                self, "生成中", "現在AIが応答を生成中です。完了するか停止してから、新しいチャットを始めてください。"
            )
            return
        if self.rag_worker is not None:
            self.confirm_wait_for_index(lambda t=text: self.on_project_home_submit(t))
            return
        model = self.resolve_project_model(proj)   # プロジェクトの既定モデルが無い場合は、いま選択中のモデルで代替する
        if not model:
            QMessageBox.warning(self, "モデル未選択", "推論に使用する GGUF モデルを選択してください。")
            return
        problem = self.rag_blocking_problem(self.effective_settings(model, {})["n_ctx"])
        if problem:
            self.show_rag_problem(problem)
            return
        if self.pending_images and not llm_engine.has_vision(model):
            QMessageBox.warning(
                self, "画像入力に未対応",
                "このプロジェクトのモデルは画像入力に未対応です（同じフォルダに mmproj-*.gguf がありません）。\n"
                "画像の添付を解除するか、画像入力に対応したモデルへ切り替えてください。",
            )
            return

        message: Dict[str, Any] = {
            "role": "user",
            "content": text or (
                "添付ファイルの内容を確認し、要点をまとめてください。" if self.pending_files
                else "この画像について説明してください。"
            ),
        }
        if self.pending_files:
            message["files"] = [dict(f) for f in self.pending_files]
        if self.pending_images:
            try:
                message["images"] = [storage.save_image_copy(p) for p in self.pending_images]
            except OSError as e:
                QMessageBox.warning(self, "画像の読み込み失敗", str(e))
                return

        installed = [self.model_selector.itemData(i) for i in range(self.model_selector.count())]
        previous = self._loading_settings
        self._loading_settings = True   # モデル切り替えに伴う「前のチャットの設定の引き継ぎ」を行わない
        try:
            index = installed.index(model)
            if self.model_selector.currentIndex() != index:
                self.model_selector.setCurrentIndex(index)
            else:
                self.on_model_changed()
            self._active_model = model
            self.chat_overrides = {}
        finally:
            self._loading_settings = previous

        self.project_home.clear_input()
        self._pasted_images.difference_update(message.get("images") or [])
        self.pending_images = []
        self.pending_files = []
        self.update_attach_button()
        self.current_chat_id = storage.new_chat_id()
        self.chat_history = [message]
        self.think_expanded = set()
        self.refs_expanded = set()
        self.show_chat_view(project_chat=True)
        self.sync_toolbar()
        self.refresh_settings_panel()
        self.update_input_state()
        self.start_generation(model)

    # --- 右側のプロジェクト設定パネル ---
    def build_project_panel(self) -> QFrame:
        panel = QFrame()
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(520)
        panel.setStyleSheet(f"background-color: {CLR_SIDEBAR}; border: none;")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(12, 16, 12, 12)
        outer.setSpacing(8)

        btn = QPushButton("⚙ プロジェクト設定 ▾")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip("クリックで閉じます")
        btn.setStyleSheet(
            TOOL_BTN_QSS + "QPushButton { font-weight: bold; font-size: 14px; padding: 8px 10px; text-align: left; }"
        )
        btn.clicked.connect(lambda: self.show_right_panel(None))
        outer.addWidget(btn)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } "
                             "QScrollArea > QWidget > QWidget { background: transparent; }")
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 6, 0)
        content_layout.setSpacing(10)
        section = CollapsibleSection("プロジェクト設定", expanded=True)
        section.header.hide()
        body = section.body_layout

        # ① 最上部: モデル（このプロジェクトのチャットの既定モデル）
        body.addWidget(_make_label("既定のモデル:", 0))
        self.proj_model_combo = QComboBox()
        self.proj_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.proj_model_combo.setMinimumContentsLength(12)
        self.proj_model_combo.setStyleSheet(INPUT_QSS)
        self.proj_model_combo.view().setMinimumWidth(420)
        self.proj_model_combo.setToolTip(rich_tip(
            "このプロジェクトで新しく作るチャットの既定モデルです。\n"
            "変更すると、システムプロンプトと共通の添付資料以外の設定は、新しいモデルの既定値へ切り替わります。"
        ))
        self.proj_model_combo.currentIndexChanged.connect(self.on_project_model_changed)
        guard_wheel(self.proj_model_combo)
        body.addWidget(self.proj_model_combo)
        self.lbl_proj_info = QLabel("")
        self.lbl_proj_info.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        body.addWidget(self.lbl_proj_info)
        self.lbl_proj_mem = _make_mem_label()
        body.addWidget(self.lbl_proj_mem)

        # ② 中段: 生成設定（モデルの既定値より優先され、チャット内設定で個別に変更できる）
        self.proj_widgets = make_param_widgets(with_ctx_temp=True)
        self.proj_widgets["system_prompt"].save_requested.connect(self.save_project_settings_now)  # type: ignore[attr-defined]
        self.proj_form_host = QWidget()
        form = QFormLayout(self.proj_form_host)
        self.proj_form_layout = form
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        add_param_rows(form, self.proj_widgets)
        for widget in self.proj_widgets.values():
            connect_param_changed(widget, self.on_project_param_changed)
        body.addWidget(self.proj_form_host)

        btn_clear = QPushButton("プロジェクトの設定を既定値に戻す")
        btn_clear.setToolTip("このプロジェクトで変更した設定を取り消し、モデルの既定値に戻します（システムプロンプトは残します）")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.setStyleSheet(TOOL_BTN_QSS)
        btn_clear.clicked.connect(self.clear_project_overrides)
        body.addWidget(btn_clear)

        # ③ RAG 用の資料（検索して必要な部分だけ使う）。全文を常に注入する資料とは別に扱う
        self.proj_rag = self.make_rag_box()
        body.addWidget(self.proj_rag)
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background-color: {CLR_INPUT_BORDER}; border: none;")
        body.addWidget(sep)

        # ④ 最下部: プロジェクト共通の添付資料（全文注入）
        self.proj_files = ProjectFilesBox()
        self.proj_files.add_clicked.connect(self.add_project_files)
        self.proj_files.remove_selected.connect(self.remove_project_files)
        body.addWidget(self.proj_files)

        content_layout.addWidget(section)
        content_layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)
        return panel

    def refresh_project_panel(self):
        proj = self.current_project()
        if proj is None:
            return
        model = proj.get("model") or ""
        eff = self.effective_settings(model, {})
        meta = self.meta_for(model)
        self._proj_loading = True
        try:
            combo = self.proj_model_combo
            combo.blockSignals(True)
            combo.clear()
            selected = -1
            for i in range(self.model_selector.count()):
                path = self.model_selector.itemData(i)
                if not path:
                    continue
                combo.addItem(self.model_selector.itemText(i), userData=path)
                if path == model:
                    selected = combo.count() - 1
            if selected < 0 and model:
                combo.addItem(f"⚠ {format_model_display_name(model)}（見つかりません）", userData=model)
                selected = combo.count() - 1
            if selected >= 0:
                combo.setCurrentIndex(selected)
            combo.blockSignals(False)
            self.apply_ranges(self.proj_widgets, meta)
            for key, widget in self.proj_widgets.items():
                set_widget_value(widget, eff[key])
            set_think_rows_visible(self.proj_form_layout, self.proj_widgets, llm_engine.supports_thinking(model))
            _set_mem(self.lbl_proj_mem, memory_note(model, eff))
            if model:
                info = llm_engine.get_model_info(model)
                self.lbl_proj_info.setText(f"📁 {info.get('size', '不明')}　👁 {info.get('multimodal', 'なし')}")
            else:
                self.lbl_proj_info.setText("")
            self.proj_form_host.setEnabled(bool(model))
            self.proj_files.set_files(proj.get("files") or [])
            self.refresh_rag_views()
        finally:
            self._proj_loading = False

    def on_project_model_changed(self, *_):
        """プロジェクトの既定モデルを変更: システムプロンプトだけを維持し、他の設定は新しいモデルの既定値へ"""
        if self._proj_loading:
            return
        proj = self.current_project()
        new = self.proj_model_combo.currentData()
        if not proj or not new or new == proj.get("model"):
            return
        old = proj.get("model") or ""
        old_sp = self.effective_settings(old, {})["system_prompt"] if old else ""
        proj["model"] = new
        proj["overrides"] = {"system_prompt": old_sp} if old_sp != self.get_model_settings(new)["system_prompt"] else {}
        self.save_project_now(proj["id"])
        self.refresh_project_panel()
        self.refresh_project_home()

    def on_project_param_changed(self, *_):
        """プロジェクト設定パネルの編集は、プロジェクトの設定（モデルの既定値の上書き）として記録する"""
        proj = self.current_project()
        if self._proj_loading or not proj or not proj.get("model"):
            return
        eff = self.effective_settings(proj["model"], {})
        changed = False
        for key, widget in self.proj_widgets.items():
            value = widget_value(widget)
            if value != eff[key]:
                proj.setdefault("overrides", {})[key] = value
                changed = True
        if changed:
            _set_mem(self.lbl_proj_mem, memory_note(proj["model"], self.effective_settings(proj["model"], {})))
            self.mark_project_dirty(proj["id"])

    def clear_project_overrides(self):
        proj = self.current_project()
        if not proj:
            return
        proj["overrides"] = {k: v for k, v in (proj.get("overrides") or {}).items() if k == "system_prompt"}
        self.save_project_now(proj["id"])
        self.refresh_project_panel()

    # --- 保存 ---
    def mark_project_dirty(self, pid: str):
        self._dirty_projects.add(pid)
        self._project_save_timer.start()

    def save_project_now(self, pid: str):
        self._dirty_projects.discard(pid)
        proj = self.projects_map.get(pid)
        if proj is not None and not storage.save_project(proj):
            self.lbl_status.setText("⚠ プロジェクトを保存できませんでした")
        elif proj is not None and pid == self.current_project_id:
            self.proj_widgets["system_prompt"].mark_saved()  # type: ignore[attr-defined]

    def flush_project(self):
        """保留中のプロジェクト設定を今すぐ保存する"""
        self._project_save_timer.stop()
        for pid in list(self._dirty_projects):
            self.save_project_now(pid)

    # --- 共通の添付資料 ---
    def refresh_project_files_views(self):
        proj = self.current_project()
        files = (proj.get("files") if proj else None) or []
        self.proj_files.set_files(files)
        self.chat_proj_files.set_files(files)
        if self.center_stack.currentWidget() is self.project_home:
            self.refresh_project_home()

    def add_project_files(self):
        proj = self.current_project()
        if not proj:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "プロジェクト共通の資料を選択", "", attachments.dialog_filter())
        if not paths:
            return
        if any(attachments.is_image(p) for p in paths):
            QMessageBox.information(self, "画像は追加できません", "プロジェクト共通の資料にできるのは、テキスト系ファイルだけです。")
            paths = [p for p in paths if not attachments.is_image(p)]
        if not paths:
            return
        added: List[attachments.Attachment] = []
        errors: List[str] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for path in paths:
                try:
                    added.append(attachments.read_attachment(path))
                except attachments.AttachmentError as e:
                    errors.append(f"・{os.path.basename(path)}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            QMessageBox.warning(self, "追加できなかったファイル", "\n".join(errors))
        if not added:
            return
        new_names = {a.name for a in added}
        merged = [f for f in proj.get("files") or [] if f.get("name") not in new_names] + [a.to_message() for a in added]
        if len(merged) > attachments.MAX_PROJECT_FILES:
            QMessageBox.warning(self, "資料数の上限", f"プロジェクト共通の資料は {attachments.MAX_PROJECT_FILES} 件までです。")
            return
        model = self.model_selector.currentData() if self.current_chat_id else (proj.get("model") or "")
        n_ctx = self.effective_settings(model or "", None if self.current_chat_id else {})["n_ctx"]
        estimate = sum(attachments.estimate_tokens(str(f.get("text", ""))) for f in merged)
        if estimate > n_ctx * ATTACH_CTX_WARN_RATIO:
            answer = QMessageBox.question(
                self, "資料が長い可能性があります",
                f"共通資料の合計は推定で約 {estimate:,} トークンで、Ctx ({n_ctx:,}) の約 {estimate * 100 // n_ctx}% です。\n"
                "共通資料はすべてのチャットで常にコンテキストへ含まれるため、会話の余地が少なくなり、"
                "収まらない場合は送信時にエラーになります。\n\nこのまま追加しますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        proj["files"] = merged
        self.save_project_now(proj["id"])
        notes = [f"・{a.name}: {a.warning}" for a in added if a.warning]
        notes += [f"・{a.name}: 大きいため先頭 {attachments.MAX_CHARS:,} 文字だけを保存します" for a in added if a.truncated]
        if notes:
            QMessageBox.information(self, "追加に関する注意", "\n".join(notes))
        self.refresh_project_files_views()

    def remove_project_files(self, indices: list):
        """チェックした共通資料をまとめて削除する"""
        proj = self.current_project()
        files = (proj.get("files") if proj else None) or []
        chosen = sorted({i for i in indices if 0 <= i < len(files)})
        if not proj or not chosen:
            return
        listed = "\n".join(f"・{files[i].get('name', '')}" for i in chosen[:8])
        if len(chosen) > 8:
            listed += f"\n…ほか {len(chosen) - 8} 件"
        reply = QMessageBox.question(
            self, "資料の削除",
            f"選択した {len(chosen)} 件をプロジェクトの共通資料から削除しますか？\n{listed}\n\n"
            "（このプロジェクトのすべてのチャットから参照されなくなります）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        drop = set(chosen)
        proj["files"] = [f for i, f in enumerate(files) if i not in drop]
        self.save_project_now(proj["id"])
        self.refresh_project_files_views()

    # ------------------------------------------------------------------ RAG（資料検索）
    def rag_settings(self) -> Dict[str, Any]:
        return coerce_rag_settings(self.app_settings.get("rag"))

    def rag_model_for(self, proj: Optional[Dict[str, Any]] = None) -> str:
        """プロジェクトで使う埋め込みモデル: プロジェクトで選んだもの。未選択なら、設定画面の既定のモデル"""
        proj = proj if proj is not None else self.current_project()
        own = str((proj or {}).get("rag_model") or "")
        return own or self.rag_settings()["embed_model"]

    def rag_embed_cfg(self, proj: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """rag_index へ渡す埋め込みの設定（接頭辞は、設定が空ならモデル名から自動判定した値）"""
        s = self.rag_settings()
        model = self.rag_model_for(proj)
        query_prefix, doc_prefix = rag_index.resolve_prefixes(model, s["query_prefix"], s["doc_prefix"])
        return {"model": model, "gpu": s["embed_gpu"], "unload_gen": s["unload_gen"],
                "query_prefix": query_prefix, "doc_prefix": doc_prefix}

    def rag_model_choices(self):
        """ドロップダウンの選択肢（先頭は「既定に従う」）と、いまのプロジェクト個別の選択"""
        proj = self.current_project()
        default = self.rag_settings()["embed_model"]
        label = format_model_display_name(default) if default else "未設定"
        choices = [("", f"既定に従う（{label}）")]
        choices += [(p, format_model_display_name(p)) for p in self.embedding_model_paths()]
        return choices, str((proj or {}).get("rag_model") or "")

    def on_rag_model_chosen(self, path: str):
        proj = self.current_project()
        if not proj or self.rag_worker is not None or str(proj.get("rag_model") or "") == path:
            return
        proj["rag_model"] = path
        self.save_project_now(proj["id"])
        self.refresh_rag_views()   # 既存のインデックスと合わなければ「再構築が必要です」と表示される

    def build_rag_settings_section(self) -> CollapsibleSection:
        """グローバル設定画面の「RAG（資料検索）の設定」"""
        section = CollapsibleSection("埋め込みモデル設定", expanded=True)
        body = section.body_layout
        note = QLabel(
            "プロジェクトの「RAG 用の資料」を検索するときの設定です（既定値。プロジェクトごとのモデルは、プロジェクト設定の「埋め込みモデル」で変更できます）。"
            "埋め込みモデルは、インデックス作成と検索のときだけメモリへ読み込み、終わるとすぐ解放します（常駐しません）。"
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        body.addWidget(note)

        body.addWidget(_make_label("埋め込みモデル:", 0))
        self.rag_model_combo = QComboBox()
        self.rag_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.rag_model_combo.setMinimumContentsLength(12)
        self.rag_model_combo.setStyleSheet(INPUT_QSS)
        self.rag_model_combo.view().setMinimumWidth(460)
        self.rag_model_combo.setToolTip(rich_tip(
            "検索用のベクトルを作るモデル（埋め込み専用の GGUF）です。🔎 が付いているものは、埋め込み用と検出されたモデルです。\n"
            "multilingual-e5 や bge-m3 など、日本語に対応したモデルが向いています。\n"
            "変更すると、既存のインデックスは「再構築」が必要になります。"
        ))
        self.rag_model_combo.currentIndexChanged.connect(self.on_rag_settings_changed)
        guard_wheel(self.rag_model_combo)
        body.addWidget(self.rag_model_combo)
        self.lbl_rag_model_info = QLabel("")
        self.lbl_rag_model_info.setWordWrap(True)
        self.lbl_rag_model_info.setStyleSheet(f"color: {CLR_SUBTEXT}; font-size: 11px;")
        body.addWidget(self.lbl_rag_model_info)
        btn_hub = QPushButton("🤗 Hugging Face で埋め込みモデルを探す")
        btn_hub.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_hub.setStyleSheet(TOOL_BTN_QSS)
        btn_hub.clicked.connect(self.open_hub_for_embedding)
        body.addWidget(btn_hub)

        self.chk_rag_gpu = QCheckBox("埋め込みに GPU を使う")
        style_checkbox(self.chk_rag_gpu)
        self.chk_rag_gpu.setToolTip(rich_tip("既定はオフ（CPU）。小さな埋め込みモデルは CPU でも十分速く、VRAM を使いません。"))
        self.chk_rag_gpu.toggled.connect(self.on_rag_settings_changed)
        body.addWidget(self.chk_rag_gpu)

        body.addWidget(_make_label("検索で使う部分の数（上位）:", 0))
        self.rag_topk = SliderField(1, 20, step=1)
        self.rag_topk.setToolTip("質問ごとに、関連度の高い順にこの数の部分を取り出します（実際に入る量は、Ctx に応じた予算で制限されます）")
        self.rag_topk.valueChanged.connect(self.on_rag_settings_changed)
        body.addWidget(self.rag_topk)

        self.chk_rag_full = QCheckBox("資料が少ないときは、検索せず全文を入れる")
        style_checkbox(self.chk_rag_full)
        self.chk_rag_full.setToolTip(rich_tip(
            "資料の合計が、Ctx から決まる予算（約 35%）に収まるときは、検索せずに全文を入れます。\n"
            "「全体を要約して」のような依頼にも強くなり、埋め込みモデルのロードも不要になります。"))
        self.chk_rag_full.toggled.connect(self.on_rag_settings_changed)
        body.addWidget(self.chk_rag_full)

        self.chk_rag_unload = QCheckBox("処理の間は生成モデルを解放する（メモリ最優先）")
        style_checkbox(self.chk_rag_unload)
        self.chk_rag_unload.setToolTip(rich_tip(
            "オン: インデックス作成・検索の前に生成モデルをメモリから解放します。ピーク時のメモリは減りますが、"
            "そのたびに生成モデルを読み込み直すため、応答の開始が遅くなります。\n"
            "オフ（既定）: 生成モデルを残したまま、小さな埋め込みモデルだけを一時的に読み込みます。"))
        self.chk_rag_unload.toggled.connect(self.on_rag_settings_changed)
        body.addWidget(self.chk_rag_unload)

        body.addWidget(_make_label("接頭辞（上級者向け。空欄で自動判定 / none で付けない）:", 0))
        self.edit_rag_qprefix = QLineEdit()
        self.edit_rag_qprefix.setPlaceholderText("検索クエリの接頭辞（例: query: ）")
        self.edit_rag_qprefix.setStyleSheet(INPUT_QSS)
        self.edit_rag_qprefix.textChanged.connect(self.on_rag_settings_changed)
        body.addWidget(self.edit_rag_qprefix)
        self.edit_rag_dprefix = QLineEdit()
        self.edit_rag_dprefix.setPlaceholderText("資料側の接頭辞（例: passage: ）")
        self.edit_rag_dprefix.setStyleSheet(INPUT_QSS)
        self.edit_rag_dprefix.textChanged.connect(self.on_rag_settings_changed)
        body.addWidget(self.edit_rag_dprefix)
        return section

    def update_rag_model_hint(self):
        model = str(self.rag_model_combo.currentData() or "")
        if not model:
            text = "未選択です。「🤗 Hugging Face で…」から、埋め込み用の GGUF（multilingual-e5・bge-m3 など）を取得して選んでください。"
        else:
            meta = self.meta_for(model)
            if meta is None:
                text = "⚠ モデルのヘッダを読めませんでした。"
            elif not meta.is_embedding:
                text = "⚠ 埋め込み用のモデルではない可能性があります（検索の精度が出ないことがあります）。"
            else:
                text = f"✔ 埋め込みモデルとして検出しました（{meta.architecture}）。"
            qp, dp = rag_index.resolve_prefixes(model, self.edit_rag_qprefix.text(), self.edit_rag_dprefix.text())
            text += f"\n接頭辞: クエリ「{qp}」 / 資料「{dp}」"
        self.lbl_rag_model_info.setText(text)

    def embedding_model_paths(self) -> List[str]:
        """models フォルダの中の、埋め込み専用のモデルだけ（生成モデルは含めない）"""
        out = []
        for path in llm_engine.get_gguf_models(include_embedding=True):
            meta = self.meta_for(path)
            if meta is not None and meta.is_embedding:
                out.append(path)
        return out

    def refresh_rag_settings_ui(self):
        """埋め込みモデル設定を、保存された値で表示し直す（選べるのは埋め込みモデルだけ）"""
        s = self.rag_settings()
        embed_paths = self.embedding_model_paths()
        note = ""
        saved = s["embed_model"]
        if saved and saved not in embed_paths and os.path.isfile(os.path.join(storage.MODELS_DIR, saved)):
            # 以前の版で、埋め込み用ではないモデルが選ばれていた場合は解除する
            note = f"⚠ 以前選ばれていた「{format_model_display_name(saved)}」は埋め込み用のモデルではないため、選択を解除しました。"
            s["embed_model"] = ""
            self.app_settings["rag"] = dict(s)
            self._defaults_save_timer.start()
        self._rag_loading = True
        try:
            combo = self.rag_model_combo
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("（未選択）", userData="")
            selected = 0
            for path in embed_paths:
                combo.addItem("🔎 " + format_model_display_name(path), userData=path)
                if path == s["embed_model"]:
                    selected = combo.count() - 1
            if s["embed_model"] and combo.itemData(selected) != s["embed_model"]:
                combo.addItem(f"⚠ {format_model_display_name(s['embed_model'])}（見つかりません）", userData=s["embed_model"])
                selected = combo.count() - 1
            combo.setCurrentIndex(selected)
            combo.blockSignals(False)
            self.chk_rag_gpu.setChecked(s["embed_gpu"])
            self.rag_topk.setValue(s["top_k"])
            self.chk_rag_full.setChecked(s["auto_full"])
            self.chk_rag_unload.setChecked(s["unload_gen"])
            self.edit_rag_qprefix.setText(s["query_prefix"])
            self.edit_rag_dprefix.setText(s["doc_prefix"])
            self.update_rag_model_hint()
            if note:
                self.lbl_rag_model_info.setText(self.lbl_rag_model_info.text() + "\n" + note)
        finally:
            self._rag_loading = False
        current = s["embed_model"] if s["embed_model"] in embed_paths else None
        self.embed_nav.set_items([(p, format_model_display_name(p)) for p in embed_paths], current=current, marked=current,
                                 empty_text="インストール済みの埋め込みモデルがありません。下の「Hugging Face からモデルを探す」で取得できます。")
        self.refresh_rag_views()

    def on_rag_settings_changed(self, *_):
        if self._rag_loading:
            return
        new = {
            "embed_model": str(self.rag_model_combo.currentData() or ""),
            "embed_gpu": self.chk_rag_gpu.isChecked(),
            "top_k": int(self.rag_topk.value()),
            "auto_full": self.chk_rag_full.isChecked(),
            "unload_gen": self.chk_rag_unload.isChecked(),
            "query_prefix": self.edit_rag_qprefix.text(),
            "doc_prefix": self.edit_rag_dprefix.text(),
        }
        if new == self.rag_settings():
            return
        self.app_settings["rag"] = new
        self._defaults_save_timer.start()
        self.update_rag_model_hint()
        self.sync_embed_nav()
        self.refresh_rag_views()

    def open_hub_for_embedding(self):
        """Hugging Face 検索画面を、「embedding」で検索した状態で開く"""
        self.open_hub_panel()
        if self.hub_page is not None:
            self.hub_page.search_box.setText("embedding")
            self.hub_page.start_search()

    def open_rag_settings(self):
        self.open_defaults_page(focus_rag=True)

    def make_rag_box(self) -> RagFilesBox:
        box = RagFilesBox()
        box.add_clicked.connect(self.add_rag_files)
        box.add_folder_clicked.connect(self.add_rag_folder)
        box.remove_selected.connect(self.remove_rag_files)
        box.rebuild_clicked.connect(self.rebuild_rag)
        box.cancel_clicked.connect(self.cancel_rag_job)
        box.settings_requested.connect(self.open_rag_settings)
        box.model_chosen.connect(self.on_rag_model_chosen)
        box.set_choices_provider(self.rag_model_choices)
        return box

    def rag_model_problem(self, proj: Optional[Dict[str, Any]] = None) -> str:
        """埋め込みモデルが使えない理由（使えるなら空文字）"""
        model = self.rag_model_for(proj)
        if not model:
            return "埋め込みモデルが未設定です。プロジェクト設定の「埋め込みモデル」で選んでください。"
        if not os.path.isfile(os.path.join(storage.MODELS_DIR, model)):
            return f"埋め込みモデルのファイルが見つかりません: {model}\nプロジェクト設定の「埋め込みモデル」で選び直してください。"
        meta = self.meta_for(model)
        if meta is None or not meta.is_embedding:
            return (f"「{format_model_display_name(model)}」は埋め込み用のモデルではありません。\n"
                    "プロジェクト設定の「埋め込みモデル」で、埋め込みモデルを選び直してください。")
        return ""

    def rag_needs_rebuild(self, summary: Optional[Dict[str, Any]], proj: Optional[Dict[str, Any]] = None) -> bool:
        if not summary or not summary.get("files"):
            return False
        return (summary.get("meta") or {}).get("embed_sig") != rag_index.make_sig(self.rag_embed_cfg(proj))

    def refresh_rag_views(self):
        """プロジェクト設定・チャット内設定の「RAG 用の資料」の表示を、DB の内容で更新する"""
        proj = self.current_project()
        if not proj:
            return
        summary = rag_store.read_summary(storage.rag_db_path(proj["id"]))
        files = summary["files"] if summary else []
        model = self.rag_model_for(proj)
        model_ok = bool(model) and os.path.isfile(os.path.join(storage.MODELS_DIR, model))
        model_text = "埋め込みモデル：" + (format_model_display_name(model) if model else "未設定")
        needs_rebuild = warn = False
        if summary and summary.get("error"):
            state, warn = f"⚠ {summary['error']}", True
        elif not files:
            state = "まだ RAG 用の資料がありません。追加すると、検索用のインデックスを作ります。"
        else:
            chunks = sum(f["n_chunks"] for f in files)
            tokens = sum(f["n_tokens"] for f in files)
            state = f"{len(files)} 件・{chunks:,} 部分・約 {tokens:,} トークン"
            if not model_ok:
                state += "\n⚠ 埋め込みモデルが未設定、またはファイルが見つかりません"
                warn = True
            elif self.rag_needs_rebuild(summary, proj):
                state += "\n⚠ 埋め込みモデル（または接頭辞）が、インデックス作成時と異なります。「再構築」が必要です"
                warn = needs_rebuild = True
            else:
                state += "　✔ インデックス済み"
        busy = self.rag_worker is not None and self._rag_project_id == proj["id"]
        for box in (self.proj_rag, self.chat_rag):
            box.set_info(model_text, model_ok, files, state, warn, needs_rebuild)
            box.set_busy(busy, self._rag_progress)

    # --- インデックス作成のジョブ ---
    def show_rag_problem(self, text: str, title: str = "資料検索（RAG）を使えません"):
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(text)
        b_settings = box.addButton("⚙ 設定を開く", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("閉じる", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is b_settings:
            self.open_rag_settings()

    def add_rag_files(self):
        proj = self.current_project()
        if not proj or self.rag_worker is not None:
            return
        problem = self.rag_model_problem()
        if problem:
            self.show_rag_problem(problem, "RAG 用ファイルを追加できません")
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "RAG 用の資料を選択", "", attachments.dialog_filter(include_images=False, all_first=True))
        if paths:
            self._queue_rag_add(proj, paths)

    def add_rag_folder(self):
        """フォルダ配下のファイルを再帰的に RAG 用資料へ追加する"""
        proj = self.current_project()
        if not proj or self.rag_worker is not None:
            return
        problem = self.rag_model_problem()
        if problem:
            self.show_rag_problem(problem, "RAG 用ファイルを追加できません")
            return
        folder = QFileDialog.getExistingDirectory(self, "RAG 用の資料が入ったフォルダを選択")
        if not folder:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            paths, skipped, overflow = attachments.list_folder_files(folder)
        except attachments.AttachmentError as e:
            QMessageBox.warning(self, "フォルダを開けません", str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        if not paths:
            QMessageBox.information(self, "追加できるファイルがありません",
                                    "このフォルダ配下に、読み取れるファイルが見つかりませんでした（サブフォルダも含めて検索しました）。")
            return
        text = f"フォルダ「{os.path.basename(folder) or folder}」配下の {len(paths)} 個のファイルを追加します（サブフォルダを含みます）。"
        if skipped:
            text += f"\n\n読み取れない形式の {len(skipped)} 個は除外します（例: {', '.join(skipped[:3])}）。"
        if overflow:
            text += f"\n\n一度に追加できるのは {attachments.MAX_FOLDER_FILES} 個までのため、残り {overflow} 個は対象外です。"
        text += "\n\n追加しますか？"
        answer = QMessageBox.question(
            self, "フォルダを追加", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            self._queue_rag_add(proj, paths)

    def _queue_rag_add(self, proj: Dict[str, Any], paths: List[str]):
        job = {"mode": "add", "paths": paths, "pid": proj["id"]}
        summary = rag_store.read_summary(storage.rag_db_path(proj["id"]))
        if self.rag_needs_rebuild(summary):
            answer = QMessageBox.question(
                self, "インデックスの再構築が必要です",
                "既存のインデックスは、別の埋め込みモデル（または接頭辞）で作られています。\n"
                "先に既存の資料を再構築してから、選んだファイルを追加しますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Yes:
                self.request_rag_job({"mode": "rebuild", "paths": None, "pid": proj["id"]}, then=job)
            return
        self.request_rag_job(job)

    def rebuild_rag(self):
        proj = self.current_project()
        if not proj or self.rag_worker is not None:
            return
        problem = self.rag_model_problem()
        if problem:
            self.show_rag_problem(problem, "再構築できません")
            return
        answer = QMessageBox.question(
            self, "インデックスの再構築",
            "RAG 用の資料すべてを、現在の埋め込みモデルで索引し直します。資料の量によっては時間がかかります。\n"
            "（途中で中止しても、元のインデックスは残ります）\n\n実行しますか？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            self.request_rag_job({"mode": "rebuild", "paths": None, "pid": proj["id"]})

    def remove_rag_files(self, ids: list):
        proj = self.current_project()
        if not proj or not ids:
            return
        if self.rag_worker is not None:
            QMessageBox.information(self, "インデックス作成中", "インデックス作成が終わってから削除してください。")
            return
        db = storage.rag_db_path(proj["id"])
        summary = rag_store.read_summary(db) or {"files": []}
        names = [f["name"] for f in summary["files"] if f["id"] in ids]
        listed = "\n".join(f"・{n}" for n in names[:8]) + (f"\n…ほか {len(names) - 8} 件" if len(names) > 8 else "")
        answer = QMessageBox.question(
            self, "資料の削除", f"選択した {len(ids)} 件を RAG 用の資料から削除しますか？\n{listed}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            rag_store.delete_files(db, ids)
        except rag_store.RagError as e:
            QMessageBox.warning(self, "削除できません", str(e))
        self.refresh_rag_views()

    def request_rag_job(self, job: Dict[str, Any], then: Optional[Dict[str, Any]] = None):
        """インデックス作成を依頼する。生成中なら、待つか・生成を止めて始めるかを、その都度ユーザーに確認する"""
        if not self.is_generating:
            self.start_rag_job(job, then)
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("生成中です")
        box.setText("AI が応答を生成中です。インデックス作成は、生成と同時には実行できません。")
        b_wait = box.addButton("生成の完了を待って開始", QMessageBox.ButtonRole.AcceptRole)
        b_stop = box.addButton("生成を停止してすぐ開始", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("キャンセル", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        chosen = box.clickedButton()
        if chosen is b_wait or chosen is b_stop:
            self._rag_pending = (job, then)
            self.lbl_status.setText("⏳ 生成が終わりしだい、インデックス作成を始めます")
            if chosen is b_stop:
                self.stop_generation()

    def start_rag_job(self, job: Dict[str, Any], then: Optional[Dict[str, Any]] = None):
        if self.rag_worker is not None or self.is_generating or job["pid"] not in self.projects_map:
            return
        worker = RagIndexWorker(job["mode"], storage.rag_db_path(job["pid"]), self.rag_embed_cfg(self.projects_map.get(job["pid"])), job.get("paths"))
        worker.progress.connect(self.on_rag_progress)
        worker.finished_ok.connect(lambda report, t=then: self.on_rag_finished(report, t))
        worker.failed.connect(self.on_rag_failed)
        self.workers.add(worker)
        worker.finished.connect(lambda w=worker: self.workers.discard(w))
        self.rag_worker = worker
        self._rag_project_id = job["pid"]
        self._rag_progress = ("準備中…", None)
        self.update_load_button()
        self.refresh_rag_views()
        worker.start()

    def on_rag_progress(self, text: str, done: int, total: int):
        fraction = done / total if total else None
        self._rag_progress = (f"{text}　{done}/{total}" if total else text, fraction)
        self.refresh_rag_views()
        self.lbl_status.setText(
            f"🔎 資料をインデックス中… {int(fraction * 100)}%" if fraction is not None else "🔎 資料を読み込み中…")

    def cancel_rag_job(self):
        if self.rag_worker is not None:
            self.rag_worker.stop()
            self._rag_progress = ("中止しています…", None)
            self.refresh_rag_views()

    def _end_rag_job(self):
        self.rag_worker = None
        self._rag_progress = None
        if not self.is_generating:
            self.lbl_status.setText("")
        self.refresh_rag_views()
        self.update_load_button()

    def _continue_after_rag(self, then: Optional[Dict[str, Any]], ok: bool):
        """続きのジョブ（再構築 → 追加）があれば始め、全部終わったら、待たせていた送信を実行する"""
        if then and ok:
            self.start_rag_job(then)
            if self.rag_worker is not None:
                return
        callback, self._after_index = self._after_index, None
        if callback:
            QTimer.singleShot(0, callback)

    def on_rag_finished(self, report, then: Optional[Dict[str, Any]]):
        self._end_rag_job()
        if report.cancelled:
            status = "⏹ インデックス作成を中止しました" + (f"（{len(report.added)} 件は追加済み）" if report.added else "")
        elif report.added:
            status = f"✅ {len(report.added)} 件の資料をインデックスしました"
        else:
            status = ""
        if not self.is_generating:
            self.lbl_status.setText(status)
        if report.errors:
            QMessageBox.warning(self, "追加できなかったファイル", "\n".join(report.errors))
        notes = report.skipped + report.notes
        if notes:
            QMessageBox.information(self, "インデックス作成に関する注意", "\n".join(notes))
        self._continue_after_rag(then, ok=not report.cancelled and not report.errors)

    def on_rag_failed(self, message: str):
        self._end_rag_job()
        self._after_index = None     # 失敗したときは、待たせていた送信を取り消す（入力欄の内容は残っている）
        QMessageBox.warning(self, "インデックス作成に失敗しました", message)

    def confirm_wait_for_index(self, callback):
        """インデックス作成中に送信されたとき、待つか・作成を中止して送信するかを、その都度確認する"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("資料のインデックス作成中です")
        box.setText("RAG 用の資料をインデックス作成中です。生成は、作成と同時には実行できません。")
        b_wait = box.addButton("完了を待って送信", QMessageBox.ButtonRole.AcceptRole)
        b_abort = box.addButton("作成を中止して送信", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("キャンセル", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        chosen = box.clickedButton()
        if chosen is b_wait:
            self._after_index = callback
            self.lbl_status.setText("⏳ インデックス作成が終わりしだい、送信します")
        elif chosen is b_abort:
            self._after_index = callback
            self.cancel_rag_job()

    # --- 送信時の検索 ---
    def rag_blocking_problem(self, n_ctx: int) -> str:
        """送信前の確認: 検索が必要なのに使えない状態なら、その理由を返す（資料が小さく全文を入れるだけなら問題なし）"""
        pid = self.current_project_id
        if not pid:
            return ""
        db = storage.rag_db_path(pid)
        summary = rag_store.read_summary(db)
        if not summary:
            return ""
        if summary.get("error"):
            return summary["error"]
        if not summary.get("files"):
            return ""
        try:
            mode = rag_index.plan(db, n_ctx, self.project_files_tokens(), self.rag_settings()["auto_full"])["mode"]
        except rag_store.RagError as e:
            return str(e)
        if mode != "search":
            return ""
        problem = self.rag_model_problem()
        if problem:
            return problem
        if self.rag_needs_rebuild(summary):
            return ("RAG 用の資料のインデックスが、現在の埋め込みモデル（または接頭辞）と一致していません。\n"
                    "プロジェクト設定の「RAG 用の資料」で「インデックスを再構築」を押してください。")
        return ""

    def build_rag_request(self, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """生成スレッドへ渡す、資料検索の依頼（rag_index.retrieve の引数）。プロジェクト外・資料なしなら None"""
        pid = self.current_project_id
        if not pid:
            return None
        db = storage.rag_db_path(pid)
        summary = rag_store.read_summary(db)
        if not summary or summary.get("error") or not summary.get("files"):
            return None
        user_msgs = [m for m in self.chat_history if m.get("role") == "user"]
        if not user_msgs:
            return None
        latest_text = str(user_msgs[-1].get("content", "")).strip()
        # あいさつ・短い相づちだけの発言では検索を起動しない。資料参照が必要そうな依頼は通常どおり検索する。
        if re.fullmatch(r"(?:こんにちは|こんばんは|おはよう(?:ございます)?|やあ|ありがとう(?:ございます)?|了解|わかった|はい|いいえ|うん|なるほど|OK|ok|thanks|thank you)[！!。．.？? ]*", latest_text, re.I):
            return None
        previous = str(user_msgs[-2].get("content", "")) if len(user_msgs) > 1 else ""
        reserved = self.project_files_tokens() + sum(
            attachments.estimate_tokens(str(f.get("text", ""))) for f in user_msgs[-1].get("files") or [])
        settings = self.rag_settings()
        return {
            "db_path": db, "embed_cfg": self.rag_embed_cfg(),
            "query": rag_index.build_query(str(user_msgs[-1].get("content", "")), previous),
            "n_ctx": int(cfg["n_ctx"]), "top_k": max(int(settings["top_k"]), min(80, int(cfg["n_ctx"]) // 256)), "auto_full": settings["auto_full"],
            "reserved_tokens": reserved,
        }

    def on_rag_result(self, info: Any):
        """検索の結果（参照した資料）。生成中の応答の下へ表示し、応答の完了時に履歴へ保存する"""
        if isinstance(info, dict) and info.get("mode") not in (None, "none") and info.get("refs"):
            self.current_rag = {"mode": info["mode"], "refs": list(info["refs"])}
        else:
            self.current_rag = None
        self._live_dirty = True

    # ------------------------------------------------------------------ 履歴リスト
    @staticmethod
    def chat_title(chat: Dict[str, Any]) -> str:
        if chat.get("title"):
            return chat["title"]
        messages = chat.get("messages", [])
        if not messages:
            return "新しいチャット"
        first_msg = messages[0].get("content", "")
        _, clean_title, _ = parse_think_content(first_msg)
        clean_title = (clean_title or first_msg).replace("\n", " ")
        return clean_title[:14] + "..." if len(clean_title) > 14 else clean_title

    @staticmethod
    def _chat_matches(chat: Dict[str, Any], query: str) -> bool:
        if query in LocalLlmAppUI.chat_title(chat).lower():
            return True
        return any(query in (m.get("content") or "").lower() for m in chat.get("messages", []))

    def refresh_history_list(self):
        all_chats = storage.load_chat_histories()
        self.chats_map = {chat["id"]: chat for chat in all_chats}
        query = self.search_box.text().strip().lower()

        self.history_list.clear()
        for chat in all_chats:
            if chat.get("project_id"):
                continue   # プロジェクト内のチャットは、プロジェクトの画面から開く
            if query and not self._chat_matches(chat, query):
                continue
            item = QListWidgetItem(f"💬 {self.chat_title(chat)}")
            item.setData(Qt.ItemDataRole.UserRole, chat["id"])
            self.history_list.addItem(item)
            if chat["id"] == self.current_chat_id:
                self.history_list.setCurrentItem(item)
        future_fx.sweep_list(self.history_list)
        if self.current_project_id and self.center_stack.currentWidget() is self.project_home:
            self.refresh_project_home()

    def on_history_selected(self, item):
        self.open_chat(item.data(Qt.ItemDataRole.UserRole))

    def open_chat(self, chat_id: str):
        """チャットを開く（通常のチャット・プロジェクト内のチャット共通）"""
        chat_data = self.chats_map.get(chat_id)
        if not chat_data:
            return
        project_id = chat_data.get("project_id")
        project_id = project_id if project_id in self.projects_map else None

        self.current_project_id = project_id   # 設定の解決（実効設定）より先に確定させる
        self.current_chat_id = chat_id
        self.chat_history = list(chat_data.get("messages", []))
        self.think_expanded = set()
        self.refs_expanded = set()
        self.stack.setCurrentIndex(0)
        self.show_chat_view(project_chat=bool(project_id))
        self.apply_chat_config(chat_data)
        self.update_input_state()
        self.sync_project_list_selection()

        if self.is_generating and chat_id == self.generating_chat_id:
            self.update_live_display()
        else:
            self.usage_info = None
            self.update_status_label()
            self.render_html_history(self.chat_history, force_bottom=True)

    def show_history_menu(self, pos):
        item = self.history_list.itemAt(pos)
        if item is None:
            return
        chat_id = item.data(Qt.ItemDataRole.UserRole)
        chat = self.chats_map.get(chat_id)
        if not chat:
            return

        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        act_rename = menu.addAction("✏ 名前を変更")
        act_export = menu.addAction("📤 Markdownでエクスポート")
        menu.addSeparator()
        act_delete = menu.addAction("🗑 削除")
        chosen = menu.exec(self.history_list.viewport().mapToGlobal(pos))

        if chosen == act_rename:
            self.rename_chat(chat_id, chat)
        elif chosen == act_export:
            self.export_chat(chat)
        elif chosen == act_delete:
            self.delete_chat(chat_id)

    def rename_chat(self, chat_id: str, chat: Dict[str, Any]):
        text, ok = QInputDialog.getText(
            self, "名前の変更", "新しいタイトル（空欄で自動タイトルに戻す）:", text=self.chat_title(chat)
        )
        if ok:
            storage.rename_chat(chat_id, text)
            self.refresh_history_list()

    def export_chat(self, chat: Dict[str, Any]):
        path, _ = QFileDialog.getSaveFileName(
            self, "チャットをエクスポート", f"{chat.get('id', 'chat')}.md", "Markdown (*.md)"
        )
        if not path:
            return
        try:
            storage.export_chat_markdown(chat, path)
            QMessageBox.information(self, "エクスポート完了", f"保存しました:\n{path}")
        except OSError as e:
            QMessageBox.warning(self, "エクスポート失敗", str(e))

    def delete_chat(self, chat_id: str):
        if self.is_generating and chat_id == self.generating_chat_id:
            QMessageBox.information(self, "生成中", "生成中のチャットは削除できません。停止してから削除してください。")
            return
        reply = QMessageBox.question(
            self, "削除の確認", "このチャットを削除しますか？（元に戻せません）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        storage.delete_chat(chat_id)
        if self.current_chat_id == chat_id:
            self.reset_chat()
        self.refresh_history_list()

    def reset_chat(self):
        self.current_project_id = None   # 「新しいチャット」は常にプロジェクト外の通常チャット
        self.show_chat_view(project_chat=False)
        self.sync_project_list_selection()
        self.current_chat_id = None
        self.chat_history = []
        self.think_expanded = set()
        self.refs_expanded = set()
        self.chat_overrides = {}
        self.sync_toolbar()
        self.refresh_settings_panel()
        self.chat_display.clear()
        self.history_list.clearSelection()
        self.history_list.setCurrentItem(None)
        if not self.is_generating:
            self.usage_info = None
            self.update_status_label()
        self.update_input_state()

    # ------------------------------------------------------------------ 入力状態・添付
    def _style_input_container(self, focused: bool = False):
        """入力コンテナの枠と影。フォーカス中はアクセント色に光らせる"""
        border = CLR_USER_BUBBLE if focused else CLR_INPUT_BORDER
        self.input_container.setStyleSheet(f"""
            QFrame#inputContainer {{
                background-color: {CLR_INPUT_BG};
                border: 1px solid {border};
                border-radius: 16px;
            }}
        """)
        shadow = getattr(self, "input_shadow", None)
        if shadow is not None:
            shadow.setColor(QColor(91, 99, 240, 95) if focused else QColor(0, 0, 0, 140))

    def update_input_state(self):
        generating_here = self.is_generating and self.current_chat_id == self.generating_chat_id
        self.btn_stop.setVisible(generating_here)
        self.btn_send.setVisible(not generating_here)
        self.btn_send.setEnabled(not self.is_generating)
        self.project_home.set_busy(self.is_generating)
        self.update_load_button()

    # --- 添付: ＋ボタンのメニュー（画像 / ファイル / テキスト） ---
    def attach_in_project_home(self) -> bool:
        return self.center_stack.currentWidget() is self.project_home

    def resolve_project_model(self, proj: Optional[Dict[str, Any]]) -> str:
        """新しいチャットで使うモデル: プロジェクトの既定モデル。無ければ、いま選択中のモデルで代替する"""
        model = (proj or {}).get("model") or ""
        installed = [self.model_selector.itemData(i) for i in range(self.model_selector.count())]
        return model if model in installed else (self.model_selector.currentData() or "")

    def attach_can_vision(self) -> bool:
        """添付先のモデルが画像入力に対応しているか（プロジェクトのトップでは、プロジェクトの既定モデルで判定する）"""
        if self.attach_in_project_home():
            model = self.resolve_project_model(self.current_project())
            return bool(model) and llm_engine.has_vision(model)
        return self.can_vision

    def attach_n_ctx(self) -> int:
        if self.attach_in_project_home():
            return self.effective_settings(self.resolve_project_model(self.current_project()), {})["n_ctx"]
        return self.effective_settings()["n_ctx"]

    def show_attach_menu(self, button: QWidget, below: bool = False):
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        menu.setToolTipsVisible(True)
        can_image = self.attach_can_vision()
        act_image = menu.addAction("🖼  画像を追加")
        act_image.setEnabled(can_image)
        if not can_image:
            act_image.setToolTip("選択中のモデルは画像入力に未対応です（同じフォルダに mmproj-*.gguf が必要です）")
        act_file = menu.addAction("📄  ファイルを追加")
        act_text = menu.addAction("📝  テキストを追加")
        y = button.height() + 4 if below else -menu.sizeHint().height() - 4
        chosen = menu.exec(button.mapToGlobal(QPoint(0, y)))
        if chosen is None:
            return
        if chosen == act_image:
            self.choose_images()
        elif chosen == act_file:
            self.choose_files()
        elif chosen == act_text:
            self.add_text_attachment()

    def choose_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "添付する画像を選択", "", attachments.image_filter() + ";;すべてのファイル (*)")
        images = [p for p in paths if attachments.is_image(p)]
        if images:
            self._add_images(images)
            self.update_attach_button()

    def choose_files(self):
        """選んだファイルを種類で振り分けて添付する（画像 → Vision / それ以外 → テキストとして本文を取り込む）"""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "添付するファイルを選択", "", attachments.dialog_filter(include_images=False))
        if not paths:
            return
        images = [p for p in paths if attachments.is_image(p)]
        others = [p for p in paths if not attachments.is_image(p)]
        if images:
            self._add_images(images)
        if others:
            self._add_files(others)
        self.update_attach_button()

    def add_text_attachment(self):
        dlg = TextAttachDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, text = dlg.result_values()
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            return
        if "." not in name:
            name += ".txt"
        truncated = len(text) > attachments.MAX_CHARS
        self._commit_added([attachments.Attachment(name=name, text=text[:attachments.MAX_CHARS], truncated=truncated)])
        self.update_attach_button()

    def on_image_pasted(self, image):
        """Ctrl+V でクリップボードの画像が貼り付けられた: 画像入力に対応していれば添付する"""
        if not self.attach_can_vision():
            QMessageBox.information(
                self, "画像入力に未対応",
                "選択中のモデルは画像入力に未対応のため、貼り付けた画像は添付できません\n"
                "（同じフォルダに mmproj-*.gguf があるモデルで使えます）。",
            )
            return
        path = storage.new_image_path(".png")
        if not image.save(path, "PNG"):
            QMessageBox.warning(self, "画像を貼り付けられません", "クリップボードの画像を保存できませんでした。")
            return
        self.pending_images.append(path)
        self._pasted_images.add(path)
        self.update_attach_button()

    def _drop_pasted(self, path: str):
        """貼り付けたまま送信しなかった画像ファイルを片付ける（履歴に使われた画像は対象外）"""
        if path in self._pasted_images:
            self._pasted_images.discard(path)
            try:
                os.remove(path)
            except OSError:
                pass

    def _add_images(self, paths: List[str]):
        if not self.attach_can_vision():
            QMessageBox.information(
                self, "画像入力に未対応",
                "このモデルのフォルダに mmproj-*.gguf が見つかりません。\n"
                "画像入力に対応したモデルと mmproj を同じフォルダに配置してください。",
            )
            return
        self.pending_images.extend(paths)   # 画像入力への切り替えは、送信時に画像の有無から自動で行う

    def _add_files(self, paths: List[str]):
        added: List[attachments.Attachment] = []
        errors: List[str] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for path in paths:
                try:
                    added.append(attachments.read_attachment(path))
                except attachments.AttachmentError as e:
                    errors.append(f"・{os.path.basename(path)}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            QMessageBox.warning(self, "添付できなかったファイル", "\n".join(errors))
        if added:
            self._commit_added(added)

    def _commit_added(self, added: List[attachments.Attachment]):
        """読み込み済みの添付（ファイル・貼り付けテキスト）を、数と長さを確認して添付予定へ加える"""
        if len(self.pending_files) + len(added) > attachments.MAX_PENDING_FILES:
            QMessageBox.warning(
                self, "添付数の上限",
                f"一度に添付できるテキスト系ファイルは {attachments.MAX_PENDING_FILES} 個までです。",
            )
            return
        # モデルのロード前なので、トークン数は推定値。収まらなそうなら先に確認する
        n_ctx = self.attach_n_ctx()
        estimate = sum(
            attachments.estimate_tokens(f["text"]) for f in self.pending_files + [a.to_message() for a in added]
        ) + self.project_files_tokens()
        if estimate > n_ctx * ATTACH_CTX_WARN_RATIO:
            answer = QMessageBox.question(
                self, "ファイルが長い可能性があります",
                f"添付の合計は推定で約 {estimate:,} トークンで、Ctx ({n_ctx:,}) の約 {estimate * 100 // n_ctx}% です。\n"
                "コンテキストに収まらない場合は、送信時にエラーになります。\n"
                "（Ctx を増やすか、ファイルを分割してください）\n\nこのまま添付しますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.pending_files.extend(a.to_message() for a in added)

        notes = [f"・{a.name}: {a.warning}" for a in added if a.warning]
        notes += [f"・{a.name}: 大きいため先頭 {attachments.MAX_CHARS:,} 文字だけを添付します" for a in added if a.truncated]
        if notes:
            QMessageBox.information(self, "添付に関する注意", "\n".join(notes))

    def clear_pending_attachments(self):
        for p in self.pending_images:
            self._drop_pasted(p)
        self.pending_images = []
        self.pending_files = []
        self.update_attach_button()

    def update_attach_button(self):
        """添付予定のファイルを1件ずつチップで表示する（クリックするとそのファイルだけ解除）。チャット欄とプロジェクトのトップの両方へ出す"""
        entries = [("img", i, os.path.basename(p), "画像") for i, p in enumerate(self.pending_images)]
        for i, f in enumerate(self.pending_files):
            detail = f"{len(str(f.get('text', ''))):,}文字" + ("・先頭のみ" if f.get("truncated") else "")
            entries.append(("file", i, str(f.get("name", "")), detail))
        for lay, bar in ((self.attach_layout, self.attach_bar), (self.project_home.attach_layout, self.project_home.attach_bar)):
            clear_layout(lay)
            for kind, idx, name, detail in entries:
                shown = name if len(name) <= 28 else name[:25] + "…"
                btn = QPushButton(f"{'🖼' if kind == 'img' else '📄'} {shown}  ✕")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setStyleSheet(CHIP_QSS)
                btn.setToolTip(f"{name}（{detail}）\nクリックでこの添付だけを解除")
                btn.clicked.connect(lambda _checked=False, k=kind, n=idx: self.remove_pending(k, n))
                lay.addWidget(btn)
            if len(entries) > 1:
                btn_all = QPushButton("すべて解除")
                btn_all.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_all.setStyleSheet(CHIP_QSS)
                btn_all.clicked.connect(self.clear_pending_attachments)
                lay.addWidget(btn_all)
            bar.setVisible(bool(entries))
        self.update_load_button()

    def remove_pending(self, kind: str, index: int):
        target = self.pending_images if kind == "img" else self.pending_files
        if 0 <= index < len(target):
            removed = target.pop(index)
            if kind == "img":
                self._drop_pasted(removed)
        self.update_attach_button()

    # ------------------------------------------------------------------ アクションリンク
    def on_anchor_clicked(self, url: QUrl):
        """メッセージ下部のアクションボタン(コピー・再生成・編集・コードコピー)を処理"""
        scheme = url.scheme()
        path = url.path()
        try:
            if scheme == "copy":
                self.copy_plain_text_at(int(path))
            elif scheme == "regen":
                self.confirm_and_regenerate(int(path))
            elif scheme == "edit":
                self.edit_user_message(int(path))
            elif scheme == "copyuser":
                self.copy_user_prompt(int(path))
            elif scheme == "think":
                self.toggle_think(int(path))
            elif scheme == "refs":
                self.toggle_refs(int(path))
            elif scheme == "preview":
                msg_idx, kind, n = path.split("_")
                self.preview_attachment(int(msg_idx), kind, int(n))
            elif scheme == "copycode":
                msg_idx, blk_idx = path.split("_")
                self.copy_code_block(int(msg_idx), int(blk_idx))
        except ValueError:
            logger.warning("不正なアクションリンク: %s", url.toString())

    def toggle_think(self, idx: int):
        """思考プロセスの全文表示 / 折りたたみを切り替える"""
        if idx in self.think_expanded:
            self.think_expanded.discard(idx)
        else:
            self.think_expanded.add(idx)
        if self.is_generating and self.current_chat_id == self.generating_chat_id:
            self.update_live_display()
        else:
            self.render_html_history(self.chat_history)   # スクロール位置は維持される

    def toggle_refs(self, idx: int):
        """参照した資料の表示 / 折りたたみを切り替える"""
        if idx in self.refs_expanded:
            self.refs_expanded.discard(idx)
        else:
            self.refs_expanded.add(idx)
        if self.is_generating and self.current_chat_id == self.generating_chat_id:
            self.update_live_display()
        else:
            self.render_html_history(self.chat_history)

    def _set_clipboard(self, text: str, tip: str):
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        QToolTip.showText(self.cursor().pos(), tip, self)

    def copy_plain_text_at(self, idx: int):
        """指定したメッセージのマークダウンを除去してクリップボードにコピー"""
        if 0 <= idx < len(self.chat_history):
            plain = strip_markdown(self.chat_history[idx].get("content", ""))
            self._set_clipboard(plain, "📋 マークダウン記号を除外してコピーしました")

    def copy_user_prompt(self, idx: int):
        """ユーザーが入力した文章を、そのまま（Markdown を除かずに）クリップボードへコピーする"""
        if 0 <= idx < len(self.chat_history) and self.chat_history[idx].get("role") == "user":
            self._set_clipboard(str(self.chat_history[idx].get("content", "")), "📋 入力した文章をコピーしました")

    def copy_code_block(self, msg_idx: int, blk_idx: int):
        if 0 <= msg_idx < len(self.chat_history):
            _, answer, _ = parse_think_content(self.chat_history[msg_idx].get("content", ""))
            blocks = extract_code_blocks(answer)
            if 0 <= blk_idx < len(blocks):
                self._set_clipboard(blocks[blk_idx].rstrip("\n"), "📋 コードをコピーしました")

    def preview_attachment(self, msg_idx: int, kind: str, n: int):
        """ユーザー発言に付けた添付ファイル・画像の内容を、別ウィンドウで見せる"""
        if not 0 <= msg_idx < len(self.chat_history):
            return
        msg = self.chat_history[msg_idx]
        dlg: Optional[AttachmentPreviewDialog] = None
        if kind == "file":
            files = msg.get("files") or []
            if 0 <= n < len(files):
                f = files[n]
                dlg = AttachmentPreviewDialog(str(f.get("name", "")), str(f.get("text", "")), bool(f.get("truncated")), parent=self)
        elif kind == "img":
            images = msg.get("images") or []
            if 0 <= n < len(images):
                dlg = AttachmentPreviewDialog(os.path.basename(images[n]), image_path=images[n], parent=self)
        if dlg is not None:
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dlg.show()

    def confirm_and_regenerate(self, idx: int):
        """ダイアログで確認を取った上でAI応答を再生成する"""
        if self.is_generating:
            QMessageBox.information(self, "生成中", "現在応答を生成中です。完了までお待ちください。")
            return
        if self.rag_worker is not None:
            QMessageBox.information(self, "インデックス作成中", "RAG 用の資料をインデックス作成中です。完了後に再生成してください。")
            return
        if not (0 <= idx < len(self.chat_history)) or self.chat_history[idx].get("role") != "assistant":
            return
        model_path = self.model_selector.currentData()
        if not model_path:
            QMessageBox.warning(self, "モデル未選択", "推論に使用する GGUF モデルを選択してください。")
            return
        if not self.current_chat_id:
            return

        reply = QMessageBox.question(
            self, "再生成の確認",
            "この応答を再生成しますか？\n（この応答以降のやり取りは削除され、再生成されます。\n"
            "失敗した場合は元の応答に戻ります）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.regen_backup = (self.current_chat_id, self.chat_history[idx:])
        self.chat_history = self.chat_history[:idx]
        self.think_expanded = {i for i in self.think_expanded if i < idx}
        self.refs_expanded = {i for i in self.refs_expanded if i < idx}
        self.start_generation(model_path)

    def edit_user_message(self, idx: int):
        """過去のユーザー発言を入力欄に戻し、そこから先の履歴を破棄して再送できるようにする"""
        if self.is_generating:
            QMessageBox.information(self, "生成中", "生成中は編集できません。完了または停止してからお試しください。")
            return
        if not (0 <= idx < len(self.chat_history)) or self.chat_history[idx].get("role") != "user":
            return
        reply = QMessageBox.question(
            self, "編集の確認",
            "この発言を編集して再送しますか？\n（この発言以降のやり取りは削除されます）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        msg = self.chat_history[idx]
        self.chat_history = self.chat_history[:idx]
        self.think_expanded = {i for i in self.think_expanded if i < idx}
        self.refs_expanded = {i for i in self.refs_expanded if i < idx}
        self.input_box.setPlainText(msg.get("content", ""))
        self.pending_images = list(msg.get("images") or [])
        self.pending_files = [dict(f) for f in msg.get("files") or []]
        self.update_attach_button()

        model_path = self.model_selector.currentData() or ""
        if self.current_chat_id:
            if self.chat_history:
                self.persist_chat(self.current_chat_id, model_path, self.chat_history, self.collect_config())
            else:
                storage.delete_chat(self.current_chat_id, delete_images=False)
            self.refresh_history_list()
        self.render_html_history(self.chat_history, force_bottom=True)
        self.input_box.setFocus()

    # ------------------------------------------------------------------ 送信・生成
    # ------------------------------------------------------------------ モデルの先読み
    def preload_config(self) -> Dict[str, Any]:
        """先読みに使う設定。送信時の collect_config() と同じ値にする（食い違うと送信時に再ロードされる）"""
        cfg = self.collect_config()
        if self.can_vision and self.pending_images:
            cfg["use_vision"] = True   # 画像を添付済みなら、送信時も画像入力でロードされる
        return cfg

    def update_load_button(self):
        """ロードボタンの表示。ロード中=進捗(%) / ロード済み=「ロードを解除」 / 未ロード=「モデルをロード」"""
        btn = self.btn_load_model
        if self.load_worker is not None or self.load_fraction is not None:
            self._paint_load_progress()
            return
        self._set_load_qss(LOAD_BTN_QSS)
        model = self.model_selector.currentData()
        if not model:
            btn.setText("📥 モデルをロード")
            btn.setEnabled(False)
            btn.setToolTip("")
            return
        cfg = self.preload_config()
        loaded = llm_engine.is_model_loaded(
            model, cfg["n_ctx"], cfg["n_gpu_layers"], cfg["use_vision"], cfg["cache_type_k"], cfg["cache_type_v"], cfg
        )
        # 生成中にモデルを入れ替える・解放するとクラッシュするため、どちらも押せなくする
        btn.setEnabled(not self.is_generating and self.rag_worker is None)
        if loaded:
            btn.setText("⏏ ロードを解除")
            btn.setToolTip(rich_tip(
                "モデルをメモリから解放します（生成中は解除できません）。\n"
                "再び使うときは、メッセージの送信時、またはこのボタンで読み込み直します。"
            ))
        else:
            btn.setText("📥 モデルをロード")
            tip = ("今の設定でモデルを先に読み込みます。プロンプトを書いている間にロードを済ませると、"
                   "送信後の待ち時間が減ります。")
            if llm_engine.is_any_model_loaded():
                tip += "\n別のモデル・設定が読み込み済みです（このボタンで置き換わります）。右クリックで解除だけもできます。"
            btn.setToolTip(rich_tip(tip))

    def _set_load_qss(self, qss: str):
        if qss != self._load_qss:
            self._load_qss = qss
            self.btn_load_model.setStyleSheet(qss)

    def _paint_load_progress(self):
        """ロード中のボタン: 進捗に合わせて左から塗りつぶし、% を表示する（カウントアップは右上のステータスへ）"""
        btn = self.btn_load_model
        btn.setEnabled(False)
        btn.setToolTip(rich_tip("モデルを読み込んでいます。ボタンの塗りと % が進捗です。"))
        if self.load_fraction is None:
            btn.setText("⏳ ロード中…")
            self._set_load_qss(LOAD_BTN_QSS)
            return
        pct = int(self.load_fraction * 100)
        btn.setText(f"⏳ ロード中… {pct}%")
        p = min(max(pct / 100, 0.01), 0.99)
        grad = (
            f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {CLR_USER_BUBBLE}, stop:{p:.2f} {CLR_USER_BUBBLE}, "
            f"stop:{p + 0.004:.3f} {CLR_INPUT_BG}, stop:1 {CLR_INPUT_BG})"
        )
        self._set_load_qss(
            TOOL_BTN_QSS
            + f"QPushButton {{ background-color: {grad}; border-color: {CLR_USER_BUBBLE}; }}"
            + "QPushButton:disabled { color: #ffffff; }"
        )

    def on_load_button_clicked(self):
        """未ロードなら読み込み、今の設定でロード済みなら解除する"""
        if self.load_worker is not None or self.is_generating or self.rag_worker is not None:
            return
        model = self.model_selector.currentData()
        if not model:
            return
        cfg = self.preload_config()
        if llm_engine.is_model_loaded(
            model, cfg["n_ctx"], cfg["n_gpu_layers"], cfg["use_vision"], cfg["cache_type_k"], cfg["cache_type_v"], cfg
        ):
            self.unload_model_now()
        else:
            self.load_model_now()

    def show_load_menu(self, pos):
        """右クリック: 設定を変えて「ロード済み」でなくなっていても、読み込み済みのモデルを解除できる"""
        if self.load_worker is not None or self.is_generating or self.rag_worker is not None \
                or not llm_engine.is_any_model_loaded():
            return
        menu = QMenu(self)
        menu.setStyleSheet(MENU_QSS)
        action = menu.addAction(f"⏏ 読み込み済みのモデルを解除（{llm_engine.loaded_model_name()}）")
        if menu.exec(self.btn_load_model.mapToGlobal(pos)) == action:
            self.unload_model_now()

    def unload_model_now(self):
        if self.load_worker is not None or self.is_generating or self.rag_worker is not None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            llm_engine.unload_current_model()
        finally:
            QApplication.restoreOverrideCursor()
        self.lbl_status.setText("⏏ モデルのロードを解除しました")
        self.update_load_button()

    def load_model_now(self):
        if self.load_worker is not None or self.is_generating or self.rag_worker is not None:
            return
        model = self.model_selector.currentData()
        if not model:
            return
        worker = ModelLoadWorker(model, self.preload_config())
        worker.loaded.connect(self.on_model_loaded)
        worker.error_occurred.connect(self.on_model_load_error)
        worker.progress.connect(self.on_load_progress)
        self.workers.add(worker)
        worker.finished.connect(lambda w=worker: self.workers.discard(w))
        self.load_worker = worker
        self.load_fraction = None
        self.load_started = time.time()
        self.load_timer.start()
        self.on_load_tick()
        worker.start()

    def on_load_progress(self, fraction: float):
        """ロード進捗（0.0〜1.0）。完了前に 100% と出さないよう 99% で止める"""
        value = min(float(fraction), 0.99)
        if self.load_fraction is None or value > self.load_fraction:
            self.load_fraction = value
            self.update_load_button()

    def on_load_tick(self):
        """経過時間のカウントアップは右上のステータス表示へ（ボタンは進捗 % の表示）"""
        self.lbl_status.setText(f"⚙ モデルをロード中... {time.time() - self.load_started:.0f}s")
        self.update_load_button()

    def _finish_preload(self):
        self.load_timer.stop()
        self.load_worker = None
        self.load_fraction = None
        self.update_load_button()

    def check_gpu_support(self, n_gpu_layers: int):
        """GPU Layers を指定しているのに llama.cpp が CPU 専用ビルドなら、原因と対処を一度だけ案内する"""
        if n_gpu_layers == 0 or self._gpu_warned or llm_engine.gpu_offload_supported() is not False:
            return
        self._gpu_warned = True
        QTimer.singleShot(0, lambda: QMessageBox.warning(self, "GPU が使われていません", llm_engine.GPU_BUILD_HELP))

    def on_model_loaded(self, seconds: float):
        self._finish_preload()
        self.check_gpu_support(int(self.preload_config()["n_gpu_layers"]))
        if not self.is_generating:
            self.lbl_status.setText(f"✅ モデルのロード完了 ({seconds:.1f}s)")

    def on_model_load_error(self, error_message: str):
        self._finish_preload()
        if not self.is_generating:
            self.lbl_status.setText("")
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle("モデルのロードに失敗しました")
        msg_box.setText("モデルを読み込めませんでした。")
        msg_box.setInformativeText(error_message)
        msg_box.exec()

    # ------------------------------------------------------------------ 送信・生成
    def capture_memory_candidate(self, text: str):
        """明示的な自己紹介・好み・記憶依頼だけを候補としてローカル保存する簡易メモリ。"""
        text = (text or "").strip()
        markers = ("覚えておいて", "記憶して", "今後は", "私は", "僕は", "自分は", "私の好み", "僕の好み", "いつも", "プログラミング未経験")
        if not text or not any(m in text for m in markers) or len(text) > 600:
            return
        memory = self.app_settings.setdefault("memory", {"items": []})
        items = memory.setdefault("items", [])
        candidate = text
        if candidate not in items:
            items.append(candidate)
            memory["items"] = items[-100:]
            storage.save_settings(self.app_settings)

    def on_selection_question(self, selected_text: str):
        """回答内で選択された文章について、質問文を入力欄へ組み立てる。"""
        selected_text = (selected_text or "").strip()
        if not selected_text:
            return
        question, ok = QInputDialog.getText(self, "選択箇所について質問", "この箇所について何を知りたいですか？")
        if not ok or not question.strip():
            return
        self.input_box.setPlainText(f"次のAI回答の選択箇所について質問します。\n\n<選択箇所>\n{selected_text}\n</選択箇所>\n\n質問: {question.strip()}")
        self.input_box.setFocus()

    def send_message(self):
        if self.is_generating:
            QMessageBox.information(
                self, "生成中", "現在AIが応答を生成中です。完了するか停止ボタンを押してから送信してください。"
            )
            return
        if self.rag_worker is not None:
            self.confirm_wait_for_index(self.send_message)
            return

        user_text = self.input_box.toPlainText().strip()
        if not user_text and not self.pending_images and not self.pending_files:
            return
        if not user_text:
            user_text = (
                "添付ファイルの内容を確認し、要点をまとめてください。" if self.pending_files
                else "この画像について説明してください。"
            )

        model_path = self.model_selector.currentData()
        if not model_path:
            QMessageBox.warning(self, "モデル未選択", "推論に使用する GGUF モデルを選択してください。")
            return

        problem = self.rag_blocking_problem(self.effective_settings()["n_ctx"])
        if problem:
            self.show_rag_problem(problem)
            return

        if self.pending_images and not self.can_vision:
            QMessageBox.warning(
                self, "画像入力に未対応",
                "選択中のモデルは画像入力に未対応です（同じフォルダに mmproj-*.gguf がありません）。\n"
                "画像の添付を解除するか、画像入力に対応したモデルへ切り替えてください。",
            )
            return

        message: Dict[str, Any] = {"role": "user", "content": user_text}
        self.capture_memory_candidate(user_text)
        if self.pending_files:
            message["files"] = [dict(f) for f in self.pending_files]   # 本文は AI に渡す直前にだけ差し込む
        if self.pending_images:
            try:
                message["images"] = [storage.save_image_copy(p) for p in self.pending_images]
            except OSError as e:
                QMessageBox.warning(self, "画像の読み込み失敗", str(e))
                return

        self.input_box.clear()
        self.pending_images = []
        self.pending_files = []
        self.update_attach_button()

        self._pasted_images.difference_update(message.get("images") or [])   # 履歴で使う画像は片付けの対象から外す
        if not self.current_chat_id:
            self.current_chat_id = storage.new_chat_id()
        self.chat_history.append(message)
        self.start_generation(model_path)

    def start_generation(self, model_path: str):
        """現在の chat_history を元に推論スレッドを開始する（送信・再生成で共通）"""
        cfg = self.collect_config()
        self.check_gpu_support(int(cfg["n_gpu_layers"]))
        self.gen_config = {"model": model_path, **cfg}   # 保存時に使う設定スナップショット
        self.generating_chat_id = self.current_chat_id
        rag_request = self.build_rag_request(cfg)        # プロジェクトに RAG 用の資料があるときだけ。検索は生成スレッドで行う

        self.persist_chat(self.generating_chat_id, model_path, self.chat_history, cfg)
        self.chat_widgets["system_prompt"].mark_saved()  # type: ignore[attr-defined]   # 送信時にシステムプロンプトも保存される
        self.refresh_history_list()
        self.render_html_history(self.chat_history, force_bottom=True)

        self.current_ai_response = ""
        self.current_rag = None
        self.chunk_count = 0
        self.notice_text = ""
        self.usage_info = None
        self.update_status_label()
        if self._last_gen_model == model_path and self._last_gen_vision is not None \
                and self._last_gen_vision != cfg["use_vision"]:
            self.lbl_status.setText("🔄 画像入力の切り替えのため、モデルを読み込み直します（少し時間がかかります）")
        self._last_gen_model, self._last_gen_vision = model_path, cfg["use_vision"]
        self.start_time = time.time()
        self.load_end_time = None
        self.thinking_end_time = None
        self.last_chunk_time = time.time()
        self.is_generating = True
        self.current_status = "retrieving" if rag_request else "loading"
        self._live_dirty = True
        self.update_input_state()
        self.timer.start()

        run_cfg = dict(cfg)   # 共通資料はシステムプロンプトの先頭へ足して渡す（履歴ファイルの設定には含めない）
        run_cfg["system_prompt"] = self.compose_system_prompt(str(cfg.get("system_prompt") or ""))
        if self.chk_memory.isChecked():
            memory_items = (self.app_settings.get("memory") or {}).get("items", [])
            memory_items = [str(x).strip() for x in memory_items if str(x).strip()]
            if memory_items:
                memory_context = "ユーザーについて過去の会話から保存されたメモリです。現在の依頼に関係するときだけ参考にし、矛盾する新しい情報を優先してください。\n" + "\n".join(f"- {x}" for x in memory_items[:100])
                run_cfg["system_prompt"] = memory_context + "\n\n---\n" + run_cfg["system_prompt"]
        worker = StreamWorker(model_path, attachments.inject_attachments(self.chat_history), run_cfg, rag_request)
        worker.rag_result.connect(self.on_rag_result)
        worker.chunk_received.connect(self.on_ai_chunk)
        worker.status_changed.connect(self.on_status_changed)
        worker.finished_signal.connect(self.on_ai_finished)
        worker.error_occurred.connect(self.on_ai_error)
        worker.notice.connect(self.on_notice)
        worker.usage.connect(self.on_usage)
        worker.progress.connect(self.on_load_progress)
        self.workers.add(worker)
        worker.finished.connect(lambda w=worker: self.workers.discard(w))
        self.worker = worker
        worker.start()

    def stop_generation(self):
        """生成処理を安全に中断・停止する"""
        if self.worker and self.is_generating:
            self.worker.stop()
            self.btn_stop.setEnabled(False)

    def on_status_changed(self, status):
        self.current_status = status
        self.last_chunk_time = time.time()
        if status == "generating" and self.load_end_time is None:
            self.load_end_time = time.time()
        if status == "generating":
            self.load_fraction = None   # ロード完了
            self.update_load_button()
        self._live_dirty = True

    def on_notice(self, text: str):
        if self.notice_text and text not in self.notice_text:
            self.notice_text = f"{self.notice_text} / {text}"   # 複数の通知（文脈の切り詰め・思考の打ち切りなど）を並べる
        else:
            self.notice_text = text
        self._live_dirty = True

    def on_usage(self, used: int, n_ctx: int):
        self.usage_info = (used, n_ctx)
        self.update_status_label()

    def update_status_label(self, tok_s: Optional[float] = None):
        parts = []
        if self.usage_info:
            parts.append(f"📏 ctx ≈{self.usage_info[0]}/{self.usage_info[1]}")
        if tok_s:
            parts.append(f"🚀 ≈{tok_s:.1f} tok/s")
        self.lbl_status.setText(" | ".join(parts))

    def on_timer_tick(self):
        """描画のスロットリング（最大10回/秒）とタイムアウト検知"""
        if not self.is_generating:
            return
        now = time.time()
        if self.current_status not in ("loading", "retrieving", "timeout_warning") and now - self.last_chunk_time > 30:
            self.current_status = "timeout_warning"
            self._live_dirty = True
        if self.current_status in ("loading", "retrieving"):
            tick = int(now * 2)   # ロード経過時間は0.5秒ごとに更新
            if tick != self._last_loading_tick:
                self._last_loading_tick = tick
                self._live_dirty = True
        if self._live_dirty:
            self._live_dirty = False
            self.update_live_display()

    def on_ai_chunk(self, chunk):
        now = time.time()
        self.last_chunk_time = now
        if self.load_end_time is None:
            self.load_end_time = now
        if self.current_status in ("loading", "timeout_warning"):
            self.current_status = "generating"   # 遅延警告からの復帰
        self.current_ai_response += chunk
        self.chunk_count += 1

        thinking_text, _, is_thinking = parse_think_content(self.current_ai_response)
        if thinking_text is not None and not is_thinking and self.thinking_end_time is None:
            self.thinking_end_time = now
        self._live_dirty = True   # 描画はタイマー側でまとめて行う

    # ------------------------------------------------------------------ 生成終了処理
    def rollback_last_user(self, target_chat_id: str, cfg: Dict[str, Any]):
        """応答が得られなかった場合に末尾のユーザー発言を取り消し、入力欄へ戻す"""
        if self.current_chat_id == target_chat_id:
            history = self.chat_history
        else:
            history = self.chats_map.get(target_chat_id, {}).get("messages")
        if not history or history[-1].get("role") != "user":
            return

        backup = self.regen_backup
        if backup and backup[0] == target_chat_id:
            # 再生成の失敗・空応答: 取り除いた元の応答を復元する（ユーザー発言は取り消さない）
            history.extend(backup[1])
            self.persist_chat(target_chat_id, cfg.get("model", ""), history, cfg)
            return

        msg = history.pop()
        if history:
            self.persist_chat(target_chat_id, cfg.get("model", ""), history, cfg)
        else:
            storage.delete_chat(target_chat_id, delete_images=False)

        if self.current_chat_id == target_chat_id and not self.input_box.toPlainText().strip():
            self.input_box.setPlainText(msg.get("content", ""))
            self.pending_images = list(msg.get("images") or [])
            self.pending_files = [dict(f) for f in msg.get("files") or []]
            self.update_attach_button()

    def finalize_generation(self, target_chat_id: Optional[str]):
        answered = bool(getattr(self, "_fx_answered", False))
        self._fx_answered = False
        self._fx_key = None
        self.regen_backup = None
        self.is_generating = False
        self.generating_chat_id = None
        self.timer.stop()
        self._live_dirty = False
        self.load_fraction = None
        self.btn_stop.setEnabled(True)
        self.update_input_state()
        self.refresh_history_list()
        if self.current_chat_id == target_chat_id:
            self.render_html_history(self.chat_history, force_bottom=True)
        if answered:
            future_fx.finish(self)      # 近未来テーマ: 回答の演出（他のテーマでは何もしない）
        else:
            future_fx.set_task("")
        if self._rag_pending:      # 「生成の完了を待って」依頼されたインデックス作成を始める
            job, then = self._rag_pending
            self._rag_pending = None
            QTimer.singleShot(0, lambda: self.start_rag_job(job, then))

    def on_ai_error(self, error_message: str):
        target = self.generating_chat_id
        cfg = dict(self.gen_config)
        try:
            if target:
                self.rollback_last_user(target, cfg)
        finally:
            self.finalize_generation(target)

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle("エラーが発生しました")
        msg_box.setText("AIの実行中にエラーが発生しました。")
        msg_box.setInformativeText(error_message)
        msg_box.exec()

    def on_ai_finished(self, full_response: str):
        target = self.generating_chat_id
        cfg = dict(self.gen_config)
        try:
            if target is None:
                return
            end_time = time.time()
            if self.load_end_time is None:
                self.load_end_time = end_time
            load_dur = self.load_end_time - self.start_time
            gen_dur = max(0.0, end_time - self.load_end_time)

            # 空応答（ロード中の停止など）は履歴に残さず、発言を入力欄へ戻す
            if not full_response.strip():
                self.rollback_last_user(target, cfg)
                return

            thinking_text, _, _ = parse_think_content(full_response)
            was_cancelled = self.worker.is_cancelled() if self.worker else False

            msg_meta: Dict[str, Any] = {
                "role": "assistant",
                "content": full_response,
                "load_dur": round(load_dur, 1),
                "gen_dur": round(gen_dur, 1),
            }
            if gen_dur > 0.5 and self.chunk_count:
                msg_meta["tok_s"] = round(self.chunk_count / gen_dur, 1)
            if thinking_text is not None:
                if self.thinking_end_time is not None:
                    think_dur = self.thinking_end_time - self.load_end_time
                else:
                    think_dur = gen_dur
                msg_meta["think_dur"] = round(max(0.0, think_dur), 1)
                msg_meta["ans_dur"] = round(max(0.0, gen_dur - msg_meta["think_dur"]), 1)
            if self.current_rag:
                msg_meta["rag"] = self.current_rag   # 参照した資料（履歴にも保存し、後から確認できる）
            if was_cancelled:
                msg_meta["stopped"] = True

            if self.current_chat_id == target:
                self.chat_history.append(msg_meta)
                target_history = self.chat_history
            else:
                target_history = self.chats_map.get(target, {}).get("messages")
                if target_history is None:
                    logger.warning("生成対象のチャットが見つかりません: %s", target)
                    return
                target_history.append(msg_meta)

            # 保存には「生成開始時」の設定スナップショットを使う（生成中にUIを操作しても混ざらない）
            self.persist_chat(target, cfg.get("model", ""), target_history, cfg)
            self._fx_answered = True   # 近未来テーマ: 回答の演出用
        except Exception:  # pylint: disable=broad-exception-caught
            # finally でUI状態を必ず復元するため、ここでは落とさずログ出力にとどめる
            logger.exception("on_ai_finished 内でエラーが発生しました")
        finally:
            self.finalize_generation(target)

    # ------------------------------------------------------------------ 描画
    def update_live_display(self):
        if self.current_chat_id != self.generating_chat_id:
            return

        now = time.time()
        tok_s = None
        if self.current_status == "loading" and self.load_end_time is None:
            pct = f" {int(self.load_fraction * 100)}%" if self.load_fraction is not None else ""
            time_info = f"⚙ モデルロード中...{pct} {now - self.start_time:.1f}s"
        elif self.current_status == "retrieving":
            time_info = f"🔎 資料を検索中... {now - self.start_time:.1f}s"
        elif self.current_status == "timeout_warning":
            time_info = "⚠️ 応答が遅延しています (処理が重い可能性があります)"
        else:
            if self.load_end_time is None:
                self.load_end_time = now
            load_dur = self.load_end_time - self.start_time
            gen_elapsed = now - self.load_end_time
            if gen_elapsed > 1.0 and self.chunk_count:
                tok_s = self.chunk_count / gen_elapsed

            thinking_text, _, is_thinking = parse_think_content(self.current_ai_response)
            current_model_path = self.model_selector.currentData() or ""

            if thinking_text is not None:
                if is_thinking:
                    time_info = f"⚙️ {load_dur:.1f}s | 🧠 思考中 {gen_elapsed:.1f}s"
                else:
                    if self.thinking_end_time is None:
                        self.thinking_end_time = now
                    think_dur = self.thinking_end_time - self.load_end_time
                    ans_dur = now - self.thinking_end_time
                    time_info = f"⚙️ {load_dur:.1f}s | 🧠 思考 {think_dur:.1f}s | ⏱ 回答 {ans_dur:.1f}s"
            elif is_reasoning_model(current_model_path) and not self.current_ai_response:
                time_info = f"⚙ {load_dur:.1f}s | 🧠 思考中 {gen_elapsed:.1f}s"
            else:
                time_info = f"⚙️ {load_dur:.1f}s | ⏱️ 回答中 {gen_elapsed:.1f}s"

        if tok_s:
            time_info += f" | 🚀 ≈{tok_s:.1f} tok/s"
        if self.notice_text:
            time_info += f" | ℹ {self.notice_text}"
        self.update_status_label(tok_s)

        display_history = list(self.chat_history)
        display_history.append({
            "role": "assistant",
            "content": self.current_ai_response,
            "live_time_info": time_info,
            "is_timeout": (self.current_status == "timeout_warning"),
            "rag": self.current_rag,
        })
        self.render_html_history(display_history)
        if theme_manager.is_future():   # 近未来テーマ: 生成の段階に応じて入力欄・思考欄の枠線を光らせる
            _, _, thinking_now = parse_think_content(self.current_ai_response)
            fx_key = (self.current_status, thinking_now)
            if fx_key != getattr(self, "_fx_key", None):
                self._fx_key = fx_key
                future_fx.stage(*fx_key)
            future_fx.live(self)

    def render_html_history(self, history, force_bottom: bool = False):
        """チャット履歴を ChatView へ渡して描画する（完了済みメッセージの表示データはキャッシュ）。

        スクロール位置が最下部付近のときだけ自動で追従する（生成中に過去ログを読めるように）。
        """
        editable = not self.is_generating
        specs = []
        for i, msg in enumerate(history):
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                file_chips = tuple(
                    (str(f.get("name", "")), len(str(f.get("text", ""))), bool(f.get("truncated")))
                    for f in msg.get("files") or []
                )
                specs.append(cached_user_spec(i, content, tuple(msg.get("images") or ()), editable, file_chips))
            elif role == "assistant":
                if "live_time_info" in msg:
                    refs_mode, refs = refs_tuple(msg.get("rag"))
                    specs.append(build_assistant_spec(
                        i, content, msg["live_time_info"], bool(msg.get("is_timeout")), False, True,
                        i in self.think_expanded, refs_mode, refs, i in self.refs_expanded,
                    ))
                else:
                    label, is_stopped = build_time_label(msg)
                    refs_mode, refs = refs_tuple(msg.get("rag"))
                    specs.append(cached_assistant_spec(i, content, label, is_stopped, i in self.think_expanded,
                                                       refs_mode, refs, i in self.refs_expanded))
        self.chat_display.set_messages(specs, force_bottom)

    # ------------------------------------------------------------------ 終了処理
    def closeEvent(self, event):  # pylint: disable=invalid-name
        """生成中スレッドを止めてからモデルを解放する（強制終了によるクラッシュ・VRAM残留を防ぐ）"""
        if self._panel_save_timer.isActive():
            self.flush_panel_chat()
        if self._defaults_save_timer.isActive():
            self.flush_settings()
        if self._dirty_projects:
            self.flush_project()
        running = list(self.workers)
        for w in running:
            w.stop()
        for w in running:
            if not w.wait(20000):
                logger.warning("推論スレッドが時間内に終了しなかったため強制終了します")
                w.terminate()
                w.wait(2000)
        if not any(w.isRunning() for w in running):
            llm_engine.unload_current_model()
        super().closeEvent(event)