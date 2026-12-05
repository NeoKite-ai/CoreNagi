"""近未来テーマ: 星雲の背景・枠線のネオン演出・絵文字除去（GUI 部品のみ。他のテーマでは何もしない）

- NebulaBackground : 窓の最背面に、手続き生成した星雲を描く（画像ファイル不要）。上の面は半透明のガラス色
- NeonFrame        : 対象の部品の上に重ねる、枠線だけの演出（マウス操作は通す）。タスク別の動きを持つ
- タップ時: 押したボタンの枠線を、光が超高速で 1 周する
"""
import math
import random
import time
from typing import List, Optional

from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QPointF, QPropertyAnimation, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QGraphicsOpacityEffect, QLabel, QLineEdit, QListWidget,
                             QPushButton, QTreeWidget, QTreeWidgetItemIterator, QWidget)

import future_palette
import theme_manager

ORIG_ROLE = 0x100 + 99
NEON7 = future_palette.NEON7
COLORS = {"think": (25, 180, 255), "read": (61, 255, 176), "write": (150, 255, 110), "run": (225, 250, 255),
          "ask": (255, 194, 46), "answer": (25, 180, 255)}
_frames: List["NeonFrame"] = []


# ---------------------------------------------------------------------------
# 星雲
# ---------------------------------------------------------------------------
def _up(a, W, H):
    import numpy as np
    h, w = a.shape
    ys, xs = np.linspace(0, h - 1, H), np.linspace(0, w - 1, W)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def _fbm(rng, W, H):
    import numpy as np
    out, tot = np.zeros((H, W)), 0.0
    for cw, ch, amp in ((3, 2, 1.0), (6, 4, .55), (12, 7, .3), (24, 14, .17), (48, 27, .09)):
        out += amp * _up(rng.random((ch, cw)), W, H)
        tot += amp
    return out / tot


def make_nebula() -> QPixmap:
    """青い星雲の雲（参考画像に近い、芯が明るく縁が鋭い形）+ 漂う破片 + 薄い格子線。文字は半透明パネルの上に載るので、背景は鮮やかでよい"""
    import numpy as np
    W, H = 256, 144
    rng = np.random.default_rng(23)
    f, g, lane = _fbm(rng, W, H), _fbm(rng, W, H), _fbm(rng, W, H)
    yy, xx = np.mgrid[0:H, 0:W]
    u, v = xx / W, yy / H
    mask = np.exp(-(((u - .62) / .30) ** 2 + ((v - .52) / .42) ** 2)) + .75 * np.exp(-(((u - .18) / .22) ** 2 + ((v - .80) / .25) ** 2)) + .6 * np.exp(-(((u - .05) / .12) ** 2 + ((v - .35) / .3) ** 2))
    d = np.clip((f - .36) * 2.9, 0, 1) ** 1.15 * (.25 + 1.1 * np.clip(mask, 0, 1.2))
    d *= 1 - .5 * np.clip((lane - .52) * 3, 0, 1)
    d = np.clip(d, 0, 1)[..., None]
    deep, mid, hi = np.array([14, 40, 150]), np.array([40, 125, 255]), np.array([185, 225, 255])
    t = d
    col = np.where(t < .55, deep + (mid - deep) * (t / .55), mid + (hi - mid) * ((t - .55) / .45))
    vio = np.clip((.38 - g) * 3, 0, 1)[..., None] * .55
    col = col * (1 - vio) + np.array([120, 70, 220]) * vio
    rgb = np.clip(np.array([2, 5, 14]) + col * np.clip(t * 1.25, 0, 1) * (.55 + .45 * (1 - np.abs(v - .5)))[..., None], 0, 255).astype(np.uint8)
    img = QImage(rgb.tobytes(), W, H, 3 * W, QImage.Format.Format_RGB888).copy()
    img = img.scaled(1600, 900, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    r = random.Random(5)
    for i in range(14):                                   # 薄い格子線（ゆるい曲線）
        y0 = 40 + i * 62
        p.setPen(QPen(QColor(150, 200, 255, 22), 1))
        p.drawLine(QPointF(0, y0), QPointF(1600, y0 + 18 * math.sin(i)))
    for _ in range(460):
        x, y, k = r.random() * 1600, r.random() * 900, r.random()
        p.setPen(QPen(QColor(210, 235, 255, int(50 + 170 * k)), 1))
        p.drawPoint(QPointF(x, y))
        if k > .96:
            p.setPen(QPen(QColor(160, 225, 255, 110), 1))
            p.drawLine(QPointF(x - 3, y), QPointF(x + 3, y))
            p.drawLine(QPointF(x, y - 3), QPointF(x, y + 3))
    for _ in range(46):                                   # 漂う破片
        x, y, s = r.random() * 1600, r.random() * 900, 2 + r.random() * 6
        a = r.random() * 6.28
        pts = [QPointF(x + s * math.cos(a + k * 1.7), y + s * math.sin(a + k * 1.7) * .8) for k in range(4)]
        p.setBrush(QColor(225, 240, 255, int(60 + 120 * r.random())))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(*pts)
    p.end()
    return QPixmap.fromImage(img)


class NebulaBackground(QWidget):
    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._pix: Optional[QPixmap] = None
        window.installEventFilter(self)
        self.setGeometry(window.rect())
        self.lower()

    def eventFilter(self, obj, event):  # pylint: disable=invalid-name
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setGeometry(obj.rect())
            self.lower()
        return False

    def paintEvent(self, _e):  # pylint: disable=invalid-name
        if self._pix is None:
            self._pix = make_nebula()
        p = QPainter(self)
        w, h = self.width(), self.height()
        pw, ph = self._pix.width(), self._pix.height()
        s = min(pw / max(1, w), ph / max(1, h))
        sw, sh = w * s, h * s
        p.drawPixmap(QRectF(0, 0, w, h), self._pix, QRectF((pw - sw) / 2, (ph - sh) / 2, sw, sh))
        p.fillRect(self.rect(), QColor(2, 6, 16, 105))        # 文字の視認性のための、薄い黒のオーバーレイ


# ---------------------------------------------------------------------------
# 枠線のネオン演出（7 色のネオン）
# ---------------------------------------------------------------------------
def neon_at(x: float):
    n = len(NEON7)
    f = math.floor(x)
    t = x - f
    a, b = NEON7[int(f) % n], NEON7[(int(f) + 1) % n]
    return tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


_slots: dict = {}
_all: List["NeonFrame"] = []


def _live_list(name=None):
    """消えた部品（作り直された吹き出しなど）の演出を、一覧から外して返す"""
    lst = _all if name is None else _slots.setdefault(name, [])
    lst[:] = [f for f in lst if not sip.isdeleted(f)]
    return lst


class NeonFrame(QWidget):
    """対象の部品の上に重ねる、枠線だけの演出（マウス操作は通す）。margin > 0 なら、対象の外側へ光がはみ出せる"""

    def __init__(self, target: QWidget, margin: int = 0, rect_fn=None, ambient: bool = False):
        host = target.parentWidget() if (margin and target.parentWidget() is not None) else target
        super().__init__(host)
        self.target, self.rect_fn, self.ambient = target, rect_fn, ambient
        self.margin = margin if host is not target else 0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.task, self._temp, self._temp_until = "", "", 0.0
        self._burst: Optional[float] = None
        self._flash: Optional[float] = None
        self._flash_rgb = (150, 240, 255)
        self._seed = int(random.random() * 1000)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        target.installEventFilter(self)
        _all.append(self)
        self._sync()

    def eventFilter(self, obj, event):  # pylint: disable=invalid-name
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.Hide):
            self._sync()
        return False

    def _sync(self):
        t, m = self.target, self.margin
        self.setGeometry(t.geometry().adjusted(-m, -m, m, m) if m else t.rect())
        self.setVisible(t.isVisible())
        self.raise_()
        self.wake()

    def wake(self):
        if theme_manager.is_future() and self.isVisible() and (self.ambient or self.task or self._temp) and not self._timer.isActive():
            self._timer.start()

    def _kick(self):
        if theme_manager.is_future():
            if not self._timer.isActive():
                self._timer.start()
            self.update()

    def set_task(self, name: str):
        self.task = name
        self._kick()

    def pulse(self, name: str, secs: float):
        self._temp, self._temp_until = name, time.monotonic() + secs
        self._kick()

    def burst(self):
        self._burst = time.monotonic()
        self._kick()

    def flash(self):
        self._flash, self._flash_rgb = time.monotonic(), neon_at(random.random() * len(NEON7))
        self._kick()

    # --- 描画 ---
    def _rect(self) -> Optional[QRectF]:
        if self.rect_fn is not None:
            r = self.rect_fn()
            return None if r is None else QRectF(r).adjusted(.5, .5, -.5, -.5)
        m = self.margin
        return QRectF(m, m, self.width() - 2 * m, self.height() - 2 * m).adjusted(.5, .5, -.5, -.5)

    @staticmethod
    def _pos(r: QRectF, s: float) -> QPointF:
        w, h = r.width(), r.height()
        s %= 2 * (w + h)
        if s < w:
            return QPointF(r.left() + s, r.top())
        if s < w + h:
            return QPointF(r.right(), r.top() + s - w)
        if s < 2 * w + h:
            return QPointF(r.right() - (s - w - h), r.bottom())
        return QPointF(r.left(), r.bottom() - (s - 2 * w - h))

    @staticmethod
    def _pen(rgb, a, w) -> QPen:
        pen = QPen(QColor(rgb[0], rgb[1], rgb[2], int(255 * max(0.0, min(1.0, a)))), w)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        return pen

    def _ring(self, p, r, rgb, a, w=1.4, glow=True):
        if glow:
            for gw, ga in ((9, .06), (5.5, .11), (3, .2)):
                p.setPen(self._pen(rgb, a * ga * 2, gw))
                p.drawRect(r)
        p.setPen(self._pen(rgb, a, w))
        p.drawRect(r)

    def _seg(self, p, r, s0, length, rgb, a, w=1.2):
        n = max(2, int(length / 6))
        for i in range(n):
            p.setPen(self._pen(rgb, a, w))
            p.drawLine(self._pos(r, s0 + length * i / n), self._pos(r, s0 + length * (i + 1) / n))

    def _comet(self, p, r, head, length, rgb, alpha, w=1.6):
        n = max(4, int(length / 4))
        step = length / n
        for gw, ga in ((w * 3.4, .2), (w, 1.0)):
            for i in range(n):
                a = alpha * ga * ((i + 1) / n) ** 1.4
                if a > .01:
                    p.setPen(self._pen(rgb, a, gw))
                    p.drawLine(self._pos(r, head - length + i * step), self._pos(r, head - length + (i + 1) * step))

    def paintEvent(self, _e):  # pylint: disable=invalid-name
        if not theme_manager.is_future():
            self._timer.stop()
            return
        r = self._rect()
        if r is None or r.width() < 6 or r.height() < 6:
            return
        now = time.monotonic()
        if self._temp and now > self._temp_until:
            self._temp = ""
        task = self._temp or self.task
        m, L = self.margin, 2 * (r.width() + r.height())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if task == "think":                                     # オーロラ: 7 色が枠線を流れ、生き物のように脈打つ
            n = max(24, min(160, int(L / 6)))
            for i in range(n):
                s = i * L / n
                col = neon_at(now * .4 + i / n * 3.5)
                a = .30 + .55 * (.5 + .5 * math.sin(now * 2.6 + i / n * 14))
                for gw, ga in ((6, .22), (2, 1.0)):
                    p.setPen(self._pen(col, a * ga, gw))
                    p.drawLine(self._pos(r, s), self._pos(r, s + L / n + 1))
        elif task in ("read", "write"):                         # データビットが、外→内（読み込み）/ 内→外（書き込み）へ流れる
            rgb = (61, 255, 176) if task == "read" else (190, 255, 90)
            self._ring(p, r, rgb, .35, 1.2)
            reach = max(m * .9, 4)
            for k in range(26):
                ph = (now * 1.5 + k * .173) % 1
                off = (-reach + ph * (reach + 6)) if task == "read" else (6 - ph * (reach + 6))
                rr = r.adjusted(off, off, -off, -off)
                if rr.width() < 6 or rr.height() < 6:
                    continue
                ln = 4 + (k % 3) * 6
                self._comet(p, rr, now * 260 * (1 if k % 2 else -1) + k * L / 26 + ln, ln, rgb, math.sin(math.pi * ph), 1.5)
        elif task == "run":                                     # コンソールのタイピングのような、不規則な走査
            self._ring(p, r, (120, 225, 255), .35, 1.0)
            rnd = random.Random(int(now * 30) + self._seed)
            for _ in range(9):
                self._seg(p, r, rnd.random() * L, rnd.choice((6, 14, 36, 70)), rnd.choice(((235, 252, 255), (90, 230, 255))), .4 + .6 * rnd.random(), 1.4)
            y = r.top() + ((now * .9) % 1) * r.height()
            p.setPen(self._pen((150, 240, 255), .22, 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        elif task == "ask":                                     # ホログラムの警告: 質問の枠線と角のブラケットが点滅
            a = .3 + .7 * (.5 + .5 * math.sin(now * 3.6))
            col = (255, 194, 46)
            self._ring(p, r, col, a * .8, 1.4)
            c = min(24.0, r.width() / 3, r.height() / 3)
            p.setPen(self._pen(col, a, 2.6))
            for cx, cy, dx, dy in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1), (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
                p.drawLine(QPointF(cx, cy), QPointF(cx + dx * c, cy))
                p.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * c))
        elif self.ambient:                                      # 待機: 7 色の光が、ゆっくり枠を周回する
            self._ring(p, r, neon_at(now * .12), .16 + .16 * (.5 + .5 * math.sin(now * 1.3)), 1.2)   # 待機: 枠全体が、ゆっくり呼吸するように発光
        if self._burst is not None:                             # 回答: 光が拡散し、火花が散る
            e = (now - self._burst) / .85
            if e >= 1:
                self._burst = None
            else:
                for i in range(3):                              # 光は外へ飛ばさず、枠の内側へ収まる
                    ee = min(1.0, e + i * .1)
                    d = 5 * ee * (i + 1)
                    p.setPen(self._pen(neon_at(i * 2 + e * 3), (1 - ee) * .9, 2.2))
                    p.drawRect(r.adjusted(d, d, -d, -d))
                n = max(24, min(120, int(L / 5)))
                for i in range(n):
                    p.setPen(self._pen(neon_at(i / n * 3 + e * 2), (1 - e) * .95, 2.4))
                    p.drawLine(self._pos(r, i * L / n), self._pos(r, i * L / n + L / n + 1))
        if self._flash is not None:                             # タップ: 光が超高速で 1 周
            e = (now - self._flash) / .28
            if e >= 1:
                self._flash = None
            else:
                self._comet(p, r, e * L, L * .32, self._flash_rgb, 1.0, 2.2)
        p.end()
        if not (task or self.ambient or self._burst is not None or self._flash is not None):
            self._timer.stop()


def attach(widget: QWidget, slot: str, margin: int = 0, ambient: bool = False, rect_fn=None) -> NeonFrame:
    f = NeonFrame(widget, margin, rect_fn, ambient)
    _slots.setdefault(slot, []).append(f)
    return f


def set_task(name: str, slot: str = "input"):
    if not theme_manager.is_future():
        return
    if name == "think":                                   # 新しい生成の始まり: 前の質問の演出を消す
        for f in _live_list("ask"):
            f.set_task("")
    for f in _live_list(slot):
        f.set_task(name)


def pulse(name: str, secs: float = 1.3, slot: str = "input"):
    if theme_manager.is_future():
        for f in _live_list(slot):
            f.pulse(name, secs)


def _last_row(window):
    for row in reversed(getattr(window.chat_display, "_rows", [])):
        if getattr(row, "role", "") == "assistant":
            return row
    return None


def _frame_of(box: QWidget, slot: str) -> NeonFrame:
    fr = box.__dict__.get("_aix_fx")
    if fr is None or sip.isdeleted(fr):
        fr = box._aix_fx = attach(box, slot)
    return fr


# 生成の段階 → 入力欄の枠線の演出（read: モデル・資料の読み込み / think: 思考 / write: 回答の生成）
_STAGE = {"loading": "read", "retrieving": "read", "generating": "write", "timeout_warning": "ask"}


def stage(status: str, thinking: bool = False):
    """生成の状態が変わったとき: 入力欄の枠線を、その段階の演出にする"""
    if not theme_manager.is_future():
        return
    set_task("think" if (status == "generating" and thinking) else _STAGE.get(status, ""))


def live(window):
    """生成中: 思考欄（思考プロセスの枠）の枠線を、7 色のオーロラで光らせる"""
    if not theme_manager.is_future():
        return
    row = _last_row(window)
    if row is not None and row.think.isVisible():
        fr = _frame_of(row.think, "think")
        if fr.task != "think":
            fr.set_task("think")


def _answer_burst(window):
    row = _last_row(window)
    if row is not None:
        _frame_of(row.bubble, "answer").burst()


def finish(window):
    """生成の終わり: 入力欄・思考欄の光を消し、回答の吹き出しで「回答」の演出"""
    if not theme_manager.is_future():
        return
    set_task("")
    for f in _live_list("think"):
        f.set_task("")
    QTimer.singleShot(150, lambda: _answer_burst(window))


class TapFilter(QObject):
    def eventFilter(self, obj, event):  # pylint: disable=invalid-name
        if event.type() == QEvent.Type.Show and theme_manager.is_future() and isinstance(obj, (QAbstractButton, QLabel)) \
                and not obj.__dict__.get("_aix_keep") and not hasattr(obj, "fullText"):
            t = obj.text()                      # 後から作られた部品の絵文字も、表示される時に取り除く
            if future_palette.emoji_out(t) != t:
                obj._aix_orig_text = t
                obj.setText(t)
        if (event.type() == QEvent.Type.MouseButtonRelease and isinstance(obj, QPushButton) and obj.isEnabled()
                and theme_manager.is_future() and obj.rect().contains(event.position().toPoint())):
            fr = obj.__dict__.get("_aix_fx")
            if fr is None:
                fr = obj._aix_fx = NeonFrame(obj)
            fr.flash()
        return False


# ---------------------------------------------------------------------------
# 画面が切り替わるとき: 一気に出さず、ふわっと現れる
# ---------------------------------------------------------------------------
def _fade_in(w: QWidget):
    old = w.__dict__.get("_aix_anim")
    if old is not None:
        old.stop()
    eff = QGraphicsOpacityEffect(w)
    eff.setOpacity(0.0)
    w.setGraphicsEffect(eff)
    anim = QPropertyAnimation(eff, b"opacity", w)
    anim.setDuration(480)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.finished.connect(lambda: w.setGraphicsEffect(None))
    w._aix_anim = anim
    anim.start()


def enter(window: QWidget):
    """画面切替: 中央と右の画面を、ひとつの塊として同時にふわっと現す（走査線などの別の動きは付けない）"""
    if theme_manager.is_future() and window.isVisible():
        _fade_in(window.stack.currentWidget())


def sanitize_tree(tree: QTreeWidget):
    it = QTreeWidgetItemIterator(tree)
    while it.value():
        item = it.value()
        orig = item.data(0, ORIG_ROLE) or item.text(0)
        item.setData(0, ORIG_ROLE, orig)
        item.setText(0, theme_manager.text(orig))
        it += 1


def sweep_list(lw: QListWidget):
    """一覧に後から追加された項目の絵文字を取り除く（元の文字は保持する）"""
    if not theme_manager.is_future():
        return
    for i in range(lw.count()):
        it = lw.item(i)
        orig = it.data(ORIG_ROLE) or it.text()
        it.setData(ORIG_ROLE, orig)
        it.setText(theme_manager.text(orig))


def sweep():
    for w in QApplication.allWidgets():
        d = getattr(w, "__dict__", {})
        if isinstance(w, QAbstractButton):
            orig = d.get("_aix_orig_text", w.text())
            w._aix_orig_text = orig
            w.setText(orig)
        elif isinstance(w, QLabel) and not d.get("_aix_keep"):
            if hasattr(w, "fullText"):
                orig = d.get("_aix_full", w.fullText())
                w._aix_full = orig
                w.setText(theme_manager.text(orig))
            else:
                orig = d.get("_aix_orig_text", w.text())
                w._aix_orig_text = orig
                w.setText(orig)
        elif isinstance(w, QLineEdit):
            orig = d.get("_aix_ph", w.placeholderText())
            w._aix_ph = orig
            w.setPlaceholderText(theme_manager.text(orig))
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                orig = w.itemData(i, ORIG_ROLE) or w.itemText(i)
                w.setItemData(i, orig, ORIG_ROLE)
                w.setItemText(i, theme_manager.text(orig))
        elif isinstance(w, QListWidget):
            for i in range(w.count()):
                it = w.item(i)
                orig = it.data(ORIG_ROLE) or it.text()
                it.setData(ORIG_ROLE, orig)
                it.setText(theme_manager.text(orig))
        elif isinstance(w, QTreeWidget):
            sanitize_tree(w)


def install(window: QWidget):
    """メインウィンドウの作成直後に 1 回だけ呼ぶ"""
    if window.__dict__.get("_aix_future") is None:
        window._aix_future = NebulaBackground(window)
        attach(window.input_container, "input", ambient=True)
        attach(window.project_home.input_frame, "input", ambient=True)
        app = QApplication.instance()
        app._aix_tap = TapFilter(app)
        app.installEventFilter(app._aix_tap)
    refresh(window)


def refresh(window: QWidget):
    on = theme_manager.is_future()
    window._aix_future.setVisible(on)
    if on:
        window._aix_future.lower()
    for f in _live_list():
        if on:
            f.wake()
        else:
            f.task, f._temp = "", ""
            f._timer.stop()
    sweep()
