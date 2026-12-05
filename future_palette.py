"""近未来テーマの配色変換・絵文字除去（GUI 非依存の純関数）

- ダーク基準の色（#rrggbb）を、星雲の上に載る「半透明ガラス」の色へ置き換える（QSS では rgba、HTML / QColor では不透明の近似色）
- QSS の角丸（border-radius）をすべて 0 にする（完全な長方形）
- 絵文字を取り除く（単独アイコンのボタンは、代わりの記号・1 文字に置き換える）
"""
import re
from typing import Dict, Tuple

ACC = (25, 180, 255)       # ネオンブルー
_T: Dict[str, Tuple[str, str]] = {}


def _s(key: str, rgb: Tuple[int, int, int], a: float) -> None:
    _T[key] = (f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{a})", "#%02x%02x%02x" % rgb)


def _c(key: str, solid: str) -> None:
    _T[key] = (solid, solid)


_T["#1c1d22"] = ("rgba(0,0,0,0)", "#050914")
NEON7 = [(25, 180, 255), (0, 235, 235), (61, 255, 176), (255, 230, 60), (255, 150, 40), (255, 70, 200), (160, 110, 255)]
NEON_SECTION = {"blog": NEON7[0], "code": NEON7[1], "simple": NEON7[5], "talk": NEON7[6]}
_GLASS = ("qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 rgba(160,220,255,0.20),stop:0.5 rgba(70,150,255,0.07),stop:1 rgba(20,70,170,0.15))")
_GLASS_HOVER = ("qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 rgba(160,225,255,0.34),stop:0.5 rgba(70,160,255,0.16),stop:1 rgba(25,90,200,0.28))")            # 画面の地: 透明（背後の星雲を見せる）
for k, rgb, a in [("#121317", (4, 8, 18), .40), ("#25262d", (8, 16, 32), .60), ("#212228", (6, 12, 26), .78),
                  ("#08080b", (2, 6, 14), .84), ("#101117", (10, 22, 40), .86), ("#0e0f12", (2, 6, 14), .82),
                  ("#17181d", (7, 14, 28), .70), ("#14151a", (3, 8, 18), .84), ("#1f2026", (10, 18, 34), .66),
                  ("#1d1e23", (10, 18, 34), .70), ("#0a0b0d", (2, 5, 12), .84), ("#16181d", (8, 16, 30), .70),
                  ("#1a1b21", (8, 14, 28), .70), ("#2a2b33", (6, 12, 26), .96)]:
    _s(k, rgb, a)
for k, a in [("#2d2f38", .16), ("#262830", .12), ("#23242c", .12), ("#23252e", .12), ("#1b1c23", .14), ("#2c2e39", .22),
             ("#202127", .24), ("#383a45", .22), ("#262a5e", .20), ("#20245a", .24), ("#2c3282", .32), ("#343a78", .38),
             ("#3d44ad", .85)]:
    _s(k, ACC, a)
_s("#3e2328", (255, 77, 106), .18); _s("#2d2a1a", (255, 194, 46), .12); _s("#12261a", (61, 255, 176), .12)
for k, a in [("#363842", .20), ("#24262d", .12), ("#30323c", .18), ("#2a2c35", .16), ("#1c1d24", .14), ("#2c2e38", .22),
             ("#272932", .14), ("#32343d", .18), ("#2f313a", .18), ("#1f2128", .12), ("#3a3a44", .22), ("#3d404c", .26),
             ("#3a3c47", .28), ("#3a3d49", .30), ("#4b4e5e", .42), ("#4a4d5c", .40), ("#5a5d6e", .50)]:
    _s(k, (110, 200, 255), round(min(.8, a * 1.5), 2))
_s("#dcdfe8", (200, 235, 255), .6)
for k, v in {"#e3e4e9": "#eef8ff", "#f0f0f4": "#f6fcff", "#f2f3f7": "#f6fcff", "#e8e8ee": "#eef8ff", "#d7d9e0": "#e2f1fb",
             "#c4c6d0": "#d3e6f5", "#c4c4cc": "#d3e6f5", "#b3b5c0": "#c6dbec", "#b9bbc6": "#c0d6e8", "#9a9ca8": "#a9c0d6",
             "#80828f": "#93abc2", "#7d819c": "#8fa8c0", "#7d8090": "#8fa8c0", "#6b6e80": "#7f98b0", "#6c7086": "#7f98b0",
             "#5a5c68": "#6b8299", "#b4b4be": "#a9c0d6",
             "#5b63f0": "#19b4ff", "#4b52d8": "#0f93e0", "#6870ff": "#3cc8ff", "#7d84ff": "#6fd6ff", "#7c84ff": "#5fd0ff",
             "#5a7bff": "#19a8ff", "#3d4fe6": "#0b86d4", "#9aa0ff": "#6fd6ff", "#4a52d6": "#2fb8ff",
             "#e5484d": "#ff4d6a", "#cf3d42": "#e0334f", "#ed4245": "#ff5a70",
             "#ff7b80": "#ff6b7c", "#4ade80": "#3dffb0", "#e8b84a": "#ffc22e", "#ffcc00": "#ffc22e", "#8bd5ca": "#4de8e0",
             "#a6da95": "#5ff0b0", "#c6a0f6": "#8fb8ff", "#fab387": "#ffd27a", "#8aadf4": "#5fd4ff", "#f5a97f": "#ffb066",
             "#7aa2ff": "#5fd4ff"}.items():
    _c(k, v)

_HEX = re.compile(r"#[0-9a-fA-F]{6}\b")
_RADIUS = re.compile(r"(border(?:-(?:top|bottom)-(?:left|right))?-radius)\s*:\s*[^;}\"']+")
_OPAQUE_DIALOG = {"#1c1d22": "#070c18", "#121317": "#0a1020"}


def solid(color: str) -> str:
    """QColor 用の単独の色"""
    v = _T.get(str(color).lower())
    return v[1] if v else color


def convert(text: str) -> str:
    if not isinstance(text, str) or ("#" not in text and "radius" not in text):
        return text
    markup = text.lstrip().startswith("<") or 'style="' in text
    dialog = any(k in text for k in ("QDialog", "QMessageBox", "QMenu", "QAbstractItemView"))

    def one(m: "re.Match") -> str:
        c = m.group(0).lower()
        if dialog and c in _OPAQUE_DIALOG:
            return _OPAQUE_DIALOG[c]
        if not markup and c == "#25262d":
            return _GLASS
        if not markup and c == "#2d2f38":
            return _GLASS_HOVER
        v = _T.get(c)
        return m.group(0) if v is None else (v[1] if markup else v[0])
    out = _HEX.sub(one, text)
    return out if markup else _RADIUS.sub(r"\1: 0px", out)


_EMO = re.compile("[\U0001F000-\U0001FAFF\u2600-\u262f\u2631-\u2712\u2716-\u27bf\u2b00-\u2bff\u231a\u231b\u23e9-\u23ff\ufe0f\u200d]")
_LONE = {"➤": "▶", "🛑": "■", "🗑": "✕", "⚙": "", "📝": "記", "💻": "コ", "✅": "T", "📅": "暦", "💰": "収", "💬": "対",
         "🗣": "話", "📄": "文"}


def emoji_out(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    out = _EMO.sub("", text)
    out = re.sub(r"^[ \u3000]+", "", out) if out != text else out
    if not out.strip() and text.strip():
        return _LONE.get(text.strip()[0], "■")
    return out
