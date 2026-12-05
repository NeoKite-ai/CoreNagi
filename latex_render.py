"""LaTeX 数式 → Unicode テキスト変換（GUI 非依存の純関数）

Qt の QTextBrowser は MathJax / KaTeX を使えないため、よく使われる LaTeX 記法を
Unicode の記号（α, ∑, √, x², a₁ など）へ変換して読みやすく表示する。

- 対応: ギリシャ文字 / 演算子 / 矢印 / 関係記号 / \\frac / \\sqrt / 上付き・下付き /
        \\text 系 / \\mathbb / 行列・cases・aligned 環境 など
- 非対応（線形のテキストへ落とす）: 入れ子の複雑な分数の積み上げ表示、大型の括弧、図
- 変換できない命令は命令名だけを残す（例: \\foo → foo）。例外は投げない
"""
import re
from typing import Dict, List, Tuple

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ",
    "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "ϕ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

_SYMBOLS = {
    # 演算子
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "ast": "∗", "star": "⋆",
    "circ": "∘", "bullet": "•", "oplus": "⊕", "otimes": "⊗", "odot": "⊙", "cap": "∩", "cup": "∪",
    "wedge": "∧", "land": "∧", "vee": "∨", "lor": "∨", "neg": "¬", "lnot": "¬", "setminus": "∖",
    # 関係
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
    "equiv": "≡", "sim": "∼", "simeq": "≃", "cong": "≅", "propto": "∝", "ll": "≪", "gg": "≫",
    "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "supset": "⊃", "subseteq": "⊆",
    "supseteq": "⊇", "perp": "⊥", "parallel": "∥", "mid": "∣", "vdash": "⊢", "models": "⊨",
    # 矢印
    "to": "→", "rightarrow": "→", "leftarrow": "←", "gets": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "implies": "⟹", "iff": "⟺",
    "mapsto": "↦", "uparrow": "↑", "downarrow": "↓", "longrightarrow": "⟶", "longleftarrow": "⟵",
    "rightleftharpoons": "⇌", "hookrightarrow": "↪",
    # 大型演算子・その他
    "sum": "∑", "prod": "∏", "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮", "coprod": "∐",
    "bigcup": "⋃", "bigcap": "⋂", "infty": "∞", "partial": "∂", "nabla": "∇", "forall": "∀",
    "exists": "∃", "nexists": "∄", "emptyset": "∅", "varnothing": "∅", "angle": "∠",
    "ldots": "…", "dots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱", "hbar": "ℏ", "ell": "ℓ",
    "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ", "prime": "′", "degree": "°", "triangle": "△",
    "therefore": "∴", "because": "∵", "square": "□", "checkmark": "✓",
    "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
    "lbrace": "{", "rbrace": "}", "vert": "|", "Vert": "‖", "|": "‖",
    # 間隔
    "quad": "  ", "qquad": "    ", ",": " ", ";": " ", ":": " ", " ": " ", "!": "", ">": " ",
    # エスケープ
    "{": "{", "}": "}", "%": "%", "&": "&", "_": "_", "$": "$", "#": "#",
}

_FUNCS = frozenset([
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "ln", "lg", "exp", "lim", "limsup", "liminf", "max", "min", "sup", "inf", "det", "dim",
    "ker", "gcd", "deg", "arg", "mod", "Pr", "hom", "tr", "rank",
])

_BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "P": "ℙ", "H": "ℍ", "E": "𝔼"}

# 見た目を変えるだけで中身をそのまま残す命令
_PASSTHROUGH = frozenset([
    "text", "textrm", "textbf", "textit", "mathrm", "mathbf", "mathit", "mathsf", "mathtt", "mathcal",
    "mathscr", "mathfrak", "boldsymbol", "bm", "operatorname", "mbox", "hbox", "displaystyle",
    "textstyle", "scriptstyle", "limits", "nolimits", "boxed", "underline", "overline", "bar",
    "hat", "tilde", "vec", "dot", "ddot", "widehat", "widetilde", "overrightarrow", "mathop",
    "mathrel", "mathbin", "phantom", "vphantom", "hphantom", "substack",
])
# 引数を取らずに無視する命令
_IGNORED = frozenset(["left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
                      "biggl", "biggr", "nonumber", "notag", "label", "hline", "centering", "middle"])

_SUP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "−": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
    "a": "ᵃ", "b": "ᵇ", "c": "ᶜ", "d": "ᵈ", "e": "ᵉ", "f": "ᶠ", "g": "ᵍ", "h": "ʰ", "i": "ⁱ",
    "j": "ʲ", "k": "ᵏ", "l": "ˡ", "m": "ᵐ", "n": "ⁿ", "o": "ᵒ", "p": "ᵖ", "r": "ʳ", "s": "ˢ",
    "t": "ᵗ", "u": "ᵘ", "v": "ᵛ", "w": "ʷ", "x": "ˣ", "y": "ʸ", "z": "ᶻ",
}
_SUB = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "−": "₋", "=": "₌", "(": "₍", ")": "₎",
    "a": "ₐ", "e": "ₑ", "h": "ₕ", "i": "ᵢ", "j": "ⱼ", "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ",
    "o": "ₒ", "p": "ₚ", "r": "ᵣ", "s": "ₛ", "t": "ₜ", "u": "ᵤ", "v": "ᵥ", "x": "ₓ",
}

_MAX_DEPTH = 40
_ENV_RE = re.compile(r"\\begin\{([a-zA-Z*]+)\}(.*?)\\end\{\1\}", re.DOTALL)


# ---------------------------------------------------------------------------
# 構文の読み取り
# ---------------------------------------------------------------------------
def _read_group(s: str, i: int) -> Tuple[str, int]:
    """s[i] == '{' から対応する '}' までの中身と、その次の位置を返す（閉じていなければ末尾まで）"""
    depth = 0
    j = i
    while j < len(s):
        ch = s[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def _read_command(s: str, i: int) -> Tuple[str, int]:
    """s[i] == '\\' の命令名と次の位置を返す。英字の連続、または 1 文字の記号"""
    j = i + 1
    if j >= len(s):
        return "", j
    if s[j].isalpha():
        k = j
        while k < len(s) and s[k].isalpha():
            k += 1
        return s[j:k], k
    return s[j], j + 1


def _read_arg(s: str, i: int) -> Tuple[str, int]:
    """引数 1 つ分（{...} / \\命令 / 1 文字）の生の文字列と次の位置を返す"""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        return _read_group(s, i)
    if s[i] == "\\":
        name, j = _read_command(s, i)
        return s[i:j], j
    return s[i], i + 1


def _read_optional(s: str, i: int) -> Tuple[str, int]:
    """\\sqrt[3]{x} の [3] を読む。無ければ ('', i)"""
    k = i
    while k < len(s) and s[k] == " ":
        k += 1
    if k < len(s) and s[k] == "[":
        end = s.find("]", k)
        if end != -1:
            return s[k + 1:end], end + 1
    return "", i


def _is_atom(text: str) -> bool:
    """括弧で囲まなくてもよい短い項か（英数字・記号 1 まとまり）"""
    return bool(re.fullmatch(r"[\w.′°√∞ᵃ-ᶻ⁰-₟]+", text)) or len(text) == 1


def _wrap(text: str) -> str:
    text = text.strip()
    return text if _is_atom(text) else f"({text})"


def _script(text: str, table: Dict[str, str], mark: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if text == "∘" and mark == "^":
        return "°"
    if all(ch in table for ch in text):
        return "".join(table[ch] for ch in text)
    return mark + (text if _is_atom(text) else f"({text})")


# ---------------------------------------------------------------------------
# 環境（行列・cases・aligned）
# ---------------------------------------------------------------------------
def _convert_env(name: str, body: str, depth: int) -> str:
    base = name.rstrip("*")
    rows = [r for r in re.split(r"\\\\", body)]
    rows = [r.strip() for r in rows if r.strip() or len(rows) == 1]
    cells = [[_convert(c, depth + 1).strip() for c in r.split("&")] for r in rows]
    if base in ("matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "array"):
        left = {"pmatrix": "(", "bmatrix": "[", "Bmatrix": "{", "vmatrix": "|", "Vmatrix": "‖"}.get(base, "")
        right = {"(": ")", "[": "]", "{": "}", "|": "|", "‖": "‖"}.get(left, "")
        inner = " ; ".join("  ".join(r) for r in cells)
        return f"{left}{inner}{right}" if left else f"[{inner}]"
    if base == "cases":
        return "{ " + "  /  ".join("  ".join(c for c in r if c) for r in cells)
    # aligned / align / gather / equation / split など: 行ごとに改行
    return "\n".join("  ".join(c for c in r if c) for r in cells)


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------
def _convert(s: str, depth: int = 0) -> str:
    if depth > _MAX_DEPTH:
        return s
    # 環境を先に処理（中の & と \\ を環境ごとに扱うため）
    # 変換結果は再解析されないよう（"{" などが構文として読み直されないよう）プレースホルダーで退避する
    envs: List[str] = []

    def stash_env(m: "re.Match") -> str:
        envs.append(_convert_env(m.group(1), m.group(2), depth))
        return f"\ue010{len(envs) - 1}\ue011"

    s = _ENV_RE.sub(stash_env, s)
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            name, i = _read_command(s, i)
            if name == "\\":
                out.append("\n")
            elif name in _GREEK:
                out.append(_GREEK[name])
            elif name in _FUNCS:
                out.append(name + " ")
            elif name in ("frac", "dfrac", "tfrac", "cfrac"):
                a, i = _read_arg(s, i)
                b, i = _read_arg(s, i)
                out.append(f"{_wrap(_convert(a, depth + 1))}/{_wrap(_convert(b, depth + 1))}")
            elif name == "binom":
                a, i = _read_arg(s, i)
                b, i = _read_arg(s, i)
                out.append(f"C({_convert(a, depth + 1).strip()}, {_convert(b, depth + 1).strip()})")
            elif name == "sqrt":
                opt, i = _read_optional(s, i)
                a, i = _read_arg(s, i)
                inner = _convert(a, depth + 1).strip()
                root = {"": "√", "2": "√", "3": "∛", "4": "∜"}.get(opt.strip())
                if root is None:
                    root = _script(_convert(opt, depth + 1), _SUP, "^") + "√"
                out.append(root + _wrap(inner))
            elif name == "mathbb":
                a, i = _read_arg(s, i)
                a = _convert(a, depth + 1)
                out.append("".join(_BLACKBOARD.get(c, c) for c in a))
            elif name in _PASSTHROUGH:
                a, i = _read_arg(s, i)
                inner = _convert(a, depth + 1)
                if name in ("vec", "overrightarrow"):
                    inner += "\u20d7"
                elif name in ("bar", "overline"):
                    inner += "\u0304"
                elif name in ("hat", "widehat"):
                    inner += "\u0302"
                elif name in ("tilde", "widetilde"):
                    inner += "\u0303"
                elif name == "dot":
                    inner += "\u0307"
                elif name == "ddot":
                    inner += "\u0308"
                out.append(inner)
            elif name in _IGNORED:
                # \left( \right) の直後の区切り文字 "." は表示しない
                if name in ("left", "right", "middle") and i < n and s[i] == ".":
                    i += 1
            elif name in _SYMBOLS:
                out.append(_SYMBOLS[name])
            elif name:
                out.append(name)   # 未対応の命令は名前だけを残す
        elif ch in "^_":
            i += 1
            arg, i = _read_arg(s, i)
            text = _convert(arg, depth + 1)
            out.append(_script(text, _SUP if ch == "^" else _SUB, ch))
        elif ch == "{":
            inner, i = _read_group(s, i)
            out.append(_convert(inner, depth + 1))
        elif ch == "}":
            i += 1
        elif ch == "&":
            out.append(" ")
            i += 1
        elif ch == "~":
            out.append(" ")
            i += 1
        else:
            out.append("−" if ch == "-" and _is_minus(s, i) else ch)
            i += 1
    result = "".join(out)
    if envs:
        result = re.sub(r"\ue010(\d+)\ue011", lambda m: envs[int(m.group(1))], result)
    return result


def _is_minus(s: str, i: int) -> bool:
    """数式中の '-' を数学用のマイナス記号へ変えてよいか（前後が数式の項のとき）"""
    prev = s[i - 1] if i > 0 else ""
    nxt = s[i + 1] if i + 1 < len(s) else ""
    return bool(nxt) and (prev in ("", " ", "(", "{", "=", "+", "[", ",") or prev.isalnum() or prev in ")}]") \
        and (nxt.isalnum() or nxt in ("\\", "(", "{", " "))


def latex_to_text(src: str) -> str:
    """LaTeX 数式（$ や \\[ \\] の外側の中身）を Unicode のテキストへ変換する。失敗時は元の文字列"""
    try:
        text = _convert(src.strip())
    except Exception:  # pylint: disable=broad-exception-caught
        return src
    text = re.sub(r"[ \t]{3,}", "  ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 文章中の数式の検出
# ---------------------------------------------------------------------------
# $$ ... $$ と \[ ... \]（複数行可）
DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
# \( ... \) と $ ... $（1 行内）。$ は通貨表記（"$5 and $10"）を誤検出しないよう、
# 直後・直前が空白でなく、閉じ $ の直後が数字でないものだけを数式とみなす
INLINE_MATH_RE = re.compile(
    r"\\\((.+?)\\\)"
    r"|(?<![\\$\w])\$(?![\s$])((?:\\.|[^$\n\\])+?)(?<![\s\\])\$(?![\d$])"
)


def convert_inline_math(text: str) -> str:
    """文章中のインライン数式・ブロック数式をすべて Unicode テキストへ置き換えた文字列を返す（プレビュー用）"""
    text = DISPLAY_MATH_RE.sub(lambda m: latex_to_text(m.group(1) or m.group(2) or ""), text)
    return INLINE_MATH_RE.sub(lambda m: latex_to_text(m.group(1) or m.group(2) or ""), text)