"""Markdown → Qt RichText 変換、コードハイライト、<think> 解析（GUI 非依存の純関数群）

ui.py から切り出したモジュール。PyQt に依存しないので単体テストできる。
"""
import html
import re
from functools import lru_cache
from typing import List, Optional, Tuple

import latex_render

# ```lang\ncode``` 形式のフェンス付きコードブロック
# グループ: 1=囲み（```、4 個以上も可。同じ長さで閉じる） 2=言語名 3=コード本文
FENCE_RE = re.compile(r"(`{3,})([\w+#.\-]*)[ \t]*\n?(.*?)\1", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

# プレースホルダーには Markdown 記号と衝突しない私用領域の文字を使う
_BLOCK_PH = "\ue000{}\ue001"
_BLOCK_PH_RE = re.compile(r"\ue000(\d+)\ue001")
_INLINE_PH = "\ue002{}\ue003"
_INLINE_PH_RE = re.compile(r"\ue002(\d+)\ue003")
_MATH_PH = "\ue004{}\ue005"
_MATH_PH_RE = re.compile(r"\ue004(\d+)\ue005")

_MATH_FONT = "'Cambria Math', 'Segoe UI Symbol', 'STIX Two Math', serif"


# ---------------------------------------------------------------------------
# <think> 解析
# ---------------------------------------------------------------------------
def parse_think_content(text: str) -> Tuple[Optional[str], str, bool]:
    """<think>タグを解析し、(思考文, 最終回答文, 思考中フラグ) に分解する。

    開始タグ無しで </think> だけが出力されるモデル（テンプレート側が <think> を
    プロンプトに埋め込むタイプ）にも対応する。
    """
    if not text:
        return None, "", False

    if "<think>" not in text:
        if "</think>" in text:
            thinking, after = text.split("</think>", 1)
            return thinking.strip(), after.strip(), False
        return None, text, False

    before_think, rest = text.split("<think>", 1)
    if "</think>" in rest:
        thinking_text, after_think = rest.split("</think>", 1)
        answer_parts = [p.strip() for p in (before_think, after_think) if p.strip()]
        return thinking_text.strip(), "\n\n".join(answer_parts), False

    return rest.strip(), before_think.strip(), True


# ---------------------------------------------------------------------------
# コードブロック関連
# ---------------------------------------------------------------------------
def _close_open_fence(text: str) -> str:
    """ストリーミング途中で ``` が閉じていない場合、描画用に閉じておく"""
    opener = re.search(r"`{3,}", FENCE_RE.sub("", text))   # 閉じたブロックを除いて、残った囲みが開きっぱなしのもの
    return text + "\n" + opener.group(0) if opener else text


def split_blocks(text: str) -> List[tuple]:
    """本文をコードブロックで区切り、("md", HTML) と ("code", 言語, コード) の並びにする（チャット表示用）。

    コードブロックの中身は Markdown・LaTeX も含め変換せず、そのまま返す。
    """
    text = _close_open_fence(text or "")
    parts: List[tuple] = []
    pos = 0
    for m in FENCE_RE.finditer(text):
        before = text[pos:m.start()]
        if before.strip():
            parts.append(("md", render_markdown_to_html(before)))
        parts.append(("code", (m.group(2) or "").strip(), m.group(3).rstrip("\n")))
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        parts.append(("md", render_markdown_to_html(tail)))
    return parts


def extract_code_blocks(text: str) -> List[str]:
    """テキスト中のコードブロック本文を出現順に返す（コピー機能用）"""
    return [m.group(3) for m in FENCE_RE.finditer(_close_open_fence(text or ""))]


_KEYWORDS = frozenset([
    "def", "class", "return", "import", "from", "as", "if", "elif", "else",
    "for", "while", "try", "except", "finally", "with", "lambda", "yield",
    "async", "await", "const", "let", "var", "function", "true", "false", "null",
    "True", "False", "None", "public", "private", "protected", "void", "int",
    "string", "bool", "float", "double", "include", "using", "namespace", "struct",
    "pass", "break", "continue", "in", "is", "not", "and", "or", "new", "this",
    "self", "static", "char", "long", "enum", "switch", "case", "default",
])

_HASH_LANGS = {
    "python", "py", "bash", "sh", "shell", "zsh", "yaml", "yml", "toml", "ruby",
    "rb", "perl", "r", "powershell", "ps1", "dockerfile", "makefile",
}
_SLASH_LANGS = {
    "c", "cpp", "c++", "cc", "h", "hpp", "java", "js", "javascript", "ts",
    "typescript", "go", "rust", "rs", "cs", "csharp", "c#", "swift", "kotlin",
    "php", "scala",
}


@lru_cache(maxsize=32)
def _token_regex(lang: str):
    if lang in _HASH_LANGS:
        comment = r"#[^\n]*"
    elif lang in _SLASH_LANGS:
        comment = r"//[^\n]*|/\*.*?\*/"
    else:
        comment = r"#[^\n]*|//[^\n]*|/\*.*?\*/"
    pattern = (
        r"(?P<comment>" + comment + r")"
        r"|(?P<string>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''"
        r"|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')"
        r"|(?P<number>\b\d+(?:\.\d+)?\b)"
        r"|(?P<word>[A-Za-z_]\w*)"
    )
    return re.compile(pattern, re.DOTALL)


def highlight_code_syntax(code_text: str, lang: str = "") -> str:
    """トークン単位の簡易ハイライト (Qt HTML対応)。

    元のコードを先に正規表現で分解してからエスケープするため、
    「文字列内の # をコメントと誤認する」「装飾 span の中身を再装飾する」問題が起きない。
    """
    pattern = _token_regex((lang or "").lower())
    out: List[str] = []
    pos = 0
    for m in pattern.finditer(code_text):
        out.append(html.escape(code_text[pos:m.start()]))
        kind = m.lastgroup
        raw = m.group()
        text = html.escape(raw)
        if kind == "comment":
            out.append(f'<span style="color: #6c7086; font-style: italic;">{text}</span>')
        elif kind == "string":
            out.append(f'<span style="color: #a6da95;">{text}</span>')
        elif kind == "number":
            out.append(f'<span style="color: #fab387;">{text}</span>')
        elif raw in _KEYWORDS:
            out.append(f'<span style="color: #c6a0f6; font-weight: bold;">{text}</span>')
        else:
            out.append(text)
        pos = m.end()
    out.append(html.escape(code_text[pos:]))
    return "".join(out)


# ---------------------------------------------------------------------------
# インライン装飾
# ---------------------------------------------------------------------------
def _inline(s: str) -> str:
    """太字・斜体（エスケープ済みテキスト用）。snake_case の _ は装飾しない。"""
    s = re.sub(r"\*\*(?![\s*])(.+?)(?<![\s*])\*\*", r'<b style="color: #ffffff;">\1</b>', s)
    s = re.sub(r"(?<!\w)__(?!\s)(.+?)(?<!\s)__(?!\w)", r'<b style="color: #ffffff;">\1</b>', s)
    s = re.sub(r"(?<!\*)\*(?![\s*])(.+?)(?<![\s*])\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"(?<!\w)_(?![\s_])(.+?)(?<![\s_])_(?!\w)", r"<i>\1</i>", s)
    return s


def parse_markdown_builtin(text: str, code_link_prefix: Optional[str] = None) -> str:
    """Qt RichText 向け Markdown 解析器。

    code_link_prefix を渡すと、各コードブロックに copycode:<prefix>_<n> のコピーリンクを付ける。
    """
    if not text:
        return ""

    text = _close_open_fence(text)

    # 1. コードブロックを退避
    code_blocks: List[str] = []

    def save_code_block(match: "re.Match") -> str:
        lang = (match.group(2) or "").strip()
        code_content = match.group(3).rstrip("\n")
        n = len(code_blocks)
        lang_label = html.escape(lang) if lang else "CODE"
        copy_link = ""
        if code_link_prefix is not None:
            copy_link = (
                f'&nbsp;&nbsp;<a class="action-btn" href="copycode:{code_link_prefix}_{n}">'
                f'📋 コピー</a>'
            )
        code_blocks.append(
            '<div style="background-color: #0e0f12; border: 1px solid #2f313a; border-radius: 10px; '
            'padding: 12px 14px; margin: 8px 0; color: #e8e8ee;">'
            '<div style="color: #7d819c; font-size: 11px; margin-bottom: 8px; font-weight: bold; '
            f'border-bottom: 1px solid #30323c; padding-bottom: 5px;">{lang_label}{copy_link}</div>'
            '<pre style="margin: 0; white-space: pre-wrap; word-wrap: break-word; '
            "font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 13px; line-height: 1.55;\">"
            f'{highlight_code_syntax(code_content, lang)}</pre></div>'
        )
        return f"\n\n{_BLOCK_PH.format(n)}\n\n"

    text = FENCE_RE.sub(save_code_block, text)

    # 1b. ブロック数式（$$...$$ / \[...\]）も同様に退避する（コードブロックの後に追加するのでコピー番号はずれない）
    def save_display_math(match: "re.Match") -> str:
        src = match.group(1) or match.group(2) or ""
        body = html.escape(latex_render.latex_to_text(src)).replace("\n", "<br>")
        code_blocks.append(
            '<div style="background-color: #17181d; border: 1px solid #30323c; border-radius: 10px; padding: 10px 14px; margin: 8px 0; '
            f"text-align: center; font-family: {_MATH_FONT}; font-size: 16px; color: #f0f0f4;\">{body}</div>"
        )
        return f"\n\n{_BLOCK_PH.format(len(code_blocks) - 1)}\n\n"

    text = latex_render.DISPLAY_MATH_RE.sub(save_display_math, text)

    # 2. 行単位でブロック要素へ変換（インラインコードは退避してからエスケープ）
    inline_codes: List[str] = []

    def stash_inline(m: "re.Match") -> str:
        inline_codes.append(m.group(1))
        return _INLINE_PH.format(len(inline_codes) - 1)

    inline_maths: List[str] = []

    def stash_math(m: "re.Match") -> str:
        inline_maths.append(latex_render.latex_to_text(m.group(1) or m.group(2) or ""))
        return _MATH_PH.format(len(inline_maths) - 1)

    html_lines: List[str] = []
    list_type: Optional[str] = None
    table_rows = 0

    def close_list():
        nonlocal list_type
        if list_type:
            html_lines.append(f"</{list_type}>")
            list_type = None

    def close_table():
        nonlocal table_rows
        if table_rows:
            html_lines.append("</table>")
            table_rows = 0

    for raw_line in text.splitlines():
        stripped_raw = raw_line.strip()

        if not stripped_raw:
            # 空行ではリストを閉じない（"1. a\n\n2. b" が別々の <ol> になり全項目が "1." と表示されるため）。
            # リストは次の非リスト行・ブロック要素が来た時点で各分岐の close_list() が閉じる。
            close_table()
            continue

        if _BLOCK_PH_RE.fullmatch(stripped_raw):
            close_list()
            close_table()
            html_lines.append(stripped_raw)
            continue

        line_src = INLINE_CODE_RE.sub(stash_inline, raw_line)
        line_src = latex_render.INLINE_MATH_RE.sub(stash_math, line_src)   # 太字・斜体の変換に壊されないよう先に退避
        stripped = html.escape(line_src).strip()

        # 見出し (H1 - H4)
        h_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if h_match:
            close_list()
            close_table()
            level = len(h_match.group(1))
            font_size = {1: "18px", 2: "16px", 3: "15px", 4: "14px"}[level]
            border = "border-bottom: 1px solid #363842; padding-bottom: 4px;" if level <= 2 else ""
            html_lines.append(
                f'<h{level} style="color: #ffffff; font-size: {font_size}; font-weight: bold; '
                f'margin-top: 10px; margin-bottom: 6px; {border}">{_inline(h_match.group(2))}</h{level}>'
            )
            continue

        # 水平線
        if re.fullmatch(r"(\*{3,}|-{3,}|_{3,})", stripped):
            close_list()
            close_table()
            html_lines.append('<hr style="border: none; border-top: 1px solid #363842; margin: 10px 0;">')
            continue

        # 引用
        if stripped.startswith("&gt;"):
            close_list()
            close_table()
            bq_text = re.sub(r"^&gt;\s?", "", stripped)
            html_lines.append(
                '<blockquote style="border-left: 3px solid #5b63f0; margin: 6px 0; padding: 8px 12px; '
                f'color: #b3b5c0; background-color: #17181d; border-radius: 6px;">{_inline(bq_text)}</blockquote>'
            )
            continue

        # テーブル
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1:
            close_list()
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if cells and all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue  # 区切り行
            if table_rows == 0:
                html_lines.append(
                    '<table style="border-collapse: collapse; width: 100%; margin: 8px 0; '
                    'border: 1px solid #363842;">'
                )
            tag = "th" if table_rows == 0 else "td"
            bg = "background-color: #1d1e23; font-weight: bold;" if tag == "th" else ""
            row = "".join(
                f'<{tag} style="border: 1px solid #363842; padding: 6px 10px; text-align: left; {bg}">'
                f"{_inline(c)}</{tag}>"
                for c in cells
            )
            html_lines.append(f"<tr>{row}</tr>")
            table_rows += 1
            continue
        close_table()

        # 箇条書き
        ul_match = re.match(r"^[\*\-\+]\s+(.+)$", stripped)
        if ul_match:
            if list_type != "ul":
                close_list()
                list_type = "ul"
                html_lines.append('<ul style="margin: 6px 0; padding-left: 20px;">')
            html_lines.append(f'<li style="margin-bottom: 4px;">{_inline(ul_match.group(1))}</li>')
            continue

        # 番号付きリスト
        ol_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if ol_match:
            if list_type != "ol":
                close_list()
                list_type = "ol"
                html_lines.append('<ol style="margin: 6px 0; padding-left: 20px;">')
            html_lines.append(f'<li style="margin-bottom: 4px;">{_inline(ol_match.group(1))}</li>')
            continue

        close_list()
        html_lines.append(f'<p style="margin: 0 0 6px 0; line-height: 1.5;">{_inline(stripped)}</p>')

    close_list()
    close_table()
    result = "\n".join(html_lines)

    # 3. プレースホルダーの復元
    def restore_inline(m: "re.Match") -> str:
        code = html.escape(inline_codes[int(m.group(1))])
        return (
            '<code style="background-color: #0e0f12; color: #8bd5ca; padding: 2px 6px; '
            f'border-radius: 5px; font-family: Cascadia Mono, Consolas, monospace; font-size: 0.9em;">{code}</code>'
        )

    def restore_math(m: "re.Match") -> str:
        return (
            f'<span style="font-family: {_MATH_FONT}; color: #f0f0f4;">'
            f"{html.escape(inline_maths[int(m.group(1))])}</span>"
        )

    result = _INLINE_PH_RE.sub(restore_inline, result)
    result = _MATH_PH_RE.sub(restore_math, result)
    result = _BLOCK_PH_RE.sub(lambda m: code_blocks[int(m.group(1))], result)
    return result


def render_markdown_to_html(text: str, code_link_prefix: Optional[str] = None) -> str:
    """マークダウンテキストを HTML 形式に変換する"""
    if not text:
        return ""
    return parse_markdown_builtin(text, code_link_prefix)


def strip_markdown(text: str) -> str:
    """マークダウン記号を除去して文字のみのプレーンテキストを返す"""
    if not text:
        return ""
    thinking_text, answer_text, _ = parse_think_content(text)
    target = answer_text if answer_text else (thinking_text or text)

    res = FENCE_RE.sub(lambda m: m.group(3), _close_open_fence(target))
    res = re.sub(r"`([^`\n]+)`", r"\1", res)
    res = re.sub(r"(?m)^#{1,6}\s+", "", res)
    res = re.sub(r"\*\*(?![\s*])(.+?)(?<![\s*])\*\*", r"\1", res)
    res = re.sub(r"(?<!\w)__(?!\s)(.+?)(?<!\s)__(?!\w)", r"\1", res)
    res = re.sub(r"(?<!\*)\*(?![\s*])(.+?)(?<![\s*])\*(?!\*)", r"\1", res)
    res = re.sub(r"(?<!\w)_(?![\s_])(.+?)(?<![\s_])_(?!\w)", r"\1", res)
    res = re.sub(r"(?m)^>\s?", "", res)
    res = re.sub(r"(?m)^(\*{3,}|-{3,}|_{3,})$", "", res)
    res = re.sub(r"(?m)^[\*\-\+]\s+", "", res)
    res = re.sub(r"(?m)^\d+\.\s+", "", res)
    res = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", res)
    return res.strip()