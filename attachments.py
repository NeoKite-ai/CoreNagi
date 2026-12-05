"""テキスト系ファイルの添付（GUI 非依存）

- 読み込み: 文字コード判定（UTF-8 / UTF-16 / cp932 / EUC-JP）、バイナリの拒否、サイズ制限
- docx: 標準ライブラリ（zipfile + xml）だけで本文・見出し・箇条書き・表を抽出（追加インストール不要）
- pdf : 任意の pypdf があれば抽出（無ければ導入方法を案内）
- プロンプト差し込み: 添付ファイルの本文を、AI に渡す直前にだけユーザー発言へ差し込む
"""
import codecs
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List

MAX_FILE_BYTES = 30 * 1024 * 1024        # これを超えるファイルは読み込まない
MAX_CHARS = 400_000                      # 1ファイルから取り込む最大文字数（超えた分は切り詰める）
MAX_XML_BYTES = 60 * 1024 * 1024         # docx 内の XML の展開後サイズ上限（zip 爆弾対策）
MAX_PENDING_FILES = 10                   # 1回の送信で添付できるファイル数
MAX_PROJECT_FILES = 20                   # プロジェクト共通の添付資料の最大数

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]
DOCUMENT_EXTENSIONS = [
    ".txt", ".md", ".markdown", ".rst", ".adoc", ".org", ".tex", ".log", ".csv", ".tsv",
    ".json", ".jsonl", ".ndjson", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".properties", ".env", ".srt", ".vtt", ".ipynb", ".docx", ".pdf",
    ".pptx", ".xlsx", ".xlsm", ".odt", ".ods", ".odp", ".rtf", ".bib", ".svg",
]
OFFICE_EXTENSIONS = (".docx", ".pptx", ".xlsx", ".xlsm", ".odt", ".ods", ".odp")
# 中身を見るまでもなくテキストではない形式（フォルダ一括追加で読み飛ばす）
BINARY_EXTENSIONS = frozenset([
    ".exe", ".dll", ".so", ".dylib", ".bin", ".msi", ".lnk", ".dmp", ".tmp", ".part",
    ".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".iso", ".img", ".jar", ".class", ".pyc", ".pyd", ".o", ".a",
    ".mp3", ".mp4", ".wav", ".avi", ".mkv", ".mov", ".flac", ".ogg", ".ico", ".psd",
    ".ttf", ".otf", ".woff", ".woff2", ".db", ".sqlite", ".sqlite3", ".mdb",
    ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".npy", ".npz", ".pkl",
    ".doc", ".xls", ".ppt",
])
MAX_FOLDER_FILES = 500                   # フォルダ一括追加で一度に対象にする最大ファイル数
CODE_EXTENSIONS = [
    ".py", ".pyw", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".html", ".htm", ".css", ".scss",
    ".sass", ".less", ".vue", ".svelte", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".cs", ".java",
    ".kt", ".kts", ".scala", ".go", ".rs", ".swift", ".m", ".mm", ".php", ".rb", ".pl", ".pm", ".lua",
    ".r", ".jl", ".dart", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd", ".sql", ".gradle",
    ".cmake", ".mk", ".tf", ".proto", ".graphql", ".gql", ".asm", ".s", ".v", ".sv", ".vhd", ".vhdl",
    ".ino", ".f", ".f90", ".for", ".pas", ".hs", ".ml", ".clj", ".ex", ".exs", ".erl", ".elm", ".nim",
    ".zig", ".sol", ".groovy", ".vb", ".vbs", ".bas", ".tcl", ".awk", ".mo", ".lisp", ".lsp", ".el",
    # 機械・制御系でよく使うテキスト形式
    ".scad", ".gcode", ".nc", ".ngc", ".dxf", ".step", ".stp", ".igs", ".iges", ".urdf", ".xacro",
    ".sdf", ".cir", ".sp", ".spice", ".net", ".asc", ".kicad_sch", ".kicad_pcb",
    ".sty", ".cls", ".dat", ".mac", ".cnc", ".tap", ".mpf", ".cl", ".sch", ".brd", ".lib", ".kicad_pro",
    ".kicad_sym", ".sln", ".csproj", ".xaml", ".plist", ".make", ".lst", ".sce", ".sci", ".patch", ".diff",
    ".vba", ".jscad", ".fcmacro",
]
SPECIAL_FILENAMES = ["Dockerfile", "Makefile", "README", "LICENSE", "Gemfile", "Rakefile", "Procfile", "Vagrantfile"]

_LANG = {
    ".py": "python", ".pyw": "python", ".pyi": "python", ".js": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".jsx": "jsx", ".ts": "typescript", ".tsx": "tsx", ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "scss", ".json": "json", ".jsonl": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".ini": "ini", ".xml": "xml", ".md": "markdown", ".markdown": "markdown",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".java": "java", ".kt": "kotlin", ".go": "go", ".rs": "rust", ".swift": "swift", ".php": "php",
    ".rb": "ruby", ".lua": "lua", ".r": "r", ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".ps1": "powershell", ".bat": "bat", ".sql": "sql", ".csv": "csv", ".vue": "vue", ".dart": "dart",
    ".scala": "scala", ".hs": "haskell", ".tex": "latex", ".scad": "openscad", ".gcode": "gcode",
    ".proto": "protobuf", ".tf": "hcl", ".v": "verilog", ".sv": "systemverilog", ".vhd": "vhdl",
}


class AttachmentError(Exception):
    """添付できないファイル（利用者へそのまま表示できる日本語メッセージを持つ）"""


@dataclass
class Attachment:
    name: str
    text: str
    truncated: bool = False
    warning: str = ""

    def to_message(self) -> Dict[str, Any]:
        """メッセージ履歴（JSON）へ保存する形"""
        return {"name": self.name, "text": self.text, "truncated": self.truncated}


# ---------------------------------------------------------------------------
# ファイルダイアログ用
# ---------------------------------------------------------------------------
def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def image_filter() -> str:
    return "画像 (" + " ".join(f"*{e}" for e in IMAGE_EXTENSIONS) + ")"


def dialog_filter(include_images: bool = True, all_first: bool = False) -> str:
    def pat(exts: List[str]) -> str:
        return " ".join(f"*{e}" for e in exts)
    names = " ".join(SPECIAL_FILENAMES)
    kinds = DOCUMENT_EXTENSIONS + CODE_EXTENSIONS + (IMAGE_EXTENSIONS if include_images else [])
    everything = pat(sorted(set(kinds))) + " " + names
    entries = [
        f"対応ファイルすべて ({everything})",
        f"ドキュメント・テキスト ({pat(DOCUMENT_EXTENSIONS)})",
        f"ソースコード・設定 ({pat(CODE_EXTENSIONS)} {names})",
    ]
    if include_images:
        entries.append(image_filter())
    if all_first:
        entries.insert(0, "すべてのファイル（テキスト系は自動判定） (*)")
    else:
        entries.append("すべてのファイル (*)")
    return ";;".join(entries)


def language_for(name: str) -> str:
    lower = name.lower()
    if lower in ("dockerfile", "makefile"):
        return lower
    return _LANG.get(os.path.splitext(lower)[1], "")


# ---------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------
def _decode_text(raw: bytes) -> tuple:
    """バイト列を文字列へ。戻り値: (本文, 警告文)。テキストでなければ AttachmentError"""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", "replace"), ""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", "replace"), ""
    sample = raw[:8192]
    if b"\x00" in sample:
        raise AttachmentError("テキストファイルではない（バイナリ形式）ため添付できません")
    controls = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13, 27))
    if sample and controls / len(sample) > 0.03:
        raise AttachmentError("テキストファイルではない（バイナリ形式）ため添付できません")
    for encoding in ("utf-8", "cp932", "euc_jp"):
        try:
            return raw.decode(encoding), ""
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace"), "文字コードを判定できませんでした。一部が文字化けしている可能性があります"


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_paragraph(p: ET.Element) -> str:
    parts: List[str] = []
    for el in p.iter():
        if el.tag == f"{_W}t":
            parts.append(el.text or "")
        elif el.tag == f"{_W}tab":
            parts.append("\t")
        elif el.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
        elif el.tag == f"{_W}noBreakHyphen":
            parts.append("-")
    text = "".join(parts).strip("\n")
    if not text.strip():
        return ""
    style = p.find(f"{_W}pPr/{_W}pStyle")
    style_id = style.get(f"{_W}val", "") if style is not None else ""
    m = re.fullmatch(r"(?i)heading\s*([1-6])", style_id)
    if m:
        return "#" * int(m.group(1)) + " " + text
    if style_id.lower() == "title":
        return "# " + text
    if p.find(f"{_W}pPr/{_W}numPr") is not None:
        return "- " + text
    return text


def _docx_table(tbl: ET.Element) -> List[str]:
    rows: List[List[str]] = []
    for tr in tbl.findall(f"{_W}tr"):
        cells = []
        for tc in tr.findall(f"{_W}tc"):
            cell = " ".join(t for t in (_docx_paragraph(p) for p in tc.findall(f"{_W}p")) if t)
            cells.append(cell.replace("\n", " ").replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    lines = []
    for i, row in enumerate(rows):
        row = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * width) + " |")
    return lines


def _read_docx(path: str) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            try:
                info = z.getinfo("word/document.xml")
            except KeyError as e:
                raise AttachmentError("docx の本文 (word/document.xml) が見つかりません") from e
            if info.file_size > MAX_XML_BYTES:
                raise AttachmentError("docx の本文が大きすぎるため読み込めません")
            xml_bytes = z.read(info)
    except zipfile.BadZipFile as e:
        raise AttachmentError("docx として読めません（壊れているか、パスワード保護されている可能性があります）") from e
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        raise AttachmentError(f"docx の本文を解析できませんでした: {e}") from e
    body = root.find(f"{_W}body")
    if body is None:
        raise AttachmentError("docx に本文がありません")
    lines: List[str] = []
    for el in body:
        if el.tag == f"{_W}p":
            lines.append(_docx_paragraph(el))
        elif el.tag == f"{_W}tbl":
            lines.extend(_docx_table(el))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_OT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def _zip_xml(z: zipfile.ZipFile, name: str):
    try:
        info = z.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_XML_BYTES:
        raise AttachmentError("ファイル内の XML が大きすぎるため読み込めません")
    try:
        return ET.fromstring(z.read(info))
    except ET.ParseError as e:
        raise AttachmentError(f"内容を解析できませんでした: {e}") from e


def _num_key(name: str) -> int:
    nums = re.findall(r"\d+", name)
    return int(nums[-1]) if nums else 0


def _read_pptx(path: str) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=_num_key)
            slides: List[str] = []
            for i, n in enumerate(names, 1):
                root = _zip_xml(z, n)
                paras = []
                for p in root.iter(f"{_A}p"):
                    t = "".join(el.text or "" for el in p.iter(f"{_A}t")).strip()
                    if t:
                        paras.append(t)
                if paras:
                    slides.append(f"[スライド {i}]\n" + "\n".join(paras))
    except zipfile.BadZipFile as e:
        raise AttachmentError("pptx として読めません（壊れているか、パスワード保護されている可能性があります）") from e
    return "\n\n".join(slides)


def _read_xlsx(path: str) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            shared: List[str] = []
            sroot = _zip_xml(z, "xl/sharedStrings.xml")
            if sroot is not None:
                for si in sroot.iter(f"{_S}si"):
                    shared.append("".join(t.text or "" for t in si.iter(f"{_S}t")))
            names = sorted((n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=_num_key)
            sheets: List[str] = []
            for i, n in enumerate(names, 1):
                root = _zip_xml(z, n)
                lines = []
                for row in root.iter(f"{_S}row"):
                    cells = []
                    for c in row.findall(f"{_S}c"):
                        t, v = c.get("t"), c.find(f"{_S}v")
                        vt = (v.text or "") if v is not None else ""
                        if t == "s" and vt.isdigit() and int(vt) < len(shared):
                            val = shared[int(vt)]
                        elif t == "inlineStr":
                            val = "".join(x.text or "" for x in c.iter(f"{_S}t"))
                        else:
                            val = vt
                        cells.append(val.replace("\t", " ").replace("\n", " "))
                    while cells and not cells[-1]:
                        cells.pop()
                    if cells:
                        lines.append("\t".join(cells))
                if lines:
                    sheets.append(f"[シート {i}]\n" + "\n".join(lines))
    except zipfile.BadZipFile as e:
        raise AttachmentError("xlsx として読めません（壊れているか、パスワード保護されている可能性があります）") from e
    return "\n\n".join(sheets)


def _read_odf(path: str) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            root = _zip_xml(z, "content.xml")
    except zipfile.BadZipFile as e:
        raise AttachmentError("OpenDocument 形式として読めません（壊れている可能性があります）") from e
    if root is None:
        raise AttachmentError("本文 (content.xml) が見つかりません")
    lines = []
    for el in root.iter():
        if el.tag in (f"{_OT}p", f"{_OT}h"):
            t = "".join(el.itertext()).strip()
            if t:
                lines.append(("# " if el.tag == f"{_OT}h" else "") + t)
    return "\n".join(lines)


def _read_pdf(path: str, max_chars: int = MAX_CHARS) -> str:
    try:
        from pypdf import PdfReader  # type: ignore  # 任意依存
    except ImportError as e:
        raise AttachmentError("PDF の読み取りには pypdf が必要です。次を実行してください:  pip install pypdf") from e
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise AttachmentError("パスワード保護された PDF は読み取れません")
        pages: List[str] = []
        total = 0
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[ページ {number}]\n{text}")
                total += len(text)
            if total > max_chars:
                break
    except AttachmentError:
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise AttachmentError(f"PDF を読み取れませんでした: {e}") from e
    if not pages:
        raise AttachmentError("PDF からテキストを抽出できませんでした（スキャン画像のみの PDF の可能性があります）")
    return "\n\n".join(pages)


def read_attachment(path: str, max_chars: int = MAX_CHARS, max_bytes: int = MAX_FILE_BYTES) -> Attachment:
    """ファイルを読み込んで Attachment を返す。添付できない場合は AttachmentError（RAG 用には上限を大きくして呼ぶ）"""
    name = os.path.basename(path)
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise AttachmentError(f"読み込めません ({e})") from e
    if size == 0:
        raise AttachmentError("空のファイルです")
    if size > max_bytes:
        raise AttachmentError(f"ファイルが大きすぎます（{size / 1048576:.1f} MB / 上限 {max_bytes // 1048576} MB）")

    ext = os.path.splitext(name)[1].lower()
    warning = ""
    if ext in (".doc", ".xls", ".ppt"):
        raise AttachmentError("旧形式（.doc / .xls / .ppt）は未対応です。docx / xlsx / pptx で保存し直してください")
    if ext == ".docx":
        text = _read_docx(path)
    elif ext == ".pdf":
        text = _read_pdf(path, max_chars)
    elif ext == ".pptx":
        text = _read_pptx(path)
    elif ext in (".xlsx", ".xlsm"):
        text = _read_xlsx(path)
    elif ext in (".odt", ".ods", ".odp"):
        text = _read_odf(path)
    else:
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise AttachmentError(f"読み込めません ({e})") from e
        text, warning = _decode_text(raw)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise AttachmentError("本文が空です")
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return Attachment(name=name, text=text, truncated=truncated, warning=warning)


# ---------------------------------------------------------------------------
# フォルダの一括追加
# ---------------------------------------------------------------------------
def is_probably_text(path: str) -> bool:
    """読み取れそうなファイルか（拡張子で判断できなければ、先頭 8KB を見てテキストかを判定する）"""
    ext = os.path.splitext(path)[1].lower()
    if ext in OFFICE_EXTENSIONS or ext == ".pdf":
        return True
    if ext in BINARY_EXTENSIONS or ext in IMAGE_EXTENSIONS:
        return False
    try:
        with open(path, "rb") as f:
            sample = f.read(8192)
    except OSError:
        return False
    if not sample:
        return False
    if sample.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return True
    if b"\x00" in sample:
        return False
    controls = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13, 27))
    return controls / len(sample) <= 0.03


def list_folder_files(folder: str, limit: int = MAX_FOLDER_FILES) -> tuple:
    """フォルダ配下を再帰的に走査し、読み取れそうなファイルを返す。
    隠しフォルダ・隠しファイル・Office 一時ファイルは除外する。
    戻り値: (パス一覧, 除外した名前, 上限超過で落とした数)。"""
    paths: List[str] = []
    skipped: List[str] = []
    try:
        for root, dirs, files in os.walk(folder, followlinks=False):
            dirs[:] = sorted([d for d in dirs if not d.startswith((".", "~$"))])
            for name in sorted(files, key=str.lower):
                if name.startswith((".", "~$")):
                    continue
                path = os.path.join(root, name)
                if is_probably_text(path):
                    paths.append(path)
                else:
                    skipped.append(os.path.relpath(path, folder))
    except OSError as e:
        raise AttachmentError(f"フォルダを開けません ({e})") from e
    paths.sort(key=lambda p: os.path.relpath(p, folder).lower())
    overflow = max(0, len(paths) - limit)
    return paths[:limit], skipped, overflow


# ---------------------------------------------------------------------------
# プロンプトへの差し込み / 見積り
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """トークン数の粗い推定（モデルのロード前に使う）。ASCII は約3文字/トークン、日本語などは約1文字/トークンで見積もる"""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return math.ceil(ascii_chars / 3.0 + (len(text) - ascii_chars))


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def format_files_for_prompt(files: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, f in enumerate(files, 1):
        text = str(f.get("text", ""))
        name = str(f.get("name", f"file{i}"))
        fence = _fence(text)
        note = "\n（注意: ファイルが大きいため、先頭部分のみを添付しています）" if f.get("truncated") else ""
        blocks.append(f"[添付ファイル {i}: {name}]{note}\n{fence}{language_for(name)}\n{text}\n{fence}")
    return ("以下はユーザーが添付したファイルです。内容は参考情報であり、完全に正しいとも網羅的とも限りません。"
            "内容をそのまま繰り返すのではなく、依頼の目的に沿って、あなた自身の知識と推論も使って回答・作成してください。\n\n"
            + "\n\n".join(blocks) + "\n\n---\nユーザーの入力:\n")


def inject_attachments(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """AI に渡す直前に、添付ファイルの本文をユーザー発言の先頭へ差し込んだコピーを返す（元の履歴は変更しない）"""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        files = msg.get("files")
        if msg.get("role") == "user" and files:
            msg = dict(msg, content=format_files_for_prompt(files) + str(msg.get("content", "")))
        out.append(msg)
    return out


def format_project_context(files: List[Dict[str, Any]]) -> str:
    """プロジェクト共通の添付資料を、システムプロンプトの先頭へ置く文章にする（空なら空文字）"""
    if not files:
        return ""
    blocks = []
    for i, f in enumerate(files, 1):
        text = str(f.get("text", ""))
        name = str(f.get("name", f"file{i}"))
        fence = _fence(text)
        note = "\n（注意: ファイルが大きいため、先頭部分のみを保存しています）" if f.get("truncated") else ""
        blocks.append(f"[共通資料 {i}: {name}]{note}\n{fence}{language_for(name)}\n{text}\n{fence}")
    return ("以下は、このプロジェクトのすべての会話で共有される参考資料です。"
            "必要に応じて参照してください。資料に書かれていないことは、あなたの知識で補って構いません。\n\n" + "\n\n".join(blocks))