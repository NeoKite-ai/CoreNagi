"""Hugging Face Hub から GGUF モデルを検索・ダウンロードする（GUI 非依存・追加ライブラリ不要）

- 標準ライブラリ（urllib）だけで動く。アクセス先は huggingface.co（と、そこが案内する配信 CDN）だけ
- 送信する内容は検索語・リポジトリ名・ファイル名だけ。チャット履歴・添付・設定は一切送らない
- ダウンロードは .part ファイルへ書き、完了後に本来の名前へ置換する。中断しても続きから再開できる
- 失敗時は HubError（利用者へそのまま表示できる日本語メッセージ）。例外以外の失敗は返さない
- 保存先は models/<作者>/<リポジトリ名>/（既存の get_gguf_models / find_mmproj_file がそのまま見つけられる配置）
"""
import datetime
import http.client
import json
import logging
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import gguf_meta

logger = logging.getLogger(__name__)

HF_BASE = "https://huggingface.co"
USER_AGENT = "LocalGGUFDesktop/1.0"
API_TIMEOUT = 15                    # 秒。検索・詳細・README
VERIFY_TIMEOUT = 8                  # 秒。認証バッジの確認（失敗してもバッジが付かないだけ）
DOWNLOAD_TIMEOUT = 30               # 秒。ダウンロード中の無通信がこれを超えたら再接続する
CHUNK_BYTES = 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_README_BYTES = 400_000
MAX_README_CHARS = 60_000
SEARCH_LIMIT = 40
MIN_FREE_MARGIN = 256 * 1024 ** 2   # 空き容量の余裕分
MAX_RETRIES = 4

# (表示名, API の sort 値)。"" は検索語がある場合は Hugging Face の関連度順
SORT_OPTIONS = [
    ("ベストマッチ", ""), ("ダウンロード数", "downloads"), ("いいね数", "likes"),
    ("最終更新", "lastModified"), ("トレンド", "trendingScore"),
]

_LIST_EXPAND = ("downloads", "likes", "lastModified", "pipeline_tag", "tags")
_VISION_PIPELINES = ("image-text-to-text", "image-to-text", "visual-question-answering")
_PREFERRED_QUANTS = ("Q4_K_M", "Q4_K_XL", "Q4_K_S", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0")


class HubError(Exception):
    """通信・取得の失敗（status は HTTP ステータス。通信自体の失敗は 0）"""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class DownloadCancelled(Exception):
    """利用者がダウンロードを中止した"""


# ---------------------------------------------------------------------------
# 表示用の整形
# ---------------------------------------------------------------------------
def format_size(n: float) -> str:
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024:.0f} KB"


def short_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if n >= 1_000:
        return f"{n / 1_000:.0f}K" if n >= 10_000 else f"{n / 1_000:.1f}K".replace(".0K", "K")
    return str(n)


def format_params(n: int) -> str:
    if n >= 1_000_000_000:
        v = n / 1_000_000_000
        return f"{v:.0f}B" if v >= 10 else f"{v:.1f}B".replace(".0B", "B")
    if n >= 1_000_000:
        return f"{n / 1_000_000:.0f}M"
    return str(n)


def relative_time_ja(iso: str, now: Optional[datetime.datetime] = None) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    sec = max(0.0, (now - dt).total_seconds())
    if sec < 3600:
        return "たった今" if sec < 60 else f"{int(sec // 60)}分前"
    if sec < 86400:
        return f"{int(sec // 3600)}時間前"
    days = int(sec // 86400)
    if days < 60:
        return f"{days}日前"
    if days < 730:
        return f"{days // 30}か月前"
    return f"{days // 365}年前"


# ---------------------------------------------------------------------------
# 通信
# ---------------------------------------------------------------------------
def _http_message(code: int) -> str:
    if code in (401, 403):
        return ("このモデルは Hugging Face へのログインや利用規約への同意が必要なため、"
                "アプリからは取得できません（gated モデル）。")
    if code == 404:
        return "Hugging Face 上に見つかりませんでした（削除または非公開になった可能性があります）。"
    if code == 429:
        return "アクセスが集中しています。しばらく待ってから再試行してください。"
    if code >= 500:
        return f"Hugging Face のサーバー側で問題が発生しています (HTTP {code})。時間をおいて再試行してください。"
    return f"Hugging Face から想定外の応答がありました (HTTP {code})。"


def _open(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = API_TIMEOUT):
    base = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    req = urllib.request.Request(url, headers={**base, **(headers or {})})
    try:
        return urllib.request.urlopen(req, timeout=timeout)  # nosec: URL は HF_BASE（https）から組み立てる
    except urllib.error.HTTPError as e:
        e.close()
        raise HubError(_http_message(e.code), e.code) from e
    except urllib.error.URLError as e:
        raise HubError("Hugging Face に接続できません。インターネット接続を確認してください。") from e
    except (OSError, http.client.HTTPException) as e:
        raise HubError(f"通信に失敗しました: {e}") from e


def _get_json(url: str, timeout: float = API_TIMEOUT) -> Any:
    started = time.monotonic()
    logger.info("HF 要求: %s", url)
    with _open(url, timeout=timeout) as resp:
        try:
            raw = resp.read(MAX_JSON_BYTES)
        except (OSError, http.client.HTTPException) as e:
            raise HubError(f"通信に失敗しました: {e}") from e
    logger.info("HF 応答: %d バイト / %.1f 秒", len(raw), time.monotonic() - started)
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise HubError("Hugging Face からの応答を解釈できませんでした。") from e


def _check_repo_id(repo_id: str) -> None:
    if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo_id or ""):
        raise HubError(f"リポジトリ名が不正です: {repo_id}")


def _quote(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


# ---------------------------------------------------------------------------
# データ型
# ---------------------------------------------------------------------------
@dataclass
class RepoSummary:
    repo_id: str
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    pipeline_tag: str = ""
    tags: List[str] = field(default_factory=list)

    @property
    def author(self) -> str:
        return self.repo_id.split("/")[0]

    @property
    def name(self) -> str:
        return self.repo_id.split("/")[-1]

    @property
    def maybe_vision(self) -> bool:
        return self.pipeline_tag in _VISION_PIPELINES or "image-text-to-text" in self.tags


@dataclass
class GgufFile:
    """ダウンロードできる 1 つのモデル（分割ファイルなら全シャードで 1 件）"""
    path: str                       # リポジトリ内のパス（分割なら先頭シャード）
    size: int                       # 全シャードの合計バイト数
    quant: str
    parts: List[Tuple[str, int]]    # [(パス, サイズ)]。単一ファイルなら 1 要素

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def is_split(self) -> bool:
        return len(self.parts) > 1


@dataclass
class RepoDetail:
    repo_id: str
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    pipeline_tag: str = ""
    tags: List[str] = field(default_factory=list)
    license: str = ""
    params: Optional[int] = None
    architecture: str = ""
    context_length: Optional[int] = None
    chat_template: Optional[str] = None
    files: List[GgufFile] = field(default_factory=list)
    mmprojs: List[GgufFile] = field(default_factory=list)

    @property
    def author(self) -> str:
        return self.repo_id.split("/")[0]

    @property
    def name(self) -> str:
        return self.repo_id.split("/")[-1]

    @property
    def supports_vision(self) -> bool:
        return bool(self.mmprojs) or self.pipeline_tag in _VISION_PIPELINES

    @property
    def supports_thinking(self) -> bool:
        """チャットテンプレートから判定（アプリ本体と同じ基準）。テンプレートを読めなければ False"""
        return gguf_meta.has_thinking_markers(self.chat_template)


@dataclass
class DownloadItem:
    repo_id: str
    rel_path: str
    dest: str
    size: int


# ---------------------------------------------------------------------------
# ファイル名の解釈
# ---------------------------------------------------------------------------
_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:IQ|Q)\d(?:_[A-Za-z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?)(?![A-Za-z0-9])", re.IGNORECASE
)
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.gguf$", re.IGNORECASE)


def quant_label(name: str) -> str:
    base = re.sub(r"\.gguf$", "", os.path.basename(name), flags=re.IGNORECASE)
    found = _QUANT_RE.findall(base)
    return found[-1].upper() if found else ""


def _group_files(entries: List[Tuple[str, int]]) -> List[GgufFile]:
    """分割ファイル（-00001-of-00003.gguf）を 1 件にまとめる。シャードが欠けているものは除外する"""
    out: List[GgufFile] = []
    shards: Dict[Tuple[str, int], Dict[int, Tuple[str, int]]] = {}
    for path, size in entries:
        m = _SHARD_RE.match(path)
        if m:
            shards.setdefault((m.group("stem"), int(m.group("total"))), {})[int(m.group("idx"))] = (path, size)
        else:
            out.append(GgufFile(path, size, quant_label(path), [(path, size)]))
    for (stem, total), parts in shards.items():
        if len(parts) != total or 1 not in parts:
            continue
        ordered = [parts[i] for i in sorted(parts)]
        out.append(GgufFile(ordered[0][0], sum(s for _, s in ordered), quant_label(stem), ordered))
    out.sort(key=lambda f: (f.size, f.path))
    return out


def recommended_index(files: List[GgufFile]) -> int:
    """既定で選ぶ量子化（品質とサイズのバランスが良い Q4_K_M を優先）"""
    for quant in _PREFERRED_QUANTS:
        for i, f in enumerate(files):
            if f.quant == quant:
                return i
    return 0


def pick_mmproj(mmprojs: List[GgufFile]) -> Optional[GgufFile]:
    """画像入力用の mmproj の既定: F16 > BF16 > 最小のもの"""
    for pattern in (r"(?<![a-z0-9])f16", r"bf16"):
        for m in mmprojs:
            if re.search(pattern, m.name.lower()):
                return m
    return min(mmprojs, key=lambda m: m.size) if mmprojs else None


# ---------------------------------------------------------------------------
# 検索・詳細・README
# ---------------------------------------------------------------------------
def _to_summary(item: Dict[str, Any]) -> Optional[RepoSummary]:
    repo_id = str(item.get("id") or item.get("modelId") or "")
    if not re.fullmatch(r"[\w.\-]+/[\w.\-]+", repo_id):
        return None
    tags = item.get("tags")
    return RepoSummary(
        repo_id=repo_id,
        downloads=int(item.get("downloads") or 0),
        likes=int(item.get("likes") or 0),
        last_modified=str(item.get("lastModified") or item.get("createdAt") or ""),
        pipeline_tag=str(item.get("pipeline_tag") or ""),
        tags=[str(t) for t in tags] if isinstance(tags, list) else [],
    )


def _list_models(params: List[Tuple[str, str]]) -> List[RepoSummary]:
    expand = [("expand[]", k) for k in _LIST_EXPAND]
    try:
        data = _get_json(f"{HF_BASE}/api/models?{urllib.parse.urlencode(params + expand)}")
    except HubError as e:
        if e.status != 400:
            raise
        data = _get_json(f"{HF_BASE}/api/models?{urllib.parse.urlencode(params)}")   # expand 非対応時の保険
    if not isinstance(data, list):
        raise HubError("Hugging Face からの応答を解釈できませんでした。")
    out = []
    for item in data:
        if isinstance(item, dict):
            summary = _to_summary(item)
            if summary:
                out.append(summary)
    return out


def _query_variants(query: str) -> List[str]:
    """検索語の候補。「gemma4」のように英字と数字がつながっていて見つからない場合に備え、「gemma-4」も試す"""
    variants = [query]
    spaced = re.sub(r"([A-Za-z])(\d)", r"\1-\2", query)
    if spaced != query:
        variants.append(spaced)
    return variants


def search_repos(query: str, sort: str = "", limit: int = SEARCH_LIMIT) -> List[RepoSummary]:
    """GGUF を含むリポジトリを検索する。検索語も並び順も無ければ、いま話題（トレンド）のモデル"""
    query = (query or "").strip()
    if not sort and not query:
        sort = "trendingScore"
    for variant in _query_variants(query):
        params = [("filter", "gguf"), ("limit", str(limit))]
        if variant:
            params.append(("search", variant))
        if sort:
            params += [("sort", sort), ("direction", "-1")]
        results = _list_models(params)
        if results:
            return results
    return []


def more_from_author(author: str, exclude: str = "", limit: int = 8) -> List[RepoSummary]:
    params = [("author", author), ("filter", "gguf"), ("sort", "downloads"), ("direction", "-1"),
              ("limit", str(limit + 1))]
    return [s for s in _list_models(params) if s.repo_id != exclude][:limit]


def get_repo(repo_id: str) -> RepoDetail:
    """リポジトリの詳細（GGUF ファイル一覧とサイズ・パラメータ数など）を取得する"""
    _check_repo_id(repo_id)
    data = _get_json(f"{HF_BASE}/api/models/{_quote(repo_id)}?blobs=true")
    if not isinstance(data, dict):
        raise HubError("Hugging Face からの応答を解釈できませんでした。")

    mains: List[Tuple[str, int]] = []
    mmprojs: List[Tuple[str, int]] = []
    for sib in data.get("siblings") or []:
        if not isinstance(sib, dict):
            continue
        path = str(sib.get("rfilename") or "")
        if not path.lower().endswith(".gguf") or "imatrix" in path.lower():
            continue
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        size = int(sib.get("size") or lfs.get("size") or 0)
        (mmprojs if "mmproj" in os.path.basename(path).lower() else mains).append((path, size))

    gguf = data.get("gguf") if isinstance(data.get("gguf"), dict) else {}
    card = data.get("cardData") if isinstance(data.get("cardData"), dict) else {}
    tags = [str(t) for t in data.get("tags") or []]
    lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "")
    if isinstance(lic, list):
        lic = ", ".join(str(x) for x in lic)
    total = gguf.get("total")
    ctx = gguf.get("context_length")
    template = gguf.get("chat_template")
    return RepoDetail(
        repo_id=repo_id,
        downloads=int(data.get("downloads") or 0),
        likes=int(data.get("likes") or 0),
        last_modified=str(data.get("lastModified") or ""),
        pipeline_tag=str(data.get("pipeline_tag") or ""),
        tags=tags,
        license=str(lic or ""),
        params=int(total) if isinstance(total, (int, float)) and total > 0 else None,
        architecture=str(gguf.get("architecture") or ""),
        context_length=int(ctx) if isinstance(ctx, (int, float)) and ctx > 0 else None,
        chat_template=template if isinstance(template, str) and template.strip() else None,
        files=_group_files(mains),
        mmprojs=[GgufFile(p, s, quant_label(p), [(p, s)]) for p, s in sorted(mmprojs)],
    )


_FRONT_MATTER_RE = re.compile(r"\A\s*---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
_CODE_SPLIT_RE = re.compile(r"(```.*?```|`[^`\n]+`)", re.DOTALL)


def clean_readme(text: str) -> str:
    """README を、アプリの Markdown 表示で読める形にする（YAML 見出し・HTML タグ・画像・リンク記法を除く）"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _FRONT_MATTER_RE.sub("", text, count=1)
    parts = _CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):          # 偶数番目がコード以外（コードは触らない）
        seg = parts[i]
        seg = re.sub(r"<!--.*?-->", "", seg, flags=re.DOTALL)
        seg = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", seg)
        seg = re.sub(r"\[\]\([^)]*\)", "", seg)
        seg = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", seg)
        seg = re.sub(r"</?[A-Za-z][^>\n]*>", "", seg)
        parts[i] = seg
    text = re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()
    if len(text) > MAX_README_CHARS:
        text = text[:MAX_README_CHARS].rstrip() + "\n\n…（長いため以降は省略しています。全文は Hugging Face で確認できます）"
    return text


def get_readme(repo_id: str) -> str:
    """README.md（整形済み）。無ければ空文字"""
    _check_repo_id(repo_id)
    try:
        with _open(f"{HF_BASE}/{_quote(repo_id)}/raw/main/README.md") as resp:
            raw = resp.read(MAX_README_BYTES + 1)
    except HubError as e:
        if e.status == 404:
            return ""
        raise
    except (OSError, http.client.HTTPException) as e:
        raise HubError(f"通信に失敗しました: {e}") from e
    return clean_readme(raw[:MAX_README_BYTES].decode("utf-8", "replace"))


# ---------------------------------------------------------------------------
# 保存先
# ---------------------------------------------------------------------------
def resolve_url(repo_id: str, rel_path: str) -> str:
    return f"{HF_BASE}/{_quote(repo_id)}/resolve/main/{_quote(rel_path)}"


def local_path(models_dir: str, repo_id: str, rel_path: str) -> str:
    """models/<作者>/<リポジトリ名>/<リポジトリ内パス>。models の外へ出るパスは拒否する"""
    _check_repo_id(repo_id)
    author, name = repo_id.split("/")
    parts = rel_path.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") or ":" in p for p in parts):
        raise HubError(f"不正なファイル名です: {rel_path}")
    root = os.path.abspath(models_dir)
    dest = os.path.abspath(os.path.join(root, author, name, *parts))
    if os.path.commonpath([root, dest]) != root:
        raise HubError(f"不正な保存先です: {rel_path}")
    return dest


def plan_downloads(models_dir: str, repo_id: str, gf: GgufFile, mmproj: Optional[GgufFile] = None) -> List[DownloadItem]:
    """ダウンロードするファイルの一覧。mmproj はモデル本体と同じフォルダへ、名前が mmproj- で始まるよう保存する
    （アプリは同じフォルダの mmproj-*.gguf を画像入力用として自動検出する）"""
    items = [DownloadItem(repo_id, p, local_path(models_dir, repo_id, p), s) for p, s in gf.parts]
    if mmproj is not None:
        base = os.path.basename(mmproj.path)
        if not base.startswith("mmproj-"):
            base = "mmproj-" + base
        items.append(DownloadItem(repo_id, mmproj.path, os.path.join(os.path.dirname(items[0].dest), base), mmproj.size))
    return items


def item_complete(item: DownloadItem) -> bool:
    try:
        return os.path.getsize(item.dest) == item.size if item.size else os.path.exists(item.dest)
    except OSError:
        return False


# ---------------------------------------------------------------------------
# ダウンロード
# ---------------------------------------------------------------------------
def _sleep_cancellable(seconds: float, is_cancelled: Callable[[], bool]) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if is_cancelled():
            raise DownloadCancelled()
        time.sleep(0.1)


def _check_disk_space(items: List[DownloadItem]) -> None:
    need = 0
    for it in items:
        if item_complete(it):
            continue
        part = it.dest + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        need += max(0, it.size - have)
    if not need:
        return
    probe = os.path.dirname(items[0].dest)
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if free < need + MIN_FREE_MARGIN:
        raise HubError(f"ディスクの空き容量が足りません（必要 {format_size(need)} / 空き {format_size(free)}）。")


def download_file(item: DownloadItem, on_progress: Callable[[int, int], None], is_cancelled: Callable[[], bool]) -> None:
    """1 ファイルをダウンロードする。途中の .part があれば続きから再開し、通信が切れたら自動で再接続する"""
    dest, part, expected = item.dest, item.dest + ".part", item.size
    if item_complete(item):
        on_progress(expected, expected)
        return
    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
    except OSError as e:
        raise HubError(f"保存先フォルダを作れません: {e}") from e
    url = resolve_url(item.repo_id, item.rel_path)
    failures = 0
    restarted = False
    while True:
        done = os.path.getsize(part) if os.path.exists(part) else 0
        if expected and done > expected:
            os.remove(part)
            done = 0
        if expected and done == expected:
            break
        try:
            resp = _open(url, {"Range": f"bytes={done}-"} if done else None, DOWNLOAD_TIMEOUT)
        except HubError as e:
            if e.status == 416 and done and not restarted:      # 続きの位置が不正: 最初からやり直す
                os.remove(part)
                restarted = True
                continue
            if e.status == 0 and failures < MAX_RETRIES - 1:    # 接続の失敗は再試行
                failures += 1
                _sleep_cancellable(2 * failures, is_cancelled)
                continue
            raise
        start = done
        read_error: Optional[Exception] = None
        with resp:
            status = getattr(resp, "status", None) or resp.getcode()
            if done and status != 206:       # サーバーが Range を無視した: 最初から書き直す
                done = 0
                start = 0
            length = resp.headers.get("Content-Length")
            total = expected or (done + int(length) if length and length.isdigit() else 0)
            try:
                f = open(part, "ab" if done else "wb")   # pylint: disable=consider-using-with
            except OSError as e:
                raise HubError(f"ファイルを書き込めません: {e}") from e
            with f:
                while True:
                    if is_cancelled():
                        raise DownloadCancelled()
                    try:
                        chunk = resp.read(CHUNK_BYTES)
                    except (OSError, http.client.HTTPException) as e:
                        read_error = e
                        break
                    if not chunk:
                        break
                    try:
                        f.write(chunk)
                    except OSError as e:
                        raise HubError(f"ディスクへ書き込めません（空き容量を確認してください）: {e}") from e
                    done += len(chunk)
                    on_progress(done, total)
        if read_error is None and (not total or done >= total):
            break
        if done > start:
            failures = 0                     # 進んでいる間は失敗回数に数えない
        failures += 1
        if failures >= MAX_RETRIES:
            raise HubError("通信が途切れました。しばらくしてから再度お試しください（続きから再開できます）。")
        logger.info("ダウンロードを再接続します (%s / %s): %s", failures, MAX_RETRIES, read_error)
        _sleep_cancellable(2 * failures, is_cancelled)
    size = os.path.getsize(part)
    if expected and size != expected:
        os.remove(part)
        raise HubError("ダウンロードしたファイルのサイズが一致しません。もう一度お試しください。")
    os.replace(part, dest)
    on_progress(size, size)


def download_items(items: List[DownloadItem], on_progress: Callable[[int, int], None],
                   is_cancelled: Callable[[], bool]) -> None:
    """複数ファイル（分割シャード・mmproj）を順にダウンロードする。on_progress(累計, 合計)"""
    if not items:
        return
    _check_disk_space(items)
    total = sum(i.size for i in items)
    base = 0
    for it in items:
        def report(done: int, _total: int, base: int = base) -> None:
            on_progress(base + done, total)
        download_file(it, report, is_cancelled)
        base += it.size


# ---------------------------------------------------------------------------
# 認証バッジ（Hugging Face が公式認証した組織）
# ---------------------------------------------------------------------------
_VERIFIED: Dict[str, bool] = {}     # {作者名: 認証済みか}。取得に成功したものだけを保存する


def cached_verified(author: str) -> Optional[bool]:
    """確認済みならその結果、未確認なら None"""
    return _VERIFIED.get(author)


def _check_verified(author: str) -> Tuple[str, Optional[bool]]:
    if not re.fullmatch(r"[\w.\-]+", author or ""):
        return author, False
    try:
        data = _get_json(f"{HF_BASE}/api/organizations/{_quote(author)}/overview", VERIFY_TIMEOUT)
    except HubError as e:
        return author, (False if e.status == 404 else None)      # 404 は個人アカウント。通信失敗は未確認のまま
    return author, bool(isinstance(data, dict) and data.get("isVerified"))


def fetch_verified(authors: List[str]) -> Dict[str, bool]:
    """作者ごとの「Hugging Face 認証済み組織か」を調べる（結果はキャッシュ）。調べられなかった作者は含めない"""
    unique = list(dict.fromkeys(authors))
    need = [a for a in unique if a not in _VERIFIED]
    if need:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for author, ok in pool.map(_check_verified, need):
                if ok is not None:
                    _VERIFIED[author] = ok
    return {a: _VERIFIED[a] for a in unique if a in _VERIFIED}