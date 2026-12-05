"""RAG（資料検索）の分割・埋め込み・検索（GUI 非依存）

- 埋め込みモデルは「必要な間だけ」ロードし、終わったらすぐ解放する（常駐させない）
- インデックス作成: 読み込み → 分割 → 埋め込み（メモリ上で完結）→ 1 ファイル 1 トランザクションで保存
- 検索: 資料が小さければ全文を注入 / 大きければ ハイブリッド検索（ベクトル + キーワード）を RRF で統合
- 検索結果は「ユーザー発言の先頭」へ差し込む（システムプロンプトを毎回変えると KV キャッシュが無効になり遅くなるため）
- 埋め込みモデルの種類は問わない（GGUF のパスを受け取り、llama-cpp-python の embedding=True で動かす）
"""
import contextlib
import dataclasses
import gc
import hashlib
import inspect
import logging
import os
import re
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import attachments
import gguf_meta
import llm_engine
import rag_store
from rag_store import RagError

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

logger = logging.getLogger(__name__)

CHUNK_CHARS = 450             # 1 チャンクの目安の最大文字数
MIN_SECTION_CHARS = 80        # これより短い節は次の節へまとめる
EMBED_BATCH = 8               # 一度に埋め込むチャンク数
EMBED_N_CTX = 2048            # 埋め込みモデルのコンテキスト長の上限（小さいほどメモリが少ない）
RAG_MAX_CHARS = 3_000_000     # 1 ファイルから取り込む最大文字数
RAG_MAX_FILE_BYTES = 100 * 1024 * 1024
CONTEXT_RATIO = 0.35          # 資料の注入に使ってよい Ctx の割合
MIN_BUDGET, MAX_BUDGET = 300, 8000
RRF_K = 60
SUMMARY_RE = re.compile(r"要約|まとめ|概要|全体|全部|すべて|全て|一覧|目次|サマリ|総括|summar|overview|outline|tl;?dr", re.I)


# ---------------------------------------------------------------------------
# 接頭辞（モデルごとに決まった書式。モデル名から自動判定し、設定で上書きもできる）
# ---------------------------------------------------------------------------
def default_prefixes(model: str) -> Tuple[str, str]:
    """(クエリ用, 文書用) の接頭辞"""
    n = os.path.basename(model or "").lower()
    if re.search(r"(?<![a-z0-9])e5(?![a-z0-9])", n) or "intfloat" in n:
        return "query: ", "passage: "
    if "nomic" in n:
        return "search_query: ", "search_document: "
    if "embeddinggemma" in n:
        return "task: search result | query: ", "title: none | text: "
    if "qwen3-embedding" in n or "qwen3_embedding" in n:
        return "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ", ""
    if "bge-m3" in n:
        return "", ""
    if "bge" in n or "arctic-embed" in n:
        return "Represent this sentence for searching relevant passages: ", ""
    return "", ""


def resolve_prefixes(model: str, query_setting: str = "", doc_setting: str = "") -> Tuple[str, str]:
    """設定が空なら自動判定、'none' なら付けない、それ以外は設定のとおり"""
    auto_q, auto_d = default_prefixes(model)

    def pick(setting: str, auto: str) -> str:
        if not setting:
            return auto
        return "" if setting.strip().lower() == "none" else setting

    return pick(query_setting or "", auto_q), pick(doc_setting or "", auto_d)


def make_sig(embed_cfg: Dict[str, Any]) -> str:
    """インデックスと検索で埋め込みの条件が同じかを見る印（モデルと文書の接頭辞）"""
    return f"{embed_cfg.get('model', '')}|{embed_cfg.get('doc_prefix', '')}"


# ---------------------------------------------------------------------------
# 分割
# ---------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(\S.*?)\s*$")
_TABLE_RULE_RE = re.compile(r"^\s*\|[\s:|\-]+\|\s*$")
_SPLITTERS = (r"(?<=\n\n)", r"(?<=\n)", r"(?<=[。！？!?])", r"(?<=[、，,;；:：])", r"(?<=\s)")


def _split_pieces(text: str, size: int, level: int = 0) -> List[str]:
    """区切り（段落 → 行 → 文 → 読点 → 空白 → 文字数）の強い順に、size 以下になるまで細かくする"""
    if len(text) <= size:
        return [text]
    if level >= len(_SPLITTERS):
        return [text[i:i + size] for i in range(0, len(text), size)]
    parts = [p for p in re.split(_SPLITTERS[level], text) if p]
    if len(parts) <= 1:
        return _split_pieces(text, size, level + 1)
    out: List[str] = []
    for p in parts:
        out.extend(_split_pieces(p, size, level + 1) if len(p) > size else [p])
    return out


def _pack(pieces: List[str], size: int) -> List[str]:
    chunks: List[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur)
            cur = p
        else:
            cur += p
    if cur:
        chunks.append(cur)
    if len(chunks) > 1 and len(chunks[-1].strip()) < size // 4 and len(chunks[-2]) + len(chunks[-1]) <= int(size * 1.3):
        tail = chunks.pop()      # 注意: `chunks[-2] += chunks.pop()` は、pop の後で添字が評価されるため別のチャンクを壊す
        chunks[-1] += tail
    return chunks


def _sections(text: str) -> List[Tuple[str, str]]:
    """Markdown の見出しで節に分ける。(見出し, 本文)。見出し行は本文の先頭に残す。短い節は次の節へまとめる"""
    raw: List[Tuple[str, str]] = []
    heading, buf = "", []
    for line in text.split("\n"):
        m = _HEADING_RE.match(line)
        if m:
            if buf:
                raw.append((heading, "\n".join(buf)))
            heading, buf = m.group(1), [line]
        else:
            buf.append(line)
    if buf:
        raw.append((heading, "\n".join(buf)))
    merged: List[Tuple[str, str]] = []
    carry, carry_heading = "", ""
    for heading, body in raw:
        body = carry + body
        if len(body.strip()) < MIN_SECTION_CHARS:
            carry, carry_heading = body + "\n", heading
            continue
        carry = ""
        merged.append((heading, body))
    if carry.strip():
        if merged:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + carry)
        else:
            merged.append((carry_heading, carry))
    return merged


def split_document(text: str, size: int = CHUNK_CHARS) -> List[Tuple[str, str]]:
    """本文をチャンクに分ける。戻り値: [(見出し, 本文)]。本文は元の文章のまま（重なりなし）"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = "\n".join(ln for ln in text.split("\n") if not _TABLE_RULE_RE.match(ln))
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    out: List[Tuple[str, str]] = []
    for heading, body in _sections(text):
        for chunk in _pack(_split_pieces(body, size), size):
            chunk = chunk.strip()
            if chunk and re.search(r"\w", chunk):
                out.append((heading, chunk))
    return out


def doc_input(prefix: str, heading: str, text: str) -> str:
    """埋め込みへ渡す文章（見出しを足して文脈を補う）"""
    head = "" if (not heading or text.lstrip("# \t").startswith(heading)) else heading + "\n"
    return prefix + head + text


# ---------------------------------------------------------------------------
# 埋め込みモデル（使う間だけロードする）
# ---------------------------------------------------------------------------
class Embedder:
    """ロード済みの埋め込みモデルを包む。ベクトルは L2 正規化して返す"""

    def __init__(self, llm, query_prefix: str, doc_prefix: str):
        self.llm = llm
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._batch_ok = True

    @staticmethod
    def _vector(raw):
        a = np.asarray(raw, dtype=np.float32)
        if a.ndim == 2:          # プーリング無しのモデルはトークンごとのベクトルが返るので平均する
            a = a.mean(axis=0)
        if a.ndim != 1 or not np.isfinite(a).all():
            raise RagError("埋め込みの結果が不正です。このモデルは埋め込みに使えない可能性があります。")
        n = float(np.linalg.norm(a))
        return a / n if n > 0 else a

    def _embed_one(self, text: str):
        for _ in range(4):
            try:
                return self._vector(self.llm.embed([text])[0])
            except RagError:
                raise
            except Exception as e:  # pylint: disable=broad-exception-caught
                if len(text) < 40:
                    raise RagError(f"埋め込みに失敗しました: {e}") from e
                text = text[: len(text) // 2]    # 長すぎて入らない場合は短くして再試行
        raise RagError("埋め込みに失敗しました（入力が長すぎる可能性があります）。")

    def _embed_many(self, texts: List[str]):
        if self._batch_ok and len(texts) > 1:
            try:
                raw = self.llm.embed(texts)
                if len(raw) == len(texts):
                    return [self._vector(r) for r in raw]
            except RagError:
                raise
            except Exception:  # pylint: disable=broad-exception-caught
                logger.info("まとめての埋め込みに失敗したため、1 件ずつ処理します", exc_info=True)
            self._batch_ok = False
        return [self._embed_one(t) for t in texts]

    def embed_documents(self, pieces: List[Tuple[str, str]]):
        return self._embed_many([doc_input(self.doc_prefix, h, t) for h, t in pieces])

    def embed_query(self, query: str):
        return self._embed_one(self.query_prefix + query)


@contextlib.contextmanager
def open_embedder(embed_cfg: Dict[str, Any]) -> Iterator[Embedder]:
    """埋め込みモデルをロードし、with を抜けたらすぐ解放する"""
    if np is None:
        raise RagError("NumPy が見つかりません。'pip install numpy' を実行してください。")
    model = embed_cfg.get("model") or ""
    if not model:
        raise RagError("埋め込みモデルが未設定です。設定画面の「埋め込みモデル設定」で選んでください。")
    path = os.path.abspath(os.path.join(llm_engine.MODELS_DIR, model))
    if not os.path.isfile(path):
        raise RagError(f"埋め込みモデルのファイルが見つかりません:\n{path}")
    if llm_engine.Llama is None:
        raise RagError("llama-cpp-python がインストールされていません。")
    meta = gguf_meta.read_gguf_meta(path)
    if meta is not None and not meta.is_embedding:
        logger.warning("埋め込み用ではない可能性があるモデルです: %s (arch=%s)", model, meta.architecture)
    n_ctx = EMBED_N_CTX
    if meta is not None and meta.n_ctx_train:
        n_ctx = max(256, min(meta.n_ctx_train, EMBED_N_CTX))
    max_tokens = n_ctx                    # 1 回の入力の上限。モデルの学習長を超えると llama.cpp が abort する（プロセスごと終了）
    if meta is not None and meta.n_ctx_train:
        max_tokens = max(16, min(meta.n_ctx_train, n_ctx))
    kwargs: Dict[str, Any] = {
        "model_path": path, "embedding": True, "n_ctx": n_ctx, "n_batch": max_tokens,
        "n_threads": max(2, (os.cpu_count() or 4) // 2),     # PC の負荷を抑えるため半分のスレッドだけ使う
        "n_gpu_layers": -1 if embed_cfg.get("gpu") else 0, "verbose": False,
    }
    try:
        if "n_ubatch" in inspect.signature(llm_engine.Llama.__init__).parameters:
            kwargs["n_ubatch"] = max_tokens
    except (TypeError, ValueError):
        pass
    failure: Optional[Exception] = None
    llm = None
    with llm_engine.LOAD_LOCK:
        if embed_cfg.get("unload_gen"):
            llm_engine.unload_current_model()      # メモリ最優先: 生成モデルを先に解放する
        try:
            llm = llm_engine.Llama(**kwargs)
        except Exception as e:  # pylint: disable=broad-exception-caught
            failure = e
    if failure is not None:
        # 例外には理由が含まれない（llama.cpp のログにだけ出る）ため、別プロセスで原因を調べて利用者へ伝える
        if "failed to load" in str(failure).lower():
            reason = llm_engine.explain_load_failure(path, failure, full=True, gpu=bool(embed_cfg.get("gpu")))
        else:
            reason = llm_engine.parse_llm_exception(failure)
        raise RagError(f"埋め込みモデルのロードに失敗しました。\n\n{reason}") from failure
    try:
        yield Embedder(llm, embed_cfg.get("query_prefix", ""), embed_cfg.get("doc_prefix", ""))
    finally:
        with llm_engine.LOAD_LOCK:
            close = getattr(llm, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pylint: disable=broad-exception-caught
                    logger.exception("埋め込みモデルの close() に失敗しました")
            del llm
            gc.collect()


# ---------------------------------------------------------------------------
# インデックス作成
# ---------------------------------------------------------------------------
@dataclass
class IndexReport:
    added: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    cancelled: bool = False


ProgressFn = Callable[[str, int, int], None]


def _embed_pieces(emb: Embedder, name: str, pieces, done: int, total: int, cancelled, notify):
    """1 ファイルぶんを埋め込む。戻り値: (ベクトル一覧 | None（中止）, 累計)"""
    vectors: list = []
    for s in range(0, len(pieces), EMBED_BATCH):
        if cancelled():
            return None, done
        batch = pieces[s:s + EMBED_BATCH]
        vectors.extend(emb.embed_documents(batch))
        done += len(batch)
        notify(name, done, total)
    return vectors, done


def _rows(pieces, vectors) -> List[rag_store.ChunkRow]:
    return [rag_store.ChunkRow(h, t, attachments.estimate_tokens(t), rag_store.to_blob(v))
            for (h, t), v in zip(pieces, vectors)]


def index_paths(db_path: str, paths: List[str], embed_cfg: Dict[str, Any],
                is_cancelled: Optional[Callable[[], bool]] = None,
                on_progress: Optional[ProgressFn] = None) -> IndexReport:
    """ファイルを読み込み・分割・埋め込みして DB へ保存する"""
    cancelled = is_cancelled or (lambda: False)
    notify = on_progress or (lambda *_: None)
    report = IndexReport()
    sig = make_sig(embed_cfg)

    prepared: List[Dict[str, Any]] = []
    # 複数階層の同名ファイルが衝突しないよう、共通ルートからの相対パスを資料名にする。
    try:
        common_root = os.path.commonpath([os.path.abspath(p) for p in paths]) if paths else ""
        if common_root and os.path.isfile(common_root):
            common_root = os.path.dirname(common_root)
        if common_root and not os.path.isdir(common_root):
            common_root = os.path.dirname(common_root)
    except (ValueError, OSError):
        common_root = ""
    for path in paths:
        if cancelled():
            report.cancelled = True
            return report
        try:
            name = os.path.relpath(os.path.abspath(path), common_root) if common_root else os.path.basename(path)
        except ValueError:
            name = os.path.basename(path)
        notify(f"読み込み中: {name}", 0, 0)
        try:
            if attachments.is_image(path):
                raise attachments.AttachmentError("画像は RAG 用の資料にできません")
            att = attachments.read_attachment(path, max_chars=RAG_MAX_CHARS, max_bytes=RAG_MAX_FILE_BYTES)
        except attachments.AttachmentError as e:
            report.errors.append(f"・{name}: {e}")
            continue
        pieces = split_document(att.text)
        if not pieces:
            report.errors.append(f"・{name}: 検索できる本文がありません")
            continue
        if att.truncated:
            report.notes.append(f"・{name}: 大きいため先頭 {RAG_MAX_CHARS:,} 文字だけを対象にしました")
        if att.warning:
            report.notes.append(f"・{name}: {att.warning}")
        prepared.append({"name": name, "pieces": pieces, "n_chars": len(att.text),
                         "sha": hashlib.sha256(att.text.encode("utf-8")).hexdigest()})

    with closing(rag_store.open_store(db_path)) as conn:
        meta = rag_store.get_meta(conn)
        existing = {f["name"]: f for f in rag_store.list_files(conn)}
    if existing and meta.get("embed_sig") != sig:
        raise RagError("既存のインデックスは別の埋め込みモデル（または接頭辞）で作られています。先に「インデックスを再構築」してください。")

    todo = []
    for item in prepared:
        old = existing.get(item["name"])
        if old and old["sha256"] == item["sha"]:
            report.skipped.append(f"・{item['name']}: 内容が同じため、そのままにしました")
        else:
            todo.append(item)
    if not todo:
        return report

    total = sum(len(i["pieces"]) for i in todo)
    done = 0
    with open_embedder(embed_cfg) as emb:
        for item in todo:
            vectors, done = _embed_pieces(emb, item["name"], item["pieces"], done, total, cancelled, notify)
            if vectors is None:
                report.cancelled = True
                return report
            with closing(rag_store.open_store(db_path)) as conn:
                rag_store.set_embed_meta(conn, sig, len(vectors[0]))
                rag_store.add_file(conn, item["name"], item["sha"], item["n_chars"], _rows(item["pieces"], vectors))
            report.added.append(item["name"])
    return report


def rebuild(db_path: str, embed_cfg: Dict[str, Any],
            is_cancelled: Optional[Callable[[], bool]] = None,
            on_progress: Optional[ProgressFn] = None) -> IndexReport:
    """保存済みのチャンクを、現在の埋め込みモデルで作り直す。新しい DB ファイルへ書き、完成してから置き換える
    （途中で中止・失敗しても、元のインデックスはそのまま残る）"""
    cancelled = is_cancelled or (lambda: False)
    notify = on_progress or (lambda *_: None)
    report = IndexReport()
    tmp = db_path + ".rebuild"
    if os.path.exists(tmp):
        os.remove(tmp)
    sig = make_sig(embed_cfg)
    replaced = False
    try:
        with closing(rag_store.open_store(db_path)) as conn:
            files = rag_store.list_files(conn)
        if not files:
            return report
        total = sum(f["n_chunks"] for f in files)
        done = 0
        with open_embedder(embed_cfg) as emb:
            for f in files:
                with closing(rag_store.open_store(db_path)) as conn:
                    pieces = rag_store.file_pieces(conn, f["id"])
                vectors, done = _embed_pieces(emb, f["name"], pieces, done, total, cancelled, notify)
                if vectors is None:
                    report.cancelled = True
                    return report
                with closing(rag_store.open_store(tmp)) as dst:
                    rag_store.set_embed_meta(dst, sig, len(vectors[0]), force=True)
                    rag_store.add_file(dst, f["name"], f["sha256"], f["n_chars"], _rows(pieces, vectors))
                report.added.append(f["name"])
        os.replace(tmp, db_path)
        replaced = True
        return report
    finally:
        if not replaced and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 検索
# ---------------------------------------------------------------------------
@dataclass
class Retrieval:
    mode: str                      # "none" / "full" / "search" / "overview"
    context: str
    refs: List[Dict[str, str]]     # 画面表示・履歴保存用の参照資料 [{file, part, heading, text}]
    tokens: int = 0


def compute_budget(n_ctx: int, reserved_tokens: int = 0) -> int:
    """資料の注入に使えるトークン数（返答の予約・履歴・質問・共通資料の分を残す）"""
    base = int(n_ctx * CONTEXT_RATIO)
    room = n_ctx - reserved_tokens - max(256, min(1024, n_ctx // 4)) - 400
    return int(max(MIN_BUDGET, min(base, MAX_BUDGET, room)))


def plan(db_path: str, n_ctx: int, reserved_tokens: int = 0, auto_full: bool = True) -> Dict[str, Any]:
    """この条件で何をするか: mode は none（資料なし）/ full（全文注入）/ search（検索）"""
    if not os.path.exists(db_path):
        return {"mode": "none", "budget": 0, "tokens": 0}
    with closing(rag_store.open_store(db_path)) as conn:
        n_files, _, tokens = rag_store.stats(conn)
    budget = compute_budget(n_ctx, reserved_tokens)
    if n_files == 0:
        return {"mode": "none", "budget": budget, "tokens": 0}
    return {"mode": "full" if (auto_full and tokens <= budget) else "search", "budget": budget, "tokens": tokens}


def build_query(last: str, previous: str = "") -> str:
    """検索に使う文章。直前の質問が短い（「それはなぜ？」など）ときは、その前の質問も足して文脈を補う"""
    last = (last or "").strip()
    if len(last) < 40 and previous:
        return previous.strip()[:200] + " " + last
    return last


def _rrf(rankings: List[List[int]]) -> List[int]:
    """Reciprocal Rank Fusion: 順位だけで統合する（スコアの尺度の違いを気にしなくてよい）"""
    score: Dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(score, key=lambda c: -score[c])


def _snippet(text: str, n: int = 160) -> str:
    one = re.sub(r"\s+", " ", text).strip()
    return one if len(one) <= n else one[:n - 1] + "…"


def _assemble(mode: str, candidates: List[rag_store.Chunk], budget: int, files: List[Dict[str, Any]]) -> Retrieval:
    """優先順の候補を予算内に詰め、資料名つきの文章にする"""
    chosen: List[rag_store.Chunk] = []
    used = 0
    if mode == "full":
        chosen, used = list(candidates), sum(c.n_tokens + 12 for c in candidates)
    else:
        for c in candidates:
            cost = c.n_tokens + 12
            if chosen and used + cost > budget:
                continue
            if not chosen and cost > budget:
                c = dataclasses.replace(c, text=c.text[:max(100, budget - 12)], n_tokens=budget - 12)
                cost = budget
            chosen.append(c)
            used += cost
    chosen.sort(key=lambda c: (c.file_id, c.seq))

    passages: List[Dict[str, Any]] = []     # 連続したチャンクは 1 つの引用にまとめる
    for c in chosen:
        last = passages[-1] if passages else None
        if last and last["file_id"] == c.file_id and last["last"] + 1 == c.seq:
            last["last"] = c.seq
            last["texts"].append(c.text)
            last["heading"] = last["heading"] or c.heading
        else:
            passages.append({"file_id": c.file_id, "file": c.file, "first": c.seq, "last": c.seq,
                             "heading": c.heading, "texts": [c.text]})

    refs: List[Dict[str, str]] = []
    blocks: List[str] = []
    for n, p in enumerate(passages, 1):
        text = "\n".join(p["texts"])
        if mode == "full":
            part, label = "全文", p["file"]
        else:
            part = f"部分 {p['first'] + 1}" if p["first"] == p["last"] else f"部分 {p['first'] + 1}–{p['last'] + 1}"
            label = f"{p['file']}" + (f" › {p['heading']}" if p["heading"] else "") + f"（{part}）"
        blocks.append(f"[資料{n}: {label}]\n{text}")
        refs.append({"file": p["file"], "part": part, "heading": p["heading"],
                     "text": "" if mode == "full" else _snippet(text)})

    ask = ("これはユーザーが参考として渡した資料であり、完全に正しいとも、質問の答えがすべて書かれているとも限りません。"
           "資料の内容をそのまま繰り返すだけの回答は避け、資料を踏まえた上で、あなた自身の知識と推論により、"
           "資料に書かれていない分析・助言・改善点・代替案まで踏み込んでください。資料の誤り・矛盾・不足があれば指摘してください。"
           "文章・コード・設計などの作成を頼まれた場合は、資料を写すのではなく、資料の方針・形式・ルールを参考にして、"
           "新しい成果物を実際に作成してください。"
           "資料から引用・要約した部分には資料名を添え、あなた自身の知識による部分と区別してください。")
    if mode == "full":
        intro = f"以下は、このプロジェクトの検索用資料の全文です。{ask}"
    elif mode == "overview":
        listing = "、".join(f"{f['name']}（{f['n_chunks']}部分）" for f in files)
        intro = (f"このプロジェクトの検索用資料: {listing}\n以下は、各資料の冒頭・末尾と、質問に関連する部分の抜粋です"
                 f"（全体ではありません）。{ask}")
    else:
        intro = f"以下は、このプロジェクトの検索用資料から、質問に関連する部分を検索して取り出したものです（資料の一部であり、全体ではありません）。{ask}"
    return Retrieval(mode, intro + "\n\n" + "\n\n".join(blocks), refs, used)


def retrieve(db_path: str, embed_cfg: Dict[str, Any], query: str, n_ctx: int, top_k: int = 6,
             auto_full: bool = True, reserved_tokens: int = 0,
             is_cancelled: Optional[Callable[[], bool]] = None) -> Retrieval:
    """質問に使う資料の抜粋を作る。資料が無ければ mode="none"。

    埋め込みモデルのロードは、質問をベクトルにする間だけ（終わったらすぐ解放してから DB を検索する）
    """
    cancelled = is_cancelled or (lambda: False)
    none = Retrieval("none", "", [])
    if not os.path.exists(db_path):
        return none
    with closing(rag_store.open_store(db_path)) as conn:
        n_files, _, total = rag_store.stats(conn)
        if n_files == 0:
            return none
        budget = compute_budget(n_ctx, reserved_tokens)
        files = rag_store.list_files(conn)
        if auto_full and total <= budget:
            return _assemble("full", rag_store.all_chunks(conn), budget, files)
        if rag_store.get_meta(conn).get("embed_sig") != make_sig(embed_cfg):
            raise RagError("資料のインデックスが、現在の埋め込みモデル（または接頭辞）と一致していません。"
                           "プロジェクト設定の「RAG 用の資料」で「インデックスを再構築」してください。")
        if cancelled():
            return none
        with open_embedder(embed_cfg) as emb:
            qvec = emb.embed_query(query)
        if cancelled():
            return none
        k = max(top_k * 4, 20)
        vec_ids = [cid for cid, _ in rag_store.vector_search(conn, qvec, k)]
        fused = _rrf([vec_ids] + rag_store.keyword_search(conn, query, k))[:top_k]

        overview = bool(SUMMARY_RE.search(query))
        order: List[rag_store.Chunk] = []
        seen = set()

        def add(c: Optional[rag_store.Chunk]) -> None:
            if c is not None and c.id not in seen:
                seen.add(c.id)
                order.append(c)

        if overview:
            for c in rag_store.head_tail_chunks(conn, 2, 1):
                add(c)
        hits = rag_store.fetch_chunks(conn, fused)
        for cid in fused:
            add(hits.get(cid))
        for cid in fused[:2]:                      # 上位 2 件は前後のチャンクも足して文脈を補う（予算が余れば）
            c = hits.get(cid)
            if c is not None:
                add(rag_store.neighbor(conn, c.file_id, c.seq + 1))
                add(rag_store.neighbor(conn, c.file_id, c.seq - 1))
        return _assemble("overview" if overview else "search", order, budget, files)


def inject_context(messages: List[Dict[str, Any]], context: str) -> List[Dict[str, Any]]:
    """最後のユーザー発言の先頭へ資料の抜粋を差し込んだコピーを返す（元の履歴は変更しない）"""
    out = list(messages)
    if not context:
        return out
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            out[i] = dict(out[i], content=context + "\n\n---\nユーザーの入力:\n" + str(out[i].get("content", "")))
            break
    return out