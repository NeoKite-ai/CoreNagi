"""RAG（資料検索）用の SQLite ストア（GUI 非依存・標準ライブラリ + NumPy）

- プロジェクトごとに 1 つの DB ファイル（app_data/rag/<project_id>.db）
- files / chunks / meta + 全文検索 chunks_fts（FTS5 の trigram。使えない環境では LIKE 検索で代替）
- ベクトルは L2 正規化済みの float16 を BLOB で保存（NumPy は llama-cpp-python の依存として通常入っている）
- 1 ファイル = 1 トランザクション。途中で止まっても、そのファイルの分が残らないだけで DB は壊れない
- 呼び出しごとに接続を開いて閉じる（スレッド間で接続を共有しない）
"""
import datetime
import logging
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1"
VECTOR_BATCH = 2048      # ベクトル検索で一度に読むチャンク数（メモリを抑えるため分割して走査する）


class RagError(Exception):
    """RAG の処理の失敗（利用者へそのまま表示できる日本語メッセージ）"""


@dataclass
class ChunkRow:
    """保存用: 1 チャンク"""
    heading: str
    text: str
    n_tokens: int
    embedding: bytes


@dataclass
class Chunk:
    """読み出し用: 1 チャンク（ファイル名つき）"""
    id: int
    file_id: int
    file: str
    seq: int
    heading: str
    text: str
    n_tokens: int


def _need_numpy() -> None:
    if np is None:
        raise RagError("NumPy が見つかりません。'pip install numpy' を実行してください。")


def to_blob(vec) -> bytes:
    _need_numpy()
    return np.asarray(vec, dtype=np.float16).tobytes()


# ---------------------------------------------------------------------------
# 接続・スキーマ
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL,
    n_chars INTEGER NOT NULL, added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    n_tokens INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id, seq);
"""
_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading, text, content='chunks', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, heading, text) VALUES (new.id, new.heading, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, heading, text) VALUES ('delete', old.id, old.heading, old.text);
END;
"""


def get_meta(conn: sqlite3.Connection) -> Dict[str, str]:
    return {k: v for k, v in conn.execute("SELECT key, value FROM meta")}


def set_meta(conn: sqlite3.Connection, **values: str) -> None:
    with conn:
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                         [(k, str(v)) for k, v in values.items()])


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    meta = get_meta(conn)
    if "fts" not in meta:
        try:
            conn.executescript(_FTS)
            fts = "trigram"
        except sqlite3.OperationalError as e:
            logger.info("FTS5 (trigram) を使えないため、LIKE 検索で代替します: %s", e)
            fts = "none"
        set_meta(conn, fts=fts, schema_version=SCHEMA_VERSION)


def _quarantine(path: str) -> None:
    try:
        os.replace(path, path + ".corrupted")
        logger.warning("壊れた RAG の DB を退避しました: %s.corrupted", path)
    except OSError as e:
        logger.error("RAG の DB の退避に失敗: %s", e)


def open_store(path: str) -> sqlite3.Connection:
    """DB を開く（無ければ作る）。壊れていれば退避して RagError"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(path, timeout=10)
        _init_schema(conn)
        return conn
    except sqlite3.DatabaseError as e:
        if conn is not None:
            conn.close()
        text = str(e).lower()
        if "malformed" in text or "not a database" in text:
            _quarantine(path)
            raise RagError("資料のインデックス（DB）が壊れていたため退避しました。RAG 用の資料を追加し直してください。") from e
        raise RagError(f"資料のインデックス（DB）を開けません: {e}") from e


# ---------------------------------------------------------------------------
# ファイル・チャンクの読み書き
# ---------------------------------------------------------------------------
def list_files(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT f.id, f.name, f.sha256, f.n_chars, COUNT(c.id), COALESCE(SUM(c.n_tokens), 0) "
        "FROM files f LEFT JOIN chunks c ON c.file_id = f.id GROUP BY f.id ORDER BY f.id"
    ).fetchall()
    return [{"id": r[0], "name": r[1], "sha256": r[2], "n_chars": r[3], "n_chunks": r[4], "n_tokens": r[5]}
            for r in rows]


def stats(conn: sqlite3.Connection) -> Tuple[int, int, int]:
    """(ファイル数, チャンク数, 合計トークン見積り)"""
    n_files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    n_chunks, tokens = conn.execute("SELECT COUNT(*), COALESCE(SUM(n_tokens), 0) FROM chunks").fetchone()
    return n_files, n_chunks, tokens


def read_summary(path: str) -> Optional[Dict[str, Any]]:
    """画面表示用の要約。DB が無ければ None。壊れていれば {"error": 理由}"""
    if not os.path.exists(path):
        return None
    try:
        with closing(open_store(path)) as conn:
            return {"files": list_files(conn), "meta": get_meta(conn), "error": ""}
    except RagError as e:
        return {"files": [], "meta": {}, "error": str(e)}


def set_embed_meta(conn: sqlite3.Connection, sig: str, dim: int, force: bool = False) -> None:
    meta = get_meta(conn)
    old_dim = meta.get("embed_dim")
    if old_dim and int(old_dim) != dim and not force and stats(conn)[0] > 0:
        raise RagError("既存のインデックスとベクトルの次元が違います。インデックスを再構築してください。")
    set_meta(conn, embed_sig=sig, embed_dim=dim)


def _delete_file(conn: sqlite3.Connection, file_id: int) -> None:
    conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM files WHERE id = ?", (file_id,))


def add_file(conn: sqlite3.Connection, name: str, sha256: str, n_chars: int, chunks: Sequence[ChunkRow]) -> int:
    """1 ファイルぶんを 1 トランザクションで保存する。同名のファイルがあれば置き換える"""
    with conn:
        for (old_id,) in conn.execute("SELECT id FROM files WHERE name = ?", (name,)).fetchall():
            _delete_file(conn, old_id)
        cur = conn.execute(
            "INSERT INTO files(name, sha256, n_chars, added_at) VALUES (?, ?, ?, ?)",
            (name, sha256, n_chars, datetime.datetime.now().isoformat(timespec="seconds")),
        )
        file_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks(file_id, seq, heading, text, n_tokens, embedding) VALUES (?, ?, ?, ?, ?, ?)",
            [(file_id, i, c.heading, c.text, c.n_tokens, c.embedding) for i, c in enumerate(chunks)],
        )
    return int(file_id or 0)


def delete_files(path: str, ids: Sequence[int]) -> None:
    with closing(open_store(path)) as conn:
        with conn:
            for file_id in ids:
                _delete_file(conn, int(file_id))
        if stats(conn)[0] == 0:
            with conn:
                conn.execute("DELETE FROM meta WHERE key IN ('embed_sig', 'embed_dim')")   # 空になれば別のモデルも使える
        try:
            conn.execute("VACUUM")
        except sqlite3.DatabaseError:
            pass


def file_pieces(conn: sqlite3.Connection, file_id: int) -> List[Tuple[str, str]]:
    """再構築用: ファイルのチャンクを元の順に (見出し, 本文) で返す"""
    return [(r[0], r[1]) for r in conn.execute(
        "SELECT heading, text FROM chunks WHERE file_id = ? ORDER BY seq", (file_id,))]


_CHUNK_SQL = ("SELECT c.id, c.file_id, f.name, c.seq, c.heading, c.text, c.n_tokens "
              "FROM chunks c JOIN files f ON f.id = c.file_id")


def fetch_chunks(conn: sqlite3.Connection, ids: Sequence[int]) -> Dict[int, Chunk]:
    out: Dict[int, Chunk] = {}
    ids = list(ids)
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        marks = ",".join("?" * len(part))
        for r in conn.execute(f"{_CHUNK_SQL} WHERE c.id IN ({marks})", part):
            out[r[0]] = Chunk(*r)
    return out


def neighbor(conn: sqlite3.Connection, file_id: int, seq: int) -> Optional[Chunk]:
    r = conn.execute(f"{_CHUNK_SQL} WHERE c.file_id = ? AND c.seq = ?", (file_id, seq)).fetchone()
    return Chunk(*r) if r else None


def all_chunks(conn: sqlite3.Connection) -> List[Chunk]:
    return [Chunk(*r) for r in conn.execute(f"{_CHUNK_SQL} ORDER BY c.file_id, c.seq")]


def head_tail_chunks(conn: sqlite3.Connection, head: int = 2, tail: int = 1) -> List[Chunk]:
    """各ファイルの冒頭 head 件と末尾 tail 件（全体の構成を把握させるため）"""
    out: List[Chunk] = []
    for file_id, n in conn.execute("SELECT file_id, COUNT(*) FROM chunks GROUP BY file_id ORDER BY file_id").fetchall():
        rows = conn.execute(f"{_CHUNK_SQL} WHERE c.file_id = ? AND (c.seq < ? OR c.seq >= ?) ORDER BY c.seq",
                            (file_id, head, n - tail)).fetchall()
        out.extend(Chunk(*r) for r in rows)
    return out


# ---------------------------------------------------------------------------
# 検索
# ---------------------------------------------------------------------------
def vector_search(conn: sqlite3.Connection, qvec, k: int) -> List[Tuple[int, float]]:
    """コサイン類似度の上位 k 件 [(chunk_id, score)]。全件を分割して走査する（メモリを使いすぎない）"""
    _need_numpy()
    q = np.asarray(qvec, dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm
    best: List[Tuple[float, int]] = []
    cur = conn.execute("SELECT id, embedding FROM chunks")
    while True:
        rows = cur.fetchmany(VECTOR_BATCH)
        if not rows:
            break
        try:
            mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), -1)
        except ValueError as e:
            raise RagError("インデックスのベクトルが壊れています。再構築してください。") from e
        if mat.shape[1] != q.shape[0]:
            raise RagError("インデックスと現在の埋め込みモデルでベクトルの次元が違います。インデックスを再構築してください。")
        scores = mat.astype(np.float32) @ q
        order = np.argsort(-scores)[:k]
        best.extend((float(scores[i]), int(rows[i][0])) for i in order)
        best.sort(reverse=True)
        del best[k:]
    return [(cid, score) for score, cid in best]


_TERM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-×/]*|[\u4e00-\u9fff々]+|[\u30a0-\u30ff]+")


def extract_terms(query: str) -> List[str]:
    """検索語の抜き出し（英数字の連なり・漢字の連なり・カタカナの連なり。2 文字以上）"""
    seen = set()
    out: List[str] = []
    for m in _TERM_RE.finditer(query or ""):
        term = m.group().strip("._-/")
        if len(term) < 2 or term.lower() in seen:
            continue
        seen.add(term.lower())
        out.append(term)
    return out[:16]


def _like_search(conn: sqlite3.Connection, terms: List[str], limit: int) -> List[int]:
    def esc(t: str) -> str:
        return t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    cond = " OR ".join("text LIKE ? ESCAPE '\\' OR heading LIKE ? ESCAPE '\\'" for _ in terms)
    params: List[str] = []
    for t in terms:
        params += [f"%{esc(t)}%"] * 2
    rows = conn.execute(f"SELECT id, heading || ' ' || text FROM chunks WHERE {cond} LIMIT 600", params).fetchall()
    scored = sorted(((-sum(len(t) for t in terms if t.lower() in body.lower()), cid) for cid, body in rows))
    return [cid for _, cid in scored[:limit]]


def keyword_search(conn: sqlite3.Connection, query: str, limit: int) -> List[List[int]]:
    """キーワード検索。順位つきの ID リストを最大 2 本返す（FTS5 の bm25 順 / 2 文字の語は LIKE）"""
    terms = extract_terms(query)
    if not terms:
        return []
    trigram = get_meta(conn).get("fts") == "trigram"
    lists: List[List[int]] = []
    long_terms = [t for t in terms if len(t) >= 3]
    if trigram and long_terms:
        match = " OR ".join('"%s"' % t.replace('"', '""') for t in long_terms[:12])
        try:
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (match, limit)
            ).fetchall()
            lists.append([r[0] for r in rows])
        except sqlite3.OperationalError as e:
            logger.warning("全文検索に失敗しました: %s", e)
    like_terms = [t for t in terms if len(t) < 3] if trigram else terms
    if like_terms:
        lists.append(_like_search(conn, like_terms[:8], limit))
    return [lst for lst in lists if lst]