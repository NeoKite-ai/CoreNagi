"""GGUF ファイルのヘッダ（メタデータ）だけを読む（GUI 非依存・追加ライブラリ不要）

- 重み（テンソル）は読まない。メタデータ部だけを走査するので数十 ms〜数百 ms で終わる
- 検出する値: アーキテクチャ名 / 学習時コンテキスト長 / レイヤー数 / 作者推奨のサンプリング値
- 読めない・壊れている場合は None を返す（呼び出し側は標準の範囲にフォールバックする）
"""
import logging
import os
import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

GGUF_MAGIC = b"GGUF"
MAX_KV_COUNT = 1_000_000          # 壊れたファイルで無限ループしないための上限
MAX_STRING_BYTES = 64 * 1024 * 1024
MAX_KEEP_ARRAY = 4096             # 値として保持する数値配列の最大要素数（レイヤーごとの head 数など）

# 値の型 ID → (struct フォーマット, バイト数)
_SCALARS = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_T_STRING = 8
_T_ARRAY = 9

# GGUF の general.sampling.* → アプリの設定キー（ファイルに無ければ単に何も出ない）
_RECOMMENDED_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.top_p": "top_p",
    "general.sampling.top_k": "top_k",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repeat_penalty",
}


# 埋め込み（検索用ベクトル）専用のアーキテクチャ
EMBEDDING_ARCHITECTURES = frozenset([
    "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert",
    "xlm-roberta", "eurobert",
])


@dataclass
class ModelMeta:
    architecture: Optional[str] = None
    n_ctx_train: Optional[int] = None
    n_layers: Optional[int] = None
    recommended: Dict[str, float] = field(default_factory=dict)
    kv_elems_per_token: Optional[int] = None   # 全レイヤー合計の K+V 要素数 / トークン（KV キャッシュの見積り用）
    chat_template: Optional[str] = None        # tokenizer.chat_template（Jinja2）。思考モデルの判定と思考オン/オフの制御に使う
    pooling_type: Optional[int] = None         # {arch}.pooling_type（0:なし 1:平均 2:CLS 3:末尾 4:ランク）。埋め込みモデルの判定に使う

    @property
    def supports_thinking(self) -> bool:
        """チャットテンプレートが思考（<think> / enable_thinking）を扱うモデルか"""
        return has_thinking_markers(self.chat_template)

    @property
    def is_embedding(self) -> bool:
        """埋め込み専用のモデルか（BERT 系のアーキテクチャ、または pooling_type が指定されたもの）"""
        if self.architecture in EMBEDDING_ARCHITECTURES:
            return True
        return isinstance(self.pooling_type, int) and self.pooling_type > 0

    @property
    def max_gpu_layers(self) -> Optional[int]:
        """n_gpu_layers に指定できる実質的な上限（llama.cpp は出力層も 1 層として数える）"""
        return self.n_layers + 1 if self.n_layers else None


# 思考モデルのテンプレートに現れる目印（"<think>" / "</think>" / enable_thinking 変数 / Gemma 4 の "<|channel>"）
THINKING_MARKERS = ("think>", "enable_thinking", "<|channel>")


def has_thinking_markers(template: Optional[str]) -> bool:
    return bool(template) and any(m in template for m in THINKING_MARKERS)  # type: ignore[arg-type]


class _GGUFError(Exception):
    pass


def _read(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise _GGUFError("ファイルが途中で終わっています")
    return data


def _read_u(f: BinaryIO, fmt: str, size: int) -> Any:
    return struct.unpack(fmt, _read(f, size))[0]


def _read_string(f: BinaryIO, len_fmt: str, len_size: int) -> str:
    n = _read_u(f, len_fmt, len_size)
    if n > MAX_STRING_BYTES:
        raise _GGUFError("文字列長が異常です")
    return _read(f, n).decode("utf-8", "replace")


def _skip_string(f: BinaryIO, len_fmt: str, len_size: int) -> None:
    n = _read_u(f, len_fmt, len_size)
    if n > MAX_STRING_BYTES:
        raise _GGUFError("文字列長が異常です")
    f.seek(n, os.SEEK_CUR)


def _read_value(f: BinaryIO, vtype: int, len_fmt: str, len_size: int, keep: bool) -> Any:
    """値を読む。keep=False のときは読み飛ばして None を返す（トークナイザの巨大配列対策）"""
    if vtype in _SCALARS:
        fmt, size = _SCALARS[vtype]
        return _read_u(f, fmt, size)
    if vtype == _T_STRING:
        if keep:
            return _read_string(f, len_fmt, len_size)
        _skip_string(f, len_fmt, len_size)
        return None
    if vtype == _T_ARRAY:
        elem_type = _read_u(f, "<I", 4)
        count = _read_u(f, len_fmt, len_size)
        if elem_type in _SCALARS:
            elem_fmt, elem_size = _SCALARS[elem_type]
            if keep and count <= MAX_KEEP_ARRAY:
                raw = _read(f, elem_size * count)
                return list(struct.unpack("<" + elem_fmt[1:] * count, raw))
            f.seek(elem_size * count, os.SEEK_CUR)
        elif elem_type == _T_STRING:
            for _ in range(count):
                _skip_string(f, len_fmt, len_size)
        elif elem_type == _T_ARRAY:
            for _ in range(count):
                _read_value(f, _T_ARRAY, len_fmt, len_size, False)
        else:
            raise _GGUFError(f"未知の配列要素型: {elem_type}")
        return None
    raise _GGUFError(f"未知の値の型: {vtype}")


def _kv_elems(found: Dict[str, Any], arch: str, n_layers: Optional[int]) -> Optional[int]:
    """1トークンあたり・全レイヤー合計の K+V 要素数。注意機構を持たない構造（Mamba 等）や読めない場合は None"""
    heads = found.get(f"{arch}.attention.head_count")
    kv_heads = found.get(f"{arch}.attention.head_count_kv", heads)
    if not n_layers or heads is None or kv_heads is None:
        return None

    def per_layer(v: Any) -> Optional[list]:
        if isinstance(v, list):
            return [int(x) for x in v] if len(v) == n_layers else None
        if isinstance(v, int) and not isinstance(v, bool):
            return [v] * n_layers
        return None

    h, kvh = per_layer(heads), per_layer(kv_heads)
    if h is None or kvh is None:
        return None
    klen = found.get(f"{arch}.attention.key_length")
    vlen = found.get(f"{arch}.attention.value_length")
    if not isinstance(klen, int):
        embd = found.get(f"{arch}.embedding_length")
        if not isinstance(embd, int) or max(h) <= 0:
            return None
        klen = embd // max(h)
    if not isinstance(vlen, int):
        vlen = klen
    total = sum(kvh) * (klen + vlen)
    return total if total > 0 else None


def _parse(path: str) -> ModelMeta:
    with open(path, "rb") as f:
        if _read(f, 4) != GGUF_MAGIC:
            raise _GGUFError("GGUF ファイルではありません")
        version = _read_u(f, "<I", 4)
        if version == 1:
            len_fmt, len_size = "<I", 4
            _read_u(f, "<I", 4)                      # tensor_count
            kv_count = _read_u(f, "<I", 4)
        elif version in (2, 3):
            len_fmt, len_size = "<Q", 8
            _read_u(f, "<Q", 8)                      # tensor_count
            kv_count = _read_u(f, "<Q", 8)
        else:
            raise _GGUFError(f"未対応の GGUF バージョン: {version}")
        if kv_count > MAX_KV_COUNT:
            raise _GGUFError("メタデータ数が異常です")

        found: Dict[str, Any] = {}
        arch: Optional[str] = None
        for _ in range(kv_count):
            key = _read_string(f, len_fmt, len_size)
            vtype = _read_u(f, "<I", 4)
            wanted = (
                key == "general.architecture"
                or key == "tokenizer.chat_template"
                or key in _RECOMMENDED_KEYS
                or key.endswith(".context_length")
                or key.endswith(".block_count")
                or key.endswith(".embedding_length")
                or key.endswith(".attention.head_count")
                or key.endswith(".attention.head_count_kv")
                or key.endswith(".attention.key_length")
                or key.endswith(".attention.value_length")
                or key.endswith(".pooling_type")
            )
            value = _read_value(f, vtype, len_fmt, len_size, wanted)
            if wanted and value is not None:
                found[key] = value
                if key == "general.architecture":
                    arch = str(value)

    meta = ModelMeta(architecture=arch)
    template = found.get("tokenizer.chat_template")
    if isinstance(template, str) and template.strip():
        meta.chat_template = template
    if arch:
        ctx = found.get(f"{arch}.context_length")
        layers = found.get(f"{arch}.block_count")
        if isinstance(ctx, int) and ctx > 0:
            meta.n_ctx_train = ctx
        if isinstance(layers, int) and layers > 0:
            meta.n_layers = layers
        pooling = found.get(f"{arch}.pooling_type")
        if isinstance(pooling, int) and not isinstance(pooling, bool):
            meta.pooling_type = pooling
    if arch:
        meta.kv_elems_per_token = _kv_elems(found, arch, meta.n_layers)
    for gguf_key, setting_key in _RECOMMENDED_KEYS.items():
        v = found.get(gguf_key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            meta.recommended[setting_key] = float(v)
    return meta


# {絶対パス: ((mtime_ns, size), ModelMeta または None)}
_cache: Dict[str, Tuple[Tuple[int, int], Optional[ModelMeta]]] = {}


def read_gguf_meta(path: str) -> Optional[ModelMeta]:
    """GGUF のヘッダから範囲情報を返す。失敗時は None。結果はファイルの更新時刻つきでキャッシュする"""
    try:
        st = os.stat(path)
    except OSError as e:
        logger.warning("GGUF を開けません (%s): %s", path, e)
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    cached = _cache.get(path)
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        meta: Optional[ModelMeta] = _parse(path)
    except (_GGUFError, OSError, struct.error) as e:
        logger.warning("GGUF メタデータを読めませんでした (%s): %s", path, e)
        meta = None
    _cache[path] = (stamp, meta)
    return meta

# ---------------------------------------------------------------------------
# ファイルの完全性検査（ダウンロードの途中切れ・別ファイルの取り違えを、llama.cpp に読ませる前に見つける）
# ---------------------------------------------------------------------------
# ggml のテンソル型 ID → (1 ブロックの要素数, 1 ブロックのバイト数)
_GGML_TYPE_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18),
}
MAX_TENSORS = 5_000_000


@dataclass
class IntegrityReport:
    ok: bool
    problem: str = ""                 # 利用者へそのまま見せられる日本語（ok のときは空）
    file_size: int = 0
    expected_min_size: int = 0        # ヘッダ（テンソル情報）が示す「少なくともこれだけ必要」なサイズ
    n_tensors: int = 0
    version: int = 0
    architecture: str = ""
    unknown_types: List[int] = field(default_factory=list)   # サイズを計算できなかったテンソル型（検査は下限のみ）


def _not_gguf_reason(head: bytes, size: int) -> str:
    if size == 0:
        return "ファイルが空（0 バイト）です。ダウンロードに失敗しています。"
    if head.startswith(b"version https://git-lfs"):
        return ("Git LFS のポインタ（数百バイトの文字ファイル）で、モデルの実体ではありません。"
                "git clone ではなく、アプリの Hugging Face 画面か resolve URL からダウンロードし直してください。")
    if head.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
        return "HTML ファイルです（ダウンロードがエラーページを保存した可能性があります）。再ダウンロードしてください。"
    return f"GGUF ファイルではありません（先頭 4 バイト = {head[:4]!r}）。別の形式のファイルか、壊れています。"


def check_integrity(path: str) -> IntegrityReport:
    """GGUF のヘッダとテンソル情報を読み、ファイルサイズが足りているか（途中で切れていないか）を調べる。

    重みは読まない。テンソル情報から「全テンソルを収めるのに必要な最小サイズ」を計算し、実サイズと比べる。
    """
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return IntegrityReport(False, f"ファイルを開けません: {e}")
    try:
        with open(path, "rb") as f:
            head = f.read(4)
            if head != GGUF_MAGIC:
                f.seek(0)
                return IntegrityReport(False, _not_gguf_reason(f.read(64), size), file_size=size)
            version = _read_u(f, "<I", 4)
            if version not in (2, 3):
                if version == 1:
                    return IntegrityReport(True, file_size=size, version=1)   # 古い v1 は検査を省略
                return IntegrityReport(False, f"未対応の GGUF バージョンです ({version})。", file_size=size, version=version)
            n_tensors = _read_u(f, "<Q", 8)
            kv_count = _read_u(f, "<Q", 8)
            if n_tensors > MAX_TENSORS or kv_count > MAX_KV_COUNT:
                return IntegrityReport(False, "ヘッダの値が異常です（ファイルが壊れています）。", file_size=size, version=version)
            alignment, arch = 32, ""
            for _ in range(kv_count):
                key = _read_string(f, "<Q", 8)
                vtype = _read_u(f, "<I", 4)
                keep = key in ("general.alignment", "general.architecture")
                value = _read_value(f, vtype, "<Q", 8, keep)
                if key == "general.alignment" and isinstance(value, int) and value > 0:
                    alignment = value
                elif key == "general.architecture" and isinstance(value, str):
                    arch = value
            tensors: List[Tuple[int, int, int]] = []     # (型, 要素数, データ領域内のオフセット)
            for _ in range(n_tensors):
                _skip_string(f, "<Q", 8)
                n_dims = _read_u(f, "<I", 4)
                if n_dims > 8:
                    raise _GGUFError("テンソルの次元数が異常です")
                elems = 1
                for _d in range(n_dims):
                    elems *= _read_u(f, "<Q", 8)
                ttype = _read_u(f, "<I", 4)
                offset = _read_u(f, "<Q", 8)
                tensors.append((ttype, elems, offset))
            data_start = (f.tell() + alignment - 1) // alignment * alignment
    except (_GGUFError, struct.error) as e:
        truncated = isinstance(e, struct.error) or "途中" in str(e)
        reason = ("ヘッダの途中でファイルが終わっています（ダウンロードが途中で切れています）" if truncated
                  else f"ヘッダが壊れています（{e}）")
        return IntegrityReport(False, reason + "。", file_size=size)
    except OSError as e:
        return IntegrityReport(False, f"ファイルを読めません: {e}", file_size=size)

    expected, unknown = data_start, []
    for ttype, elems, offset in tensors:
        sizes = _GGML_TYPE_SIZES.get(ttype)
        if sizes is None:
            if ttype not in unknown:
                unknown.append(ttype)
            expected = max(expected, data_start + offset)     # 型が未知: 開始位置までは必要、という下限だけ使う
            continue
        block, nbytes = sizes
        expected = max(expected, data_start + offset + (elems // block) * nbytes)
    report = IntegrityReport(True, file_size=size, expected_min_size=expected, n_tensors=len(tensors),
                             version=version, architecture=arch, unknown_types=unknown)
    if size < expected:
        pct = size * 100 // expected if expected else 0
        report.ok = False
        report.problem = (f"ファイルが途中で切れています（実サイズ {size:,} バイト / 必要 {expected:,} バイト以上。"
                          f"約 {pct}% しかありません）。ダウンロードが不完全です。")
    return report


# ---------------------------------------------------------------------------
# メモリ消費の見積り
# ---------------------------------------------------------------------------
OVERHEAD_BYTES = 300 * 1024 ** 2     # 計算用バッファなどの作業領域（概算）
KV_BYTES_PER_ELEM = 2                # llama-cpp-python の既定は f16 の KV キャッシュ
# 量子化タイプごとの 1 要素あたりのバイト数（ggml のブロック形式: 32 要素あたり q8_0=34B / q5_1=24B / q5_0=22B / q4_1=20B / q4_0=18B）
KV_TYPE_BYTES = {
    "": 2.0, "f16": 2.0,
    "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32,
}


def estimate_memory(
    meta: Optional[ModelMeta], file_size: int, n_ctx: int, n_gpu_layers: int,
    cache_type_k: str = "", cache_type_v: str = "", kv_on_gpu: bool = True,
) -> Dict[str, Any]:
    """RAM / VRAM 消費の概算（バイト）。重み + KV キャッシュ + 作業領域。

    - GPU に載るのはレイヤー比率ぶん（n_gpu_layers が負または全レイヤー以上なら全部）
    - KV キャッシュは（量子化を指定しなければ）f16・スライディングウィンドウ等の節約なしで計算するため、一部のモデルでは実際より大きめに出る
    - K / V の量子化は、K と V の次元が同じと仮定して両者の平均バイト数で近似する
    - kv_on_gpu=False（KV キャッシュを GPU へ置かない設定）なら、KV キャッシュは GPU オフロードの比率にかかわらず RAM に載るとして計算する
    - mmproj（画像入力）・OS・他のアプリは含まない
    """
    n_layers = meta.n_layers if meta else None
    if n_gpu_layers == 0:
        frac = 0.0
    elif n_gpu_layers < 0 or not n_layers or n_gpu_layers >= n_layers:
        frac = 1.0
    else:
        frac = n_gpu_layers / n_layers
    kv: Optional[int] = None
    if meta and meta.kv_elems_per_token:
        bytes_k = KV_TYPE_BYTES.get((cache_type_k or "").lower(), KV_BYTES_PER_ELEM)
        bytes_v = KV_TYPE_BYTES.get((cache_type_v or "").lower(), KV_BYTES_PER_ELEM)
        kv = int(meta.kv_elems_per_token * (bytes_k + bytes_v) / 2 * max(1, n_ctx))
    kv_val = kv or 0
    kv_gpu = kv_val * frac if kv_on_gpu else 0.0
    ram = file_size * (1.0 - frac) + (kv_val - kv_gpu) + (OVERHEAD_BYTES if frac == 0 else 0)
    vram = file_size * frac + kv_gpu + (OVERHEAD_BYTES if frac > 0 else 0)
    return {"weights": file_size, "kv": kv, "overhead": OVERHEAD_BYTES, "ram": ram, "vram": vram, "gpu_frac": frac}