import base64
import codecs
import contextlib
import datetime
import gc
import inspect
import logging
import mimetypes
import os
import random
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

try:
    from jinja2.sandbox import ImmutableSandboxedEnvironment   # llama-cpp-python の依存なので通常は入っている
except ImportError:
    ImmutableSandboxedEnvironment = None

import gguf_meta
import model_probe

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """モデルのロードに失敗した場合のカスタム例外"""


class InferenceError(Exception):
    """推論処理中にエラーが発生した場合のカスタム例外"""


# 分割 GGUF（xxx-00001-of-00003.gguf）。llama.cpp は先頭シャードを開けば残りを自動で読むため、一覧には先頭だけを出す
_SHARD_RE = re.compile(r"-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)

# 相対パスによるOS不整合を防ぐため絶対パスで正規化
MODELS_DIR = os.path.abspath("models")

# 生成パラメータの既定値（UI から config として上書きされる）
DEFAULT_CONFIG: Dict[str, Any] = {
    "n_ctx": 4096,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.1,
    "n_gpu_layers": 0,      # 0: CPUのみ / -1: 全レイヤーGPU / N: 先頭Nレイヤーを GPU へ
    "use_vision": False,    # True で mmproj を読み込み画像入力を有効化
    "cache_type_k": "",     # "": 変更しない(f16) / "q8_0" 等: K キャッシュを量子化
    "cache_type_v": "",     # 同上（V キャッシュ。量子化には Flash Attention が必要なため自動で有効にする）
    "system_prompt": "",
    "enable_thinking": True,    # 思考モデルで True なら思考してから回答 / False なら思考を省略（思考モデル以外では無視）
    "max_think_tokens": 0,      # 思考に使える最大トークン数。0 は無制限（超えたら思考を打ち切って回答へ移る）
    # --- 詳細設定（設定画面のモデル別既定値でのみ変更する。チャットごとの上書きはできない）---
    "n_threads": 0,             # CPU スレッド数。0: 自動（論理コア数）
    "n_batch": 512,             # 評価（プロンプト処理）バッチサイズ
    "n_ubatch": 512,            # 物理バッチサイズ
    "rope_freq_base": 0,        # RoPE 周波数ベース。0: モデルの値
    "rope_freq_scale": 0.0,     # RoPE 周波数スケール。0: モデルの値
    "offload_kqv": True,        # KV キャッシュを GPU メモリに置く（GPU オフロード時のみ意味がある）
    "use_mlock": False,         # モデルをメモリに固定する（スワップアウトされない代わりに常に RAM を占有する）
    "use_mmap": True,           # mmap でモデルを読み込む
    "flash_attn": False,        # Flash Attention（V キャッシュの量子化では自動で有効になる）
    "seed": -1,                 # 乱数シード。-1: 毎回ランダム
    "reasoning_budget_message": "",   # 思考が上限に達したとき、思考の末尾へ差し込む文。空: 既定の文
    "chat_template": "",        # チャットテンプレート（Jinja2）。空: モデル内蔵のものを使う
}

# 詳細設定のうち、モデルのロード時に決まる（変えると再ロードが必要な）もの
LOAD_OPTION_KEYS = (
    "n_threads", "n_batch", "n_ubatch", "rope_freq_base", "rope_freq_scale",
    "offload_kqv", "use_mlock", "use_mmap", "flash_attn",
)

# 自動切り詰め用の見積り定数
PER_MESSAGE_OVERHEAD = 12      # チャットテンプレートの装飾分(概算)
IMAGE_TOKEN_ESTIMATE = 600     # 画像1枚あたりのトークン概算（モデルにより異なる）

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# 思考が上限に達したときに、思考の末尾へ差し込んで強制的に閉じる文
DEFAULT_BUDGET_MESSAGE = "I've used up my thinking budget, so I'll answer now."
THINK_LIMIT_TEXT = f"\n\n{DEFAULT_BUDGET_MESSAGE}\n</think>\n\n"

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_STRAY_THINK_END_RE = re.compile(r"^.*?</think>", re.DOTALL)

# KV キャッシュの量子化タイプ → ggml_type の値（列挙値は固定。llama_cpp に定数が無い版でも使えるよう直接持つ）
CACHE_TYPES: Dict[str, int] = {"q8_0": 8, "q5_1": 7, "q5_0": 6, "q4_1": 3, "q4_0": 2}

# ロード / アンロードを直列化する（先読みスレッドと推論スレッドが同時にロードしないため）
_load_lock = threading.RLock()
LOAD_LOCK = _load_lock   # 埋め込みモデルのロード（rag_index）も同じ鍵で直列化する

# --- グローバルモデルキャッシュ (単一モデル常駐 & 動的切替用) ---
_loaded_model = None
_loaded_model_path = None
_loaded_n_ctx = None
_loaded_n_gpu_layers = None
_loaded_vision = None
_loaded_kv = None   # (cache_type_k, cache_type_v)
_loaded_opts = None   # load_options() を並べ替えた tuple（スレッド数・バッチ・RoPE・mmap など）


def load_options(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """設定（config 辞書）から、ロード時に効く詳細設定だけを取り出して型をそろえる。欠けている項目は既定値"""
    src = cfg or {}

    def get(key: str) -> Any:
        value = src.get(key, DEFAULT_CONFIG[key])
        return DEFAULT_CONFIG[key] if value is None else value

    return {
        "n_threads": max(0, int(get("n_threads"))),
        "n_batch": max(1, int(get("n_batch"))),
        "n_ubatch": max(1, int(get("n_ubatch"))),
        "rope_freq_base": max(0, int(get("rope_freq_base"))),
        "rope_freq_scale": round(max(0.0, float(get("rope_freq_scale"))), 4),
        "offload_kqv": bool(get("offload_kqv")),
        "use_mlock": bool(get("use_mlock")),
        "use_mmap": bool(get("use_mmap")),
        "flash_attn": bool(get("flash_attn")),
    }


def _opts_key(options: Optional[Dict[str, Any]]) -> tuple:
    return tuple(sorted(load_options(options).items()))


def _extra_llama_kwargs(opts: Dict[str, Any]) -> Dict[str, Any]:
    """既定値と異なる詳細設定だけを Llama(...) へ渡す引数にする（既定のままなら llama-cpp-python の版に依存しない）"""
    extra: Dict[str, Any] = {}
    if opts["n_threads"] > 0:
        extra["n_threads"] = opts["n_threads"]
        extra["n_threads_batch"] = opts["n_threads"]
    if opts["n_batch"] != 512:
        extra["n_batch"] = opts["n_batch"]
    if opts["n_ubatch"] != 512:
        extra["n_ubatch"] = min(opts["n_ubatch"], opts["n_batch"])
    if opts["rope_freq_base"] > 0:
        extra["rope_freq_base"] = float(opts["rope_freq_base"])
    if opts["rope_freq_scale"] > 0:
        extra["rope_freq_scale"] = float(opts["rope_freq_scale"])
    if not opts["offload_kqv"]:
        extra["offload_kqv"] = False
    if opts["use_mlock"]:
        extra["use_mlock"] = True
    if not opts["use_mmap"]:
        extra["use_mmap"] = False
    if opts["flash_attn"]:
        extra["flash_attn"] = True
    return extra


def is_any_model_loaded() -> bool:
    """何らかのモデルがメモリ上にあるか（設定が違っていても True）"""
    return _loaded_model is not None


def loaded_model_name() -> str:
    return os.path.basename(_loaded_model_path) if _loaded_model_path else ""


def gpu_offload_supported() -> Optional[bool]:
    """インストール済みの llama-cpp-python が GPU オフロード対応ビルドか。True / False、判定できなければ None"""
    if Llama is None:
        return None
    try:
        from llama_cpp import llama_cpp as low   # pylint: disable=import-outside-toplevel
        return bool(low.llama_supports_gpu_offload())
    except Exception:  # pylint: disable=broad-exception-caught
        return None


# GPU 対応ビルドでないのに GPU Layers が指定されたときに、利用者へ見せる案内文
GPU_BUILD_HELP = (
    "GPU を使うには、GPU 対応ビルドの llama-cpp-python が必要です（現在は CPU のみのビルドです）。\n\n"
    "Windows での例（PowerShell。事前に Visual Studio Build Tools と CMake が必要です）:\n"
    "  NVIDIA の GPU (CUDA):        $env:CMAKE_ARGS = '-DGGML_CUDA=on'\n"
    "  AMD・Intel の GPU (Vulkan):  $env:CMAKE_ARGS = '-DGGML_VULKAN=on'   （Vulkan SDK が必要）\n"
    "  続けて:  pip install llama-cpp-python --force-reinstall --no-cache-dir\n\n"
    "ビルドが終わったら、アプリを再起動してください。"
)


@contextlib.contextmanager
def _progress_hook(callback: Optional[Callable[[float], None]]):
    """ロード中だけ、llama.cpp の progress_callback（0.0〜1.0）を callback へ中継する。

    Llama.__init__ は llama_cpp.llama_cpp.llama_model_default_params() で作ったパラメータをそのままロードに使うので、
    その戻り値へコールバックを差し込む。差し込めない版・環境では何もしない（進捗が出ないだけでロードは通常どおり行う）。
    ロードは _load_lock の中で直列化されているため、差し替えは同時に 1 箇所だけ。
    """
    if callback is None:
        yield
        return
    try:
        from llama_cpp import llama_cpp as low   # pylint: disable=import-outside-toplevel
        original = low.llama_model_default_params

        def _on_progress(progress, _user_data):
            try:
                callback(float(progress))
            except Exception:  # pylint: disable=broad-exception-caught
                pass    # False を返すとロードが中断されるため、必ず True を返す
            return True

        c_callback = low.llama_progress_callback(_on_progress)   # ロード完了まで参照を保持する
    except Exception:  # pylint: disable=broad-exception-caught
        logger.info("ロード進捗のフックを設定できませんでした（進捗表示なしで続行）", exc_info=True)
        yield
        return

    def patched():
        params = original()
        params.progress_callback = c_callback
        return params

    low.llama_model_default_params = patched
    try:
        yield
    finally:
        low.llama_model_default_params = original


def supports_thinking(model_rel_path: str) -> bool:
    """GGUF のチャットテンプレートから、思考（<think>）を扱うモデルかを判定する（重みはロードしない）"""
    if not model_rel_path:
        return False
    meta = gguf_meta.read_gguf_meta(os.path.abspath(os.path.join(MODELS_DIR, model_rel_path)))
    return bool(meta and meta.supports_thinking)


def parse_llm_exception(e: Exception) -> str:
    """例外の内容から原因（OOM、パス異常、設定過大など）を判定し、ユーザー向けのアドバイスを作成する"""
    err_str = str(e)
    err_lower = err_str.lower()

    if any(k in err_lower for k in ["bad_alloc", "out of memory", "failed to allocate", "cuda error", "ggml_backend"]):
        return (
            "【GPU / RAM メモリ不足エラー】\n"
            "モデルの要求メモリがシステムの空き容量を超過しました。\n\n"
            "■ 具体的な対処方法:\n"
            "1. Ctx (コンテキスト長) の設定値を現在の半分以下に減らしてください (例: 8192 → 4096)。\n"
            "2. GPU Layers を減らしてください (VRAM不足の場合。0 で CPU のみ)。\n"
            "3. ブラウザや他のメモリ消費の大きいアプリケーションを終了してVRAM/RAMを空けてください。\n"
            "4. よりサイズの小さいモデルや、量子化レベルの高い（Q4_K_Mなど）モデルに変更してください。\n"
            "5. Vision をオンにしている場合は、オフにして試してください。"
        )
    if any(k in err_lower for k in ["flash_attn", "flash attn", "flash attention", "v cache", "type_k", "type_v"]):
        return (
            "【KV キャッシュ量子化エラー】\n"
            "KV キャッシュの量子化設定が、お使いの環境またはモデルで使えない可能性があります。\n\n"
            "■ 対処方法:\n"
            "1. V キャッシュの量子化チェックを外してください (V の量子化には Flash Attention が必要です)。\n"
            "2. 量子化タイプを Q8_0 に変更してください。\n"
            "3. 両方のチェックを外して標準 (f16) に戻してください。\n"
            "4. 'pip install -U llama-cpp-python' で更新してください。"
        )
    if any(k in err_lower for k in ["context length", "context window", "n_ctx", "exceeds"]):
        return (
            "【コンテキスト長超過エラー】\n"
            "入力テキストが指定された Ctx (コンテキスト長) を超えています。\n\n"
            "■ 対処方法:\n"
            "1. Ctx の値を増やして再ロードしてください (例: 2048 → 4096/8192)。\n"
            "2. 新しいチャットを作成して、これまでの会話履歴をリセットしてください。"
        )
    if "failed to load" in err_lower or "invalid model" in err_lower:
        return (
            "【モデルの読み込み失敗】\n"
            "llama.cpp がモデルを読み込めませんでした。この例外には理由が含まれていません（理由は llama.cpp のログにだけ出ます）。\n\n"
            "■ 考えられる原因:\n"
            "1. ダウンロードの途中切れ・ファイル破損\n"
            "2. llama-cpp-python が古く、このモデルのアーキテクチャ・トークナイザーに未対応\n"
            "3. メモリ（RAM / VRAM）不足\n"
            "4. ファイルが他のソフトに使われている・パスの問題"
        )

    return f"【詳細エラー内容】\n{err_str}\n\n一時的なエラーの可能性があります。設定を見直して再試行してください。"


def explain_load_failure(model_path: str, exc: Exception, full: bool = True, gpu: bool = False) -> str:
    """モデルのロード失敗の原因を調べ、利用者向けの文章にする（別プロセスで試し読みするため数秒かかることがある）。

    調べられなかった・原因が分からなかった場合は、従来の parse_llm_exception の文章を添える。
    """
    generic = parse_llm_exception(exc)
    try:
        diag = model_probe.diagnose(model_path, full=full, gpu=gpu)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("ロード失敗の診断中に例外が発生しました")
        return generic
    logger.error("モデルのロード失敗を診断しました (%s): code=%s summary=%s\n%s",
                 model_path, diag.code, diag.summary, diag.log[-6000:] or "\n".join(diag.lines))
    if diag.code in ("unknown", "probe_ok") or not diag.advice:
        return diag.text() + "\n\n" + generic
    return diag.text()


def get_gguf_models(include_embedding: bool = False) -> List[str]:
    """
    models/ ディレクトリ内（サブフォルダ含む）のメイン .gguf モデルファイル一覧を相対パスで取得する
    ※ mmproj (プロジェクターファイル) は除外。埋め込み専用モデルは、include_embedding=True のときだけ含める
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    gguf_files = []
    for root, _, files in os.walk(MODELS_DIR):
        for file in files:
            if file.endswith(".gguf") and not file.startswith("mmproj-"):
                shard = _SHARD_RE.search(file)
                if shard and int(shard.group(1)) != 1:
                    continue
                full_path = os.path.abspath(os.path.join(root, file))
                if not include_embedding:
                    meta = gguf_meta.read_gguf_meta(full_path)
                    if meta is not None and meta.is_embedding:
                        continue   # 埋め込み専用モデルはチャット用の一覧に出さない（RAG の設定画面から選ぶ）
                rel_path = os.path.relpath(full_path, MODELS_DIR)
                gguf_files.append(rel_path.replace("\\", "/"))

    return sorted(gguf_files)


def find_mmproj_file(model_rel_path: str) -> Optional[str]:
    """指定された本体モデルと同じフォルダにある mmproj-*.gguf ファイルを自動検索する"""
    if not model_rel_path:
        return None
    model_full_path = os.path.abspath(os.path.join(MODELS_DIR, model_rel_path))
    model_dir = os.path.dirname(model_full_path)

    if os.path.exists(model_dir):
        for file in sorted(os.listdir(model_dir)):
            if file.startswith("mmproj-") and file.endswith(".gguf"):
                return os.path.abspath(os.path.join(model_dir, file))
    return None


def has_vision(model_rel_path: str) -> bool:
    """mmproj が見つかる（＝画像入力を試せる）モデルかどうか"""
    return find_mmproj_file(model_rel_path) is not None


def get_model_info(model_rel_path: str) -> Dict[str, str]:
    """選択されたモデルファイルのメタデータ（サイズなど）を取得する"""
    if not model_rel_path:
        return {"size": "N/A", "path": "なし"}

    full_path = os.path.abspath(os.path.join(MODELS_DIR, model_rel_path))
    if not os.path.exists(full_path):
        return {"size": "存在しません", "path": full_path}

    try:
        size_bytes = os.path.getsize(full_path)
        size_gb = size_bytes / (1024 ** 3)
        size_str = f"{size_gb:.2f} GB" if size_gb >= 1 else f"{size_bytes / (1024 ** 2):.1f} MB"

        multimodal_status = "あり (mmproj検出)" if find_mmproj_file(model_rel_path) else "なし"

        return {
            "size": size_str,
            "multimodal": multimodal_status,
            "path": full_path,
        }
    except Exception as e:  # pylint: disable=broad-exception-caught
        return {"size": "取得不可", "error": str(e)}


def unload_current_model():
    """現在メモリ上にロードされているモデルを解放してアンロードする（メモリリーク防止）"""
    global _loaded_model, _loaded_model_path, _loaded_n_ctx, _loaded_n_gpu_layers, _loaded_vision, _loaded_kv, _loaded_opts
    # ロード中のスレッドがあれば待つ。固まったスレッドのせいで終了処理まで固まらないよう時間制限を付ける
    if not _load_lock.acquire(timeout=30):
        logger.warning("モデルのロードが完了しないため、アンロードをスキップしました")
        return
    try:
        if _loaded_model is not None:
            logger.info("モデルをアンロード中: %s", _loaded_model_path)
            # GC任せにせず、対応バージョンでは明示的に VRAM/RAM を解放する
            close = getattr(_loaded_model, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pylint: disable=broad-exception-caught
                    logger.exception("モデルの close() に失敗しました")
            _loaded_model = None
            _loaded_model_path = None
            _loaded_n_ctx = None
            _loaded_n_gpu_layers = None
            _loaded_vision = None
            _loaded_kv = None
            _loaded_opts = None
            gc.collect()
    finally:
        _load_lock.release()


def _create_vision_handler(model_filename: str, mmproj_path: str):
    """モデル名から画像対応チャットハンドラを選んで生成する（該当が無ければ Llava15 にフォールバック）"""
    try:
        from llama_cpp import llama_chat_format as fmt  # pylint: disable=import-outside-toplevel
    except ImportError as e:
        raise ModelLoadError("llama-cpp-python の画像入力機能を読み込めませんでした。") from e

    name = model_filename.lower()
    candidates = []
    if "qwen2.5-vl" in name or "qwen2_5" in name or "qwen25" in name:
        candidates.append("Qwen25VLChatHandler")
    if "gemma-3" in name or "gemma3" in name:
        candidates.append("Gemma3ChatHandler")
    if "minicpm" in name:
        candidates.append("MiniCPMv26ChatHandler")
    candidates.append("Llava15ChatHandler")

    for cls_name in candidates:
        cls = getattr(fmt, cls_name, None)
        if cls is not None:
            logger.info("画像ハンドラを使用: %s (%s)", cls_name, mmproj_path)
            return cls(clip_model_path=mmproj_path, verbose=False)

    raise ModelLoadError(
        "お使いの llama-cpp-python には画像入力用のチャットハンドラがありません。\n"
        "'pip install -U llama-cpp-python' で更新してください。"
    )


def _normalize_cache_type(value: Optional[str], label: str) -> str:
    v = (value or "").strip().lower()
    if v and v not in CACHE_TYPES:
        raise ModelLoadError(f"{label} の量子化タイプが不正です: {value}")
    return v


def is_model_loaded(
    model_filename: str,
    n_ctx: int = 4096,
    n_gpu_layers: int = 0,
    use_vision: bool = False,
    cache_type_k: str = "",
    cache_type_v: str = "",
    options: Optional[Dict[str, Any]] = None,
) -> bool:
    """この設定でロード済みか（ロードボタンの表示用。ロード処理中でも待たずに答える）。
    options: 詳細設定を含む config 辞書（load_options が必要な項目だけを読む）"""
    model_path = os.path.abspath(os.path.join(MODELS_DIR, model_filename))
    return (
        _loaded_model is not None
        and _loaded_model_path == model_path
        and _loaded_n_ctx == n_ctx
        and _loaded_n_gpu_layers == n_gpu_layers
        and _loaded_vision == use_vision
        and _loaded_kv == ((cache_type_k or "").strip().lower(), (cache_type_v or "").strip().lower())
        and _loaded_opts == _opts_key(options)
    )


def get_or_load_model(
    model_filename: str,
    n_ctx: int = 4096,
    n_gpu_layers: int = 0,
    use_vision: bool = False,
    cache_type_k: str = "",
    cache_type_v: str = "",
    on_progress: Optional[Callable[[float], None]] = None,
    options: Optional[Dict[str, Any]] = None,
):
    """
    指定されたGGUFモデルを取得または新規にメモリへロードする。
    options: 詳細設定（スレッド数・バッチ・RoPE・mmap など）を含む config 辞書。
    例外が発生した場合は解析して分かりやすい ModelLoadError へ変換する。
    先読み（UI のロードボタン）と推論が同時に呼んでも、ロードは 1 回だけ行われる。
    """
    with _load_lock:
        return _get_or_load_model_locked(
            model_filename, n_ctx, n_gpu_layers, use_vision, cache_type_k, cache_type_v, on_progress, options
        )


def _get_or_load_model_locked(
    model_filename: str,
    n_ctx: int,
    n_gpu_layers: int,
    use_vision: bool,
    cache_type_k: str,
    cache_type_v: str,
    on_progress: Optional[Callable[[float], None]] = None,
    options: Optional[Dict[str, Any]] = None,
):
    global _loaded_model, _loaded_model_path, _loaded_n_ctx, _loaded_n_gpu_layers, _loaded_vision, _loaded_kv, _loaded_opts

    if n_ctx < 1:
        raise ModelLoadError("コンテキスト長 (Ctx) は 1 以上の数値を指定してください。")
    if n_gpu_layers < -1:
        raise ModelLoadError("GPU Layers は -1 以上の数値を指定してください。")
    ck = _normalize_cache_type(cache_type_k, "K キャッシュ")
    cv = _normalize_cache_type(cache_type_v, "V キャッシュ")
    opts = load_options(options)
    opts_key = _opts_key(options)

    if Llama is None:
        raise ModelLoadError(
            "llama-cpp-python がインストールされていません。\n"
            "'pip install llama-cpp-python' を実行してください。"
        )

    model_path = os.path.abspath(os.path.join(MODELS_DIR, model_filename))

    if not os.path.exists(model_path):
        raise ModelLoadError(f"モデルファイルが見つかりません:\n{model_path}")
    if not os.access(model_path, os.R_OK):
        raise ModelLoadError(f"モデルファイルの読み取り権限がありません。OSの設定を確認してください:\n{model_path}")

    # 同じモデル・同じ設定でロード済みなら再利用
    if (
        _loaded_model is not None
        and _loaded_model_path == model_path
        and _loaded_n_ctx == n_ctx
        and _loaded_n_gpu_layers == n_gpu_layers
        and _loaded_vision == use_vision
        and _loaded_kv == (ck, cv)
        and _loaded_opts == opts_key
    ):
        return _loaded_model

    # KV 量子化に必要な引数が、インストール済みの llama-cpp-python にあるか（既存のモデルを解放する前に確認する）
    needed: List[str] = []
    if ck:
        needed.append("type_k")
    if cv:
        needed += ["type_v", "flash_attn"]
    if needed:
        try:
            params = inspect.signature(Llama.__init__).parameters
        except (TypeError, ValueError):
            params = None
        if params is not None and any(n not in params for n in needed):
            raise ModelLoadError(
                "お使いの llama-cpp-python は KV キャッシュの量子化に対応していません。\n"
                "'pip install -U llama-cpp-python' で更新するか、量子化のチェックを外してください。"
            )

    extra = _extra_llama_kwargs(opts)
    if extra:
        try:
            sig_params = inspect.signature(Llama.__init__).parameters
        except (TypeError, ValueError):
            sig_params = None
        missing = [k for k in extra if sig_params is not None and k not in sig_params]
        if missing:
            raise ModelLoadError(
                "お使いの llama-cpp-python は、次の詳細設定に対応していません: " + ", ".join(missing) + "\n"
                "'pip install -U llama-cpp-python' で更新するか、設定画面で該当の項目を初期値に戻してください。"
            )

    # 設定が変わった場合は事前にアンロード
    unload_current_model()

    mmproj_path = find_mmproj_file(model_filename) if use_vision else None
    if use_vision and not mmproj_path:
        raise ModelLoadError("Vision がオンですが、このモデルと同じフォルダに mmproj-*.gguf が見つかりません。")
    if mmproj_path and not os.access(mmproj_path, os.R_OK):
        raise ModelLoadError(f"プロジェクターファイルの読み取り権限がありません:\n{mmproj_path}")

    logger.info(
        "GGUFモデルをロード中 (n_ctx=%s, n_gpu_layers=%s, vision=%s, cache_k=%s, cache_v=%s, 詳細=%s): %s",
        n_ctx, n_gpu_layers, use_vision, ck or "f16", cv or "f16", extra or "既定", model_path,
    )

    llama_kwargs: Dict[str, Any] = {
        "model_path": model_path,
        "n_ctx": n_ctx,
        "n_threads": os.cpu_count() or 4,
        "n_gpu_layers": n_gpu_layers,
        "verbose": False,
    }
    if ck:
        llama_kwargs["type_k"] = CACHE_TYPES[ck]
    if cv:
        llama_kwargs["type_v"] = CACHE_TYPES[cv]
        llama_kwargs["flash_attn"] = True   # llama.cpp は V キャッシュの量子化に Flash Attention を要求する
    llama_kwargs.update(extra)             # 詳細設定（既定値と異なるものだけ。n_threads は自動のとき上の cpu_count のまま）

    try:
        if mmproj_path:
            llama_kwargs["chat_handler"] = _create_vision_handler(model_filename, mmproj_path)
        with _progress_hook(on_progress):
            _loaded_model = Llama(**llama_kwargs)
        _loaded_model_path = model_path
        _loaded_n_ctx = n_ctx
        _loaded_n_gpu_layers = n_gpu_layers
        _loaded_vision = use_vision
        _loaded_kv = (ck, cv)
        _loaded_opts = opts_key
        return _loaded_model
    except ModelLoadError:
        unload_current_model()
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        unload_current_model()
        if "failed to load" in str(e).lower():     # 理由がログにしか無い失敗は、別プロセスで原因を調べる（重みはロードしない）
            diag_msg = explain_load_failure(model_path, e, full=False)
        else:
            diag_msg = parse_llm_exception(e)
        raise ModelLoadError(f"モデルのロードに失敗しました。\n\n{diag_msg}") from e


# ---------------------------------------------------------------------------
# メッセージ組み立て・コンテキスト管理
# ---------------------------------------------------------------------------
def _validate_config(cfg: Dict[str, Any]) -> None:
    if cfg["temperature"] < 0.0:
        raise InferenceError("Temperature は 0.0 以上の数値を指定してください。")
    if not 0.0 < cfg["top_p"] <= 1.0:
        raise InferenceError("Top-P は 0 より大きく 1.0 以下の数値を指定してください。")
    if cfg["top_k"] < 0:
        raise InferenceError("Top-K は 0 以上の整数を指定してください (0 で無効)。")
    if not 0.0 <= cfg["min_p"] <= 1.0:
        raise InferenceError("Min-P は 0.0〜1.0 の数値を指定してください。")
    if cfg["repeat_penalty"] <= 0.0:
        raise InferenceError("Repeat Penalty は 0 より大きい数値を指定してください (1.0 でペナルティなし)。")
    if int(cfg["max_think_tokens"]) < 0:
        raise InferenceError("最大思考トークン数は 0 以上の整数を指定してください (0 で無制限)。")
    if int(cfg["n_threads"]) < 0:
        raise InferenceError("CPU スレッド数は 0 以上の整数を指定してください (0 で自動)。")
    if int(cfg["n_batch"]) < 1 or int(cfg["n_ubatch"]) < 1:
        raise InferenceError("バッチサイズは 1 以上の整数を指定してください。")
    if float(cfg["rope_freq_base"]) < 0 or float(cfg["rope_freq_scale"]) < 0:
        raise InferenceError("RoPE の周波数ベース・スケールは 0 以上の数値を指定してください (0 でモデルの値)。")
    template = (cfg["chat_template"] or "").strip()
    if template:
        _validate_template(template)
    for key, label in (("cache_type_k", "K キャッシュ"), ("cache_type_v", "V キャッシュ")):
        if (cfg[key] or "").lower() not in ("", *CACHE_TYPES):
            raise InferenceError(f"{label} の量子化タイプが不正です: {cfg[key]}")


def _validate_template(template: str) -> None:
    """上書き用のチャットテンプレートが Jinja2 として読めるかを、生成の前に確かめる"""
    if ImmutableSandboxedEnvironment is None:
        raise InferenceError("jinja2 が見つかりません。'pip install jinja2' を実行してください。")
    try:
        ImmutableSandboxedEnvironment().from_string(template)
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise InferenceError(f"チャットテンプレートの構文が不正です（設定画面の「チャットテンプレート」を確認してください）:\n{e}") from e


def _template_handler(llm, template: str):
    """上書き用のテンプレートから、llama-cpp-python のチャットハンドラを作る（画像入力を使わない通常の経路用）"""
    from llama_cpp import llama_chat_format as fmt   # pylint: disable=import-outside-toplevel
    eos_id = llm.token_eos()
    formatter = fmt.Jinja2ChatFormatter(
        template=template,
        eos_token=_special_text(llm, eos_id),
        bos_token=_special_text(llm, llm.token_bos()),
        stop_token_ids=[eos_id] if isinstance(eos_id, int) and eos_id >= 0 else None,
    )
    return formatter.to_chat_handler()


def _apply_seed(llm, seed: int) -> None:
    """生成の直前に乱数シードを設定する（再ロード不要）。-1 なら毎回ランダム"""
    try:
        llm.set_seed(seed if seed >= 0 else random.randint(0, 2 ** 32 - 1))
    except Exception:  # pylint: disable=broad-exception-caught
        logger.debug("シードを設定できませんでした", exc_info=True)


def strip_think(content: str) -> str:
    """アシスタント履歴から思考プロセスを除去する（次ターンへ再送してコンテキストを浪費しないため）"""
    content = _THINK_RE.sub("", content)
    # 開始タグ無しで </think> だけ出力するモデル用
    content = _STRAY_THINK_END_RE.sub("", content)
    return content.strip()


def _build_messages(messages: List[Dict[str, Any]], system_prompt: str) -> List[Dict[str, Any]]:
    """履歴を推論用に整形する。system を先頭に付与し、思考プロセスと空応答を除去する"""
    out: List[Dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip(), "images": []})

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "assistant") or content is None:
            continue
        if role == "assistant":
            content = strip_think(content)
            if not content:
                continue
        images = list(msg.get("images") or [])
        # 思考のみで中断された応答を除去すると user が連続する。厳格な交互ロールを要求する
        # チャットテンプレートが例外を出すため、同一ロールは結合する
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
            out[-1]["images"] = out[-1]["images"] + images
            continue
        out.append({"role": role, "content": content, "images": images})
    return out


def _count_tokens(llm, text: str) -> int:
    try:
        return len(llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))
    except Exception:  # pylint: disable=broad-exception-caught
        return max(1, len(text))  # 失敗時は 1文字=1トークンで安全側に見積もる


def _message_cost(llm, msg: Dict[str, Any], use_vision: bool) -> int:
    cost = _count_tokens(llm, msg.get("content", "")) + PER_MESSAGE_OVERHEAD
    if use_vision:
        cost += IMAGE_TOKEN_ESTIMATE * len(msg.get("images") or [])
    return cost


def _truncate_messages(llm, messages: List[Dict[str, Any]], n_ctx: int, use_vision: bool):
    """コンテキストに収まるよう古いメッセージから削除する。

    - system プロンプトは常に保持
    - 最新のメッセージは必ず保持（それすら入らなければエラー）
    - 先頭が assistant になるとテンプレートが崩れるモデルがあるため、user 始まりになるまで削る
    戻り値: (整形後メッセージ, 削除件数, 見積りプロンプトトークン数)
    """
    reserve = max(256, min(1024, n_ctx // 4))  # 生成に残しておくトークン
    budget = n_ctx - reserve

    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    costs = [_message_cost(llm, m, use_vision) for m in rest]
    total = sum(_message_cost(llm, m, False) for m in system) + sum(costs)

    start = 0
    while len(rest) - start > 1 and total > budget:
        total -= costs[start]
        start += 1
    while len(rest) - start > 1 and rest[start]["role"] != "user":
        total -= costs[start]
        start += 1

    if total > budget:
        raise InferenceError(
            "入力が Ctx (コンテキスト長) に収まりません。\n\n"
            "最新の入力とシステムプロンプトだけでも上限を超えています。\n"
            "■ 対処方法:\n"
            "1. Ctx を増やしてください。\n"
            "2. 入力を短くするか、システムプロンプトを短くしてください。"
        )
    return system + rest[start:], start, total


def _image_to_data_uri(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("ascii")
    except OSError as e:
        logger.warning("画像を読み込めませんでした (%s): %s", path, e)
        return None
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64,{encoded}"


def _to_api_messages(messages: List[Dict[str, Any]], use_vision: bool) -> List[Dict[str, Any]]:
    """内部形式を llama-cpp-python の chat completion 形式へ変換する（画像は Vision オン時のみ）"""
    api: List[Dict[str, Any]] = []
    for m in messages:
        images = m.get("images") if (use_vision and m["role"] == "user") else []
        if images:
            parts: List[Dict[str, Any]] = []
            for p in images:
                uri = _image_to_data_uri(p)
                if uri:
                    parts.append({"type": "image_url", "image_url": {"url": uri}})
            parts.append({"type": "text", "text": m["content"]})
            api.append({"role": m["role"], "content": parts})
        else:
            api.append({"role": m["role"], "content": m["content"]})
    return api


# ---------------------------------------------------------------------------
# 思考モデルの制御（チャットテンプレートを自前で描画して、思考のオン/オフと上限を実現する）
# ---------------------------------------------------------------------------
class _ThinkTracker:
    """ストリームを監視して、いま思考ブロックの内側か・思考に使ったチャンク数（≒トークン数）を数える"""

    def __init__(self, starts_open: bool):
        self.is_open = starts_open
        self.tokens = 0
        self._tail = ""

    def feed(self, chunk: str) -> None:
        buf = self._tail + chunk
        last_open = buf.rfind(THINK_OPEN)
        last_close = buf.rfind(THINK_CLOSE)
        if last_open > last_close:
            self.is_open = True
        elif last_close >= 0:
            self.is_open = False
        self._tail = buf[-(len(THINK_CLOSE) - 1):]
        if self.is_open and chunk:   # 表示に出ないラベルのトークンは数えない
            self.tokens += 1


def _chat_template(llm) -> Optional[str]:
    try:
        template = (getattr(llm, "metadata", None) or {}).get("tokenizer.chat_template")
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    return template if isinstance(template, str) and template.strip() else None


def _special_text(llm, token_id: Any) -> str:
    """BOS / EOS トークンの文字列表現（テンプレートの bos_token / eos_token 用）"""
    if not isinstance(token_id, int) or token_id < 0:
        return ""
    try:
        return llm._model.token_get_text(token_id)   # pylint: disable=protected-access
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    try:
        return llm.detokenize([token_id]).decode("utf-8", "ignore")
    except Exception:  # pylint: disable=broad-exception-caught
        return ""


def _render_prompt(template: str, messages: List[Dict[str, Any]], bos: str, eos: str, enable_thinking: bool):
    """チャットテンプレートを描画する。戻り値: (プロンプト, 末尾が開いた <think> か)

    - Qwen3 系: テンプレートの enable_thinking 変数に値を渡して切り替える
    - 変数を持たないテンプレート（DeepSeek-R1 系など）: 思考オフなら空の思考ブロックを先に埋めて閉じる
    """
    if ImmutableSandboxedEnvironment is None:
        raise ModelLoadError("jinja2 が見つかりません。'pip install jinja2' を実行してください。")

    def raise_exception(message: str):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    prompt = env.from_string(template).render(
        messages=messages, add_generation_prompt=True, bos_token=bos, eos_token=eos,
        enable_thinking=enable_thinking, raise_exception=raise_exception,
        tools=None, tool_choice=None, functions=None, function_call=None,
    )
    has_switch = "enable_thinking" in template
    is_open = prompt.rstrip().endswith(THINK_OPEN)
    if not enable_thinking:
        if is_open:
            prompt = prompt.rstrip() + "\n" + THINK_CLOSE + "\n\n"
            is_open = False
        elif not has_switch:
            prompt += THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n"
    return prompt, is_open


def _prepare_raw(llm, template: str, prepared: List[Dict[str, Any]], cfg: Dict[str, Any]):
    """自前描画した生プロンプトを準備する。失敗したら None を返し、呼び出し側は従来の経路へ戻る"""
    try:
        msgs = [{"role": m["role"], "content": m["content"]} for m in prepared]
        bos = _special_text(llm, llm.token_bos())
        eos = _special_text(llm, llm.token_eos())
        prompt, starts_open = _render_prompt(template, msgs, bos, eos, bool(cfg["enable_thinking"]))
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("チャットテンプレートの描画に失敗したため、標準の経路で生成します", exc_info=True)
        return None
    logger.info(
        "思考制御: enable_thinking=%s max_think_tokens=%s 思考ブロック開始済み=%s プロンプト末尾=%r",
        cfg["enable_thinking"], cfg["max_think_tokens"], starts_open, prompt[-80:],
    )
    return tokens, template, starts_open


def _close_stream(stream) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.debug("ストリームの close に失敗", exc_info=True)


@dataclass(frozen=True)
class _ThinkFormat:
    """モデルごとの思考ブロックの区切り。アプリ内部では常に <think>...</think> へ正規化して扱う"""
    open: str
    close: str
    label: str = ""          # 開始トークンの直後に付くラベル（Gemma 4 の "thought\n"）。表示からは除く
    native_special: bool = False   # 区切りが特殊トークン（ストリームの文字列には現れない）か


_FMT_DEFAULT = _ThinkFormat(THINK_OPEN, THINK_CLOSE)
_FMT_GEMMA4 = _ThinkFormat("<|channel>", "<channel|>", "thought\n", True)


def _think_format(template: str) -> _ThinkFormat:
    return _FMT_GEMMA4 if "<|channel>" in template and "<channel|>" in template else _FMT_DEFAULT


class _PieceDecoder:
    """トークンを特殊トークンも含めて文字列へ戻し、思考の区切りを <think> / </think> へ正規化する。

    llama-cpp-python の通常のストリームは特殊トークンを文字として出さないため、
    Gemma 4 の <|channel> / <channel|> は境界ごと消えてしまう。そこでトークンから自前で復元する。
    """

    def __init__(self, llm, fmt: _ThinkFormat):
        self._llm = llm
        self._fmt = fmt
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._label_buf = ""
        self._skip_label = False

    def _bytes(self, token: int) -> bytes:
        try:
            return self._llm.detokenize([token], special=True)
        except TypeError:   # special 引数を持たない古い版
            return self._llm.detokenize([token])

    def feed(self, token: int) -> str:
        raw = self._bytes(token)
        fmt = self._fmt
        if fmt.native_special:
            if raw == fmt.open.encode("utf-8"):
                self._skip_label = bool(fmt.label)
                self._label_buf = ""
                return THINK_OPEN + "\n"
            if raw == fmt.close.encode("utf-8"):
                self._skip_label = False
                return THINK_CLOSE
        text = self._dec.decode(raw)
        if self._skip_label and text:
            self._label_buf += text
            if fmt.label.startswith(self._label_buf):
                if self._label_buf == fmt.label:
                    self._skip_label = False
                    self._label_buf = ""
                return ""
            out, self._label_buf, self._skip_label = self._label_buf, "", False   # ラベルではなかったので、そのまま表示する
            return out
        return text


# 1 トークンとして語彙にある場合に「ターンの終わり」とみなす文字列。
# GGUF 側に終了トークンの指定が無い・llama.cpp が EOG と認識しないモデル（Gemma 4 の <turn|> など）で、
# 終了後も生成が止まらず次のターンを勝手に書き続けるのを防ぐ
END_MARKERS = (
    "<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>",
    "</s>", "<eos>", "<｜end▁of▁sentence｜>",
)


def _stop_token_ids(llm) -> Set[int]:
    ids: Set[int] = set()
    for marker in END_MARKERS:
        try:
            toks = llm.tokenize(marker.encode("utf-8"), add_bos=False, special=True)
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        if len(toks) == 1:
            ids.add(int(toks[0]))
    try:
        ids.add(int(llm.token_eos()))
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    meta = getattr(llm, "metadata", None) or {}
    for key in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"):
        try:
            ids.add(int(meta[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return ids


def _is_stop_token(llm, token: int, stop_ids: Set[int]) -> bool:
    if token in stop_ids:
        return True
    is_eog = getattr(getattr(llm, "_model", None), "token_is_eog", None)
    if callable(is_eog):
        try:
            return bool(is_eog(token))
        except Exception:  # pylint: disable=broad-exception-caught
            return False
    return False


def _stream_raw(
    llm,
    raw,
    cfg: Dict[str, Any],
    on_chunk_received: Callable[[str], None],
    is_cancelled: Optional[Callable[[], bool]],
    on_notice: Optional[Callable[[str], None]],
) -> str:
    """生プロンプトで生成する（トークン単位）。思考が上限に達したら思考を閉じ、続きを回答として生成する"""
    tokens, template, starts_open = raw
    fmt = _think_format(template)
    stop_ids = _stop_token_ids(llm)
    budget = int(cfg["max_think_tokens"]) if cfg["enable_thinking"] else 0
    full = ""
    _apply_seed(llm, int(cfg["seed"]))

    def emit(text: str) -> None:
        nonlocal full
        if text:
            full += text
            on_chunk_received(text)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    def run(prompt_tokens: List[int], track: bool):
        """生成して (生成したトークンID一覧, 上限で打ち切ったか, 中断したか) を返す"""
        decoder = _PieceDecoder(llm, fmt)
        tracker = _ThinkTracker(starts_open and track)
        produced: List[int] = []
        n_ctx = llm.n_ctx()
        stream = llm.generate(
            list(prompt_tokens),
            top_k=cfg["top_k"], top_p=cfg["top_p"], min_p=cfg["min_p"],
            temp=cfg["temperature"], repeat_penalty=cfg["repeat_penalty"],
        )
        try:
            for token in stream:
                if cancelled():
                    logger.info("推論処理がユーザーにより中断されました。")
                    return produced, False, True
                if _is_stop_token(llm, token, stop_ids):
                    break
                produced.append(token)
                text = decoder.feed(token)
                emit(text)
                if track:
                    tracker.feed(text)
                    if budget > 0 and tracker.is_open and tracker.tokens >= budget:
                        return produced, True, False
                if len(prompt_tokens) + len(produced) >= n_ctx - 1:
                    break   # コンテキストの上限
        finally:
            _close_stream(stream)
        return produced, False, False

    if starts_open:
        emit(THINK_OPEN + "\n")   # テンプレート側が埋め込んだ開始タグ。表示・保存で思考ブロックとして解析できるよう出力に含める

    produced, forced, was_cancelled = run(tokens, track=True)
    if was_cancelled or not forced:
        return full

    # 思考の上限: 思考を閉じる文を差し込み、そこまでを新しいプロンプトとして回答を続きから生成する
    logger.info("思考が上限 (%s トークン) に達したため打ち切ります", budget)
    if on_notice:
        on_notice(f"思考が上限（{budget}トークン）に達したため打ち切りました")
    message = (cfg.get("reasoning_budget_message") or "").strip() or DEFAULT_BUDGET_MESSAGE
    emit(f"\n\n{message}\n{THINK_CLOSE}\n\n")
    native = f"\n\n{message}\n" + fmt.close
    if not fmt.native_special:
        native += "\n\n"
    follow = llm.tokenize(native.encode("utf-8"), add_bos=False, special=True)
    run(list(tokens) + produced + list(follow), track=False)
    return full


# ---------------------------------------------------------------------------
# 推論
# ---------------------------------------------------------------------------
def chat_stream(
    model_filename: str,
    messages: List[Dict[str, Any]],
    on_chunk_received: Callable[[str], None],
    config: Optional[Dict[str, Any]] = None,
    on_status_change: Optional[Callable[[str], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    on_notice: Optional[Callable[[str], None]] = None,
    on_usage: Optional[Callable[[int, int], None]] = None,
    on_progress: Optional[Callable[[float], None]] = None,
) -> str:
    """GGUFモデルでチャット推論を行い、ストリーミングで応答を返す（中断判定サポート）。

    config: DEFAULT_CONFIG のキーで上書き。
    on_notice: 古いメッセージを除外した等の通知。
    on_usage: (見積りプロンプトトークン数, n_ctx) を通知。
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate_config(cfg)

    if on_status_change:
        on_status_change("loading")

    # 失敗時は ModelLoadError がスローされる
    llm = get_or_load_model(
        model_filename,
        n_ctx=cfg["n_ctx"],
        n_gpu_layers=cfg["n_gpu_layers"],
        use_vision=cfg["use_vision"],
        cache_type_k=cfg["cache_type_k"],
        cache_type_v=cfg["cache_type_v"],
        on_progress=on_progress,
        options=cfg,
    )

    if is_cancelled and is_cancelled():
        return ""

    if on_status_change:
        on_status_change("generating")

    try:
        prepared = _build_messages(messages, cfg["system_prompt"])
        if not any(m["role"] != "system" for m in prepared):
            raise InferenceError("送信できるメッセージがありません。")

        prepared, dropped, prompt_tokens = _truncate_messages(
            llm, prepared, cfg["n_ctx"], cfg["use_vision"]
        )
        if dropped and on_notice:
            on_notice(f"古いメッセージ{dropped}件を文脈から除外しました")
        if on_usage:
            on_usage(prompt_tokens, cfg["n_ctx"])

        # 思考モデル（テンプレートが <think> を扱う）は自前でプロンプトを描画し、思考のオン/オフと上限を制御する。
        # 画像入力中は llama-cpp-python のチャットハンドラに任せるため、この制御は効かない
        template = _chat_template(llm)
        custom_template = (cfg["chat_template"] or "").strip()
        if custom_template:
            template = custom_template      # 設定画面で上書きされたテンプレートを優先する
        if gguf_meta.has_thinking_markers(template):
            if cfg["use_vision"]:
                if on_notice:
                    on_notice("画像入力中は思考のオン/オフ・上限が反映されません")
            else:
                raw = _prepare_raw(llm, template or "", prepared, cfg)
                if raw is not None:
                    return _stream_raw(llm, raw, cfg, on_chunk_received, is_cancelled, on_notice)

        use_custom = bool(custom_template) and not cfg["use_vision"]
        if custom_template and cfg["use_vision"] and on_notice:
            on_notice("画像入力中はチャットテンプレートの上書きが反映されません")
        previous_handler = getattr(llm, "chat_handler", None)
        chat_kwargs: Dict[str, Any] = {}
        if int(cfg["seed"]) >= 0:
            chat_kwargs["seed"] = int(cfg["seed"])
        try:
            if use_custom:
                llm.chat_handler = _template_handler(llm, custom_template)
            response_stream = llm.create_chat_completion(
                messages=_to_api_messages(prepared, cfg["use_vision"]),
                stream=True,
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
                min_p=cfg["min_p"],
                repeat_penalty=cfg["repeat_penalty"],
                **chat_kwargs,
            )

            full_response = ""
            for chunk in response_stream:
                # 外部からのキャンセルフラグを毎ステップ確認し、フラグがあればループを抜ける
                if is_cancelled and is_cancelled():
                    logger.info("推論処理がユーザーにより中断されました。")
                    break

                choices = chunk.get("choices", [{}])
                if choices:
                    content = choices[0].get("delta", {}).get("content", "")
                    if content:
                        full_response += content
                        on_chunk_received(content)

            return full_response
        finally:
            if use_custom:
                llm.chat_handler = previous_handler

    except InferenceError:
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("推論中にエラーが発生しました")
        diag_msg = parse_llm_exception(e)
        raise InferenceError(f"推論処理実行中にエラーが発生しました。\n\n{diag_msg}") from e