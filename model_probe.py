"""GGUF モデルが読み込めない「本当の理由」を突き止める（GUI 非依存）

llama-cpp-python の例外は "Failed to load model from file: <path>" としか言わず、理由は llama.cpp のログにだけ出る。
（pythonw.exe で起動していると、そのログも捨てられる。）そこで次の順に調べる。

1. check_file : gguf_meta.check_integrity でファイルの途中切れ・別ファイルの取り違えを検出（読み込み不要・一瞬）
2. probe_load : 別プロセスで llama.cpp に実際に読ませ、ログを回収する（アプリ本体を巻き込まない）
                まず vocab_only（ヘッダと語彙だけ。アーキテクチャ・トークナイザーの未対応が分かる）、
                次に重みも含めた通常ロード（メモリ不足・テンソルの欠落などが分かる）
3. analyze_log: ログの文言から原因を分類し、日本語の対処方法を返す
"""
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import gguf_meta

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_VOCAB = 120
PROBE_TIMEOUT_FULL = 300

# 別プロセスで実行するコード。引数: モデルのパス / vocab か full か / GPU レイヤー数
_PROBE_CODE = r'''
import ctypes, sys
path, mode, ngl = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    import llama_cpp
    from llama_cpp import llama_cpp as low
except Exception as e:
    print("PROBE_IMPORT_ERROR: %s: %s" % (type(e).__name__, e)); sys.exit(10)
print("PROBE_VERSION: %s" % getattr(llama_cpp, "__version__", "?"))
try:
    def _log(level, text, user_data):
        try:
            sys.stderr.write(text.decode("utf-8", "replace")); sys.stderr.flush()
        except Exception:
            pass
    _cb = low.llama_log_callback(_log)
    low.llama_log_set(_cb, ctypes.c_void_p(0))
except Exception as e:
    print("PROBE_LOG_HOOK_FAILED: %s" % e)
low.llama_backend_init()
params = low.llama_model_default_params()
params.vocab_only = (mode == "vocab")
params.n_gpu_layers = ngl
loader = getattr(low, "llama_model_load_from_file", None) or getattr(low, "llama_load_model_from_file")
model = loader(path.encode("utf-8"), params)
if not model:
    print("PROBE_RESULT: LOAD_FAILED"); sys.stdout.flush(); sys.exit(3)
print("PROBE_RESULT: OK"); sys.stdout.flush()
try:
    (getattr(low, "llama_model_free", None) or getattr(low, "llama_free_model"))(model)
except Exception:
    pass
sys.exit(0)
'''


@dataclass
class Diagnosis:
    code: str                      # file / arch / tokenizer / tensor_type / tensor_missing / key_missing / oom / open /
    #                                gpu / probe_ok / import / unknown
    summary: str
    advice: str = ""
    lines: List[str] = field(default_factory=list)    # 原因を示すログの行（抜粋）
    log: str = ""                                      # 回収したログ全体（ログファイル用）
    version: str = ""                                  # 診断時の llama-cpp-python のバージョン

    def text(self, max_lines: int = 5) -> str:
        parts = [f"【{self.summary}】"]
        if self.advice:
            parts.append(self.advice)
        if self.lines:
            parts.append("■ llama.cpp のログ（抜粋）:\n" + "\n".join("  " + ln for ln in self.lines[:max_lines]))
        if self.version:
            parts.append(f"llama-cpp-python {self.version}")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# ログの分類
# ---------------------------------------------------------------------------
_ERROR_LINE_RE = re.compile(
    r"error|fail|unknown|invalid|not within|missing|unable|corrupt|unsupported|cannot|can't|not found|out of memory|"
    r"alloc", re.I)

_UPGRADE = (
    "インストール済みの llama-cpp-python に含まれる llama.cpp が古く、このモデルに未対応です（推測: ログの文言による判断）。\n"
    "■ 対処: ① pip install -U llama-cpp-python で更新 ② 更新しても同じなら、GitHub の最新ソースからビルドし直す "
    "③ 対応済みの別のモデル（bert 系の multilingual-e5 / bge-m3 など）を使う"
)


def analyze_log(log: str) -> Optional[Tuple[str, str, str]]:
    """ログから (code, 要約, 対処) を返す。判定できなければ None"""
    m = re.search(r"unknown model architecture: '([^']*)'", log, re.I)
    if m:
        return ("arch", f"このモデルのアーキテクチャ「{m.group(1)}」に、お使いの llama-cpp-python が対応していません", _UPGRADE)
    m = re.search(r"unknown pre-tokenizer type: '([^']*)'", log, re.I)
    if m:
        return ("tokenizer", f"このモデルのトークナイザー「{m.group(1)}」に、お使いの llama-cpp-python が対応していません", _UPGRADE)
    if re.search(r"invalid magic|failed to read magic|not a gguf", log, re.I):
        return ("file", "GGUF ファイルではありません（壊れている、または別形式のファイル）",
                "■ 対処: 再ダウンロードしてください（アプリの Hugging Face 画面からのダウンロードを推奨）。")
    if re.search(r"is not within the file bounds|corrupted or incomplete|failed to read (tensor|key|magic)|"
                 r"unexpected end of file|premature end|file is truncated|read error", log, re.I):
        return ("file", "モデルファイルが途中で切れている（または壊れている）ため読み込めません",
                "■ 対処: 一度ファイルを削除して、再ダウンロードしてください。")
    m = re.search(r"unsupported (gguf )?version|gguf version", log, re.I)
    if m and re.search(r"unsupported|invalid", log, re.I):
        return ("file", "GGUF のバージョンが未対応です", _UPGRADE)
    if re.search(r"invalid ggml type|unknown ggml type|unsupported (tensor )?type|has invalid .*type|type \d+ .*not supported",
                 log, re.I):
        return ("tensor_type", "このモデルの量子化形式（テンソル型）に、お使いの llama-cpp-python が対応していません",
                "■ 対処: llama-cpp-python を更新するか、別の量子化（Q8_0・Q4_K_M など一般的なもの）のファイルを使ってください。")
    if re.search(r"missing tensor|tensor '[^']*' not found|wrong number of tensors|done_getting_tensors|"
                 r"tensor '[^']*' has wrong shape|check_tensor_dims", log, re.I):
        return ("tensor_missing", "モデルの構造（テンソル）が、お使いの llama.cpp の想定と合いません",
                "■ 対処: llama-cpp-python が古い、またはモデルの変換が不完全な可能性があります（推測）。"
                "llama-cpp-python を更新するか、別の配布元・別のモデルを試してください。")
    if re.search(r"key not found in model|missing required key|required key .* not found", log, re.I):
        return ("key_missing", "モデルに必要なメタデータが無い、または新しすぎる形式です",
                "■ 対処: llama-cpp-python を更新するか、別の配布元のファイルを使ってください。")
    if re.search(r"unable to allocate|failed to allocate|out of memory|cudamalloc failed|outofdevicememory|"
                 r"bad_alloc|insufficient memory", log, re.I):
        return ("oom", "メモリ（RAM / VRAM）が足りず、モデルを読み込めません",
                "■ 対処: 生成モデルのロードを解除する、設定で「処理の間は生成モデルを解放する」をオンにする、"
                "「埋め込みに GPU を使う」をオフにする、他のアプリを閉じる。")
    if re.search(r"failed to open|cannot open|no such file|permission denied|being used by another process|"
                 r"could not open", log, re.I):
        return ("open", "モデルファイルを開けません（パス・権限・他のソフトによるロック）",
                "■ 対処: ウイルス対策ソフトの除外設定、ファイルがクラウド同期（OneDrive 等）中でないか、"
                "フォルダ名に特殊な文字がないかを確認してください。")
    return None


_NOISE_RE = re.compile(r"^(print_info|llama_model_loader: - (kv|type)|load: |load_tensors: (layer|offloa))", re.I)
_STRONG_RE = re.compile(r"error loading model|llama_model_load[a-z_]*: .*(fail|error)|: error|exception|failed to|"
                        r"not within|corrupt|missing tensor|unable to|cannot|invalid|unsupported|out of memory", re.I)


def key_lines(log: str, limit: int = 8) -> List[str]:
    """ログから、原因に関係しそうな行だけを重複なしで取り出す（エラー文言を優先し、定型の出力は除く）"""
    strong: List[str] = []
    weak: List[str] = []
    for raw in log.splitlines():
        line = raw.strip()
        if not line or "PROBE_" in line or line in strong or line in weak or _NOISE_RE.match(line):
            continue
        if _STRONG_RE.search(line):
            strong.append(line[:300])
        elif _ERROR_LINE_RE.search(line):
            weak.append(line[:300])
    picked = strong or weak
    return picked[:limit] if len(picked) <= limit else picked[:limit // 2] + picked[-(limit - limit // 2):]


def last_error_message(log: str) -> str:
    """llama.cpp の最後の「error loading model: ...」の文言（無ければ空）"""
    found = re.findall(r"error loading model: ([^\r\n]+)", log, re.I)
    return found[-1].strip() if found else ""


# ---------------------------------------------------------------------------
# 別プロセスでの試し読み
# ---------------------------------------------------------------------------
@dataclass
class ProbeResult:
    ran: bool                      # 別プロセスを実行できたか
    returncode: int = -1
    output: str = ""
    version: str = ""
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.ran and self.returncode == 0 and "PROBE_RESULT: OK" in self.output


def _probe_python() -> Optional[str]:
    """試し読みに使う Python。凍結（PyInstaller）されたアプリでは実行できない（None）"""
    if getattr(sys, "frozen", False):
        return None
    exe = sys.executable
    if os.name == "nt" and exe.lower().endswith("pythonw.exe"):
        alt = exe[:-len("pythonw.exe")] + "python.exe"
        if os.path.isfile(alt):
            exe = alt
    return exe or None


def probe_load(path: str, mode: str = "vocab", n_gpu_layers: int = 0, timeout: Optional[float] = None) -> ProbeResult:
    """別プロセスで llama.cpp にモデルを読ませる。mode: "vocab"（ヘッダと語彙だけ）/ "full"（重みも）"""
    exe = _probe_python()
    if exe is None:
        return ProbeResult(False, output="（この実行形式では別プロセスの試し読みができません）")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    limit = timeout or (PROBE_TIMEOUT_VOCAB if mode == "vocab" else PROBE_TIMEOUT_FULL)
    script = None
    try:
        # コードは一時ファイルへ書いて実行する（Windows では python -c の複数行・引用符の扱いが不安定なため）
        with tempfile.NamedTemporaryFile("w", suffix="_llama_probe.py", delete=False, encoding="utf-8") as tf:
            tf.write(_PROBE_CODE)
            script = tf.name
        proc = subprocess.run(
            [exe, script, path, mode, str(n_gpu_layers)],
            capture_output=True, timeout=limit, env=env, creationflags=flags, check=False,
        )
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"") + b"\n" + (e.stderr or b"")).decode("utf-8", "replace")
        return ProbeResult(True, -1, out, timed_out=True)
    except OSError as e:
        return ProbeResult(False, output=f"別プロセスを起動できませんでした: {e}")
    finally:
        if script:
            try:
                os.remove(script)
            except OSError:
                pass
    out = proc.stdout.decode("utf-8", "replace") + "\n" + proc.stderr.decode("utf-8", "replace")
    m = re.search(r"PROBE_VERSION: (\S+)", out)
    return ProbeResult(True, proc.returncode, out, m.group(1) if m else "")


# ---------------------------------------------------------------------------
# 診断
# ---------------------------------------------------------------------------
def _from_failed_probe(r: ProbeResult, stage: str) -> Diagnosis:
    if r.timed_out:
        return Diagnosis("unknown", f"モデルの読み込みが時間内に終わりませんでした（{stage}）",
                         "ディスクが極端に遅い、または他の処理でメモリが逼迫している可能性があります。", key_lines(r.output),
                         r.output, r.version)
    if "PROBE_IMPORT_ERROR" in r.output:
        err = next((ln for ln in r.output.splitlines() if "PROBE_IMPORT_ERROR" in ln), "")
        return Diagnosis("import", "llama-cpp-python を読み込めません",
                         "pip install llama-cpp-python が正しく完了しているか確認してください。", [err], r.output, r.version)
    hit = analyze_log(r.output)
    if hit:
        code, summary, advice = hit
        return Diagnosis(code, summary, advice, key_lines(r.output), r.output, r.version)
    message = last_error_message(r.output)
    summary = (f"llama.cpp のエラー: {message}" if message
               else f"llama.cpp がモデルを読み込めませんでした（{stage}。原因をログから判定できませんでした）")
    return Diagnosis("unknown", summary,
                     "llama.cpp が返したエラーです。意味が分からない場合は、ログの抜粋ごと開発者（または Claude）へ共有してください。\n"
                     "多くの場合、llama-cpp-python が古い（モデルが新しい）か、モデル側の変換に問題があります（推測）。",
                     key_lines(r.output), r.output, r.version)


def diagnose(path: str, full: bool = True, gpu: bool = False) -> Diagnosis:
    """モデルが読み込めない理由を調べる。full=False は重みをロードしない（大きな生成モデル向け）"""
    rep = gguf_meta.check_integrity(path)
    if not rep.ok:
        return Diagnosis("file", rep.problem, "■ 対処: 一度ファイルを削除して、再ダウンロードしてください。")
    r = probe_load(path, "vocab")
    if not r.ran:
        return Diagnosis("unknown", "別プロセスでの診断を実行できませんでした", r.output)
    if not r.ok:
        return _from_failed_probe(r, "ヘッダ・語彙の読み込み")
    if not full:
        return Diagnosis("unknown", "ファイルの構造に問題は見つかりませんでした（重みの読み込みは未検査）",
                         "メモリ不足の可能性があります。Ctx・GPU Layers を下げて試してください。", version=r.version)
    r2 = probe_load(path, "full", -1 if gpu else 0)
    if r2.ok:
        return Diagnosis(
            "probe_ok", "別プロセスでは正常に読み込めました（ファイルとインストールは正常）",
            "アプリ内で失敗する原因は、読み込み時の条件にあると考えられます（推測）:\n"
            "  ・生成モデルがメモリに載ったまま（RAM / VRAM 不足）→ 設定で「処理の間は生成モデルを解放する」をオン\n"
            "  ・GPU でのロード失敗 → 設定で「埋め込みに GPU を使う」をオフ",
            version=r2.version)
    if gpu:
        cpu = probe_load(path, "full", 0)
        if cpu.ok:
            return Diagnosis("gpu", "CPU では読み込めますが、GPU を使うとモデルの読み込みに失敗します",
                             "■ 対処: 設定の「埋め込みに GPU を使う」をオフにしてください（小さな埋め込みモデルは CPU で十分速いです）。",
                             key_lines(r2.output), r2.output, r2.version)
    return _from_failed_probe(r2, "重みを含む読み込み")