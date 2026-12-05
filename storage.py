import datetime
import json
import logging
import os
import shutil
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DATA_DIR = os.path.abspath("app_data")
CHATS_DIR = os.path.join(DATA_DIR, "chats")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
LOGS_DIR = os.path.join(DATA_DIR, "logs")
PROJECTS_DIR = os.path.join(DATA_DIR, "projects")
RAG_DIR = os.path.join(DATA_DIR, "rag")          # プロジェクトごとの RAG 用インデックス（SQLite）
FOLDERS_FILE = os.path.join(DATA_DIR, "folders.json")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")  # アプリのグローバル設定用
MODELS_DIR = os.path.abspath("models")

# 履歴一覧の再読込を軽くするための mtime キャッシュ {filename: (mtime_ns, data)}
_chat_cache: Dict[str, tuple] = {}


# ---------------------------------------------------------------------------
# 低レベルユーティリティ
# ---------------------------------------------------------------------------
def _atomic_write_json(path: str, data: Any) -> None:
    """一時ファイルへ書いて fsync し、os.replace で置換する（Windows でも既存ファイルを安全に置換できる）"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _read_json(path: str) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _quarantine(path: str) -> None:
    """破損ファイルを .corrupted として退避する"""
    corrupt_path = path + ".corrupted"
    try:
        os.replace(path, corrupt_path)
        logger.warning("破損ファイルを退避しました: %s", corrupt_path)
    except OSError as e:
        logger.error("破損ファイルの退避に失敗: %s", e)


def _chat_path(chat_id: str) -> str:
    return os.path.join(CHATS_DIR, f"{chat_id}.json")


def _invalidate_cache(chat_id: str) -> None:
    """書き込み・削除したチャットの mtime キャッシュを破棄する（mtime 分解能が粗い環境での古い内容の再利用を防ぐ）"""
    _chat_cache.pop(f"{chat_id}.json", None)


def _is_managed_image(path: str) -> bool:
    return os.path.abspath(path).startswith(IMAGES_DIR + os.sep)


# ---------------------------------------------------------------------------
# 初期化・設定
# ---------------------------------------------------------------------------
def setup_storage():
    """必要なディレクトリおよび環境データを初期作成する"""
    for d in (CHATS_DIR, IMAGES_DIR, LOGS_DIR, PROJECTS_DIR, RAG_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)

    if not os.path.exists(FOLDERS_FILE):
        try:
            _atomic_write_json(FOLDERS_FILE, {"folders": []})
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("初期設定ファイル作成エラー (%s): %s", FOLDERS_FILE, e)


def load_settings() -> Dict[str, Any]:
    """アプリケーション設定（モデル選択やUIの状態など）を読み込む。破損時は退避して空設定を返す"""
    if not os.path.exists(SETTINGS_FILE):
        return {}
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError as e:
        logger.error("設定ファイルが破損しています (%s): %s", SETTINGS_FILE, e)
        _quarantine(SETTINGS_FILE)
        return {}
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("設定の読み込みエラー (%s): %s", SETTINGS_FILE, e)
        return {}


def save_settings(settings: Dict[str, Any]) -> bool:
    """アプリケーション設定をアトミックに保存する"""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        _atomic_write_json(SETTINGS_FILE, settings)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("設定の保存エラー: %s", e)
        return False


# ---------------------------------------------------------------------------
# チャット履歴
# ---------------------------------------------------------------------------
def new_chat_id() -> str:
    """タイムスタンプ形式の重複しないチャットIDを発行する"""
    base = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    chat_id, n = base, 2
    while os.path.exists(_chat_path(chat_id)):
        chat_id = f"{base}_{n}"
        n += 1
    return chat_id


def save_chat_history(
    chat_id: str,
    model_name: str,
    history: List[Dict[str, Any]],
    n_ctx: int = 4096,
    temperature: float = 0.7,
    **extra: Any,
) -> bool:
    """チャット履歴とその時のモデル・パラメータ設定をJSON形式でアトミック保存する。

    extra には top_p / top_k / min_p / repeat_penalty / n_gpu_layers / system_prompt / title などを渡す。
    title を渡さない場合は既存ファイルの title を引き継ぐ。
    """
    if not chat_id:
        return False

    os.makedirs(CHATS_DIR, exist_ok=True)
    file_path = _chat_path(chat_id)

    data: Dict[str, Any] = {
        "id": chat_id,
        "model": model_name,
        "n_ctx": n_ctx,
        "temperature": temperature,
    }
    data.update(extra)
    if "title" not in data:
        existing = _read_json(file_path)
        if isinstance(existing, dict) and existing.get("title"):
            data["title"] = existing["title"]
    data["messages"] = history

    try:
        _atomic_write_json(file_path, data)
        _invalidate_cache(chat_id)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("チャット履歴保存エラー (%s): %s", chat_id, e)
        return False


def load_chat_histories() -> List[Dict[str, Any]]:
    """保存されているすべてのチャット履歴を読み込む（mtimeキャッシュ付き）。破損ファイルは退避する"""
    histories: List[Dict[str, Any]] = []
    if not os.path.exists(CHATS_DIR):
        return histories

    new_cache: Dict[str, tuple] = {}
    for filename in os.listdir(CHATS_DIR):
        if not filename.endswith(".json"):
            continue
        file_path = os.path.join(CHATS_DIR, filename)
        try:
            mtime = os.stat(file_path).st_mtime_ns
            cached = _chat_cache.get(filename)
            if cached and cached[0] == mtime:
                data = cached[1]
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not (isinstance(data, dict) and "id" in data):
                    continue
            new_cache[filename] = (mtime, data)
            # 呼び出し側が messages を変更してもキャッシュを汚さないよう浅くコピーして返す
            messages = data.get("messages")
            histories.append(dict(data, messages=list(messages) if isinstance(messages, list) else []))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.error("破損した履歴ファイルを検知しました (%s): %s", filename, e)
            _quarantine(file_path)
        except OSError as e:
            # ロック中などの一時的な失敗。正常ファイルを退避せず今回は読み飛ばす
            logger.warning("履歴ファイルを読み込めませんでした (%s): %s", filename, e)

    _chat_cache.clear()
    _chat_cache.update(new_cache)

    # ID（タイムスタンプ文字列）の降順（新しい順）にソート
    histories.sort(key=lambda x: x.get("id", ""), reverse=True)
    return histories


def delete_chat(chat_id: str, delete_images: bool = True) -> bool:
    """チャット履歴を削除する。delete_images=True なら添付画像のコピーも削除する"""
    path = _chat_path(chat_id)
    if not os.path.exists(path):
        return False

    image_paths: List[str] = []
    if delete_images:
        data = _read_json(path)
        if isinstance(data, dict):
            for msg in data.get("messages", []):
                image_paths.extend(msg.get("images") or [])
    try:
        os.remove(path)
        _invalidate_cache(chat_id)
    except OSError as e:
        logger.error("チャット削除エラー (%s): %s", chat_id, e)
        return False

    for p in image_paths:
        if _is_managed_image(p) and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    return True


def rename_chat(chat_id: str, title: str) -> bool:
    """チャットのタイトルを変更する。空文字を渡すと自動タイトルに戻す"""
    path = _chat_path(chat_id)
    data = _read_json(path)
    if not isinstance(data, dict):
        return False
    title = title.strip()
    if title:
        data["title"] = title
    else:
        data.pop("title", None)
    try:
        _atomic_write_json(path, data)
        _invalidate_cache(chat_id)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("チャット名変更エラー (%s): %s", chat_id, e)
        return False


def export_chat_markdown(chat: Dict[str, Any], path: str) -> None:
    """チャットを Markdown ファイルとして書き出す"""
    title = chat.get("title") or chat.get("id", "chat")
    lines = [f"# {title}", "", f"- model: {chat.get('model', '')}", f"- id: {chat.get('id', '')}", ""]
    for msg in chat.get("messages", []):
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append("")
        for img in msg.get("images") or []:
            lines.append(f"*(画像: {os.path.basename(img)})*")
        for att in msg.get("files") or []:
            lines.append(f"*(添付ファイル: {att.get('name', '')})*")
        lines.append(msg.get("content", ""))
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def new_image_path(ext: str = ".png") -> str:
    """貼り付けた画像などの保存先パス（app_data/images 内。ファイル名は重複しない）"""
    os.makedirs(IMAGES_DIR, exist_ok=True)
    name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8] + ext
    return os.path.join(IMAGES_DIR, name)


def save_image_copy(src_path: str) -> str:
    """添付画像を app_data/images にコピーして保存先パスを返す（元ファイルが移動・削除されても履歴が壊れない）"""
    src_abs = os.path.abspath(src_path)
    if _is_managed_image(src_abs):
        return src_abs
    os.makedirs(IMAGES_DIR, exist_ok=True)
    ext = os.path.splitext(src_abs)[1].lower() or ".png"
    # 時刻分解能が粗い環境で同時刻に複数枚コピーしても衝突しないよう uuid を付ける
    name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8] + ext
    dest = os.path.join(IMAGES_DIR, name)
    shutil.copy2(src_abs, dest)
    return dest


# ---------------------------------------------------------------------------
# プロジェクト（チャットをまとめるフォルダ）
#   app_data/projects/<id>.json
#   {id, name, model, overrides: {設定キー: 値}, files: [{name, text, truncated}], created}
#   プロジェクト内のチャットは、チャット側の JSON に "project_id" を持つ（チャット本体の保存先は従来どおり）
# ---------------------------------------------------------------------------
_project_cache: Dict[str, tuple] = {}   # {filename: (mtime_ns, data)}


def _project_path(project_id: str) -> str:
    return os.path.join(PROJECTS_DIR, f"{project_id}.json")


def rag_db_path(project_id: str) -> str:
    """プロジェクトの RAG 用インデックス（SQLite）のパス"""
    return os.path.join(RAG_DIR, f"{project_id}.db")


def new_project_id() -> str:
    base = "p" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    project_id, n = base, 2
    while os.path.exists(_project_path(project_id)):
        project_id = f"{base}_{n}"
        n += 1
    return project_id


def _normalize_project(data: Any) -> Optional[Dict[str, Any]]:
    """読み込んだ JSON を想定の形へ整える（壊れた項目は既定値へ戻す）。プロジェクトとして使えなければ None"""
    if not (isinstance(data, dict) and isinstance(data.get("id"), str) and data["id"]):
        return None
    files = []
    for f in data.get("files") or []:
        if isinstance(f, dict) and isinstance(f.get("text"), str):
            files.append({"name": str(f.get("name", "")), "text": f["text"], "truncated": bool(f.get("truncated"))})
    overrides = data.get("overrides")
    return {
        "id": data["id"],
        "name": str(data.get("name") or "無題のプロジェクト"),
        "model": str(data.get("model") or ""),
        "rag_model": str(data.get("rag_model") or ""),     # このプロジェクトの埋め込みモデル（空: グローバル設定の既定に従う）
        "overrides": dict(overrides) if isinstance(overrides, dict) else {},
        "files": files,
        "created": str(data.get("created") or ""),
    }


def save_project(project: Dict[str, Any]) -> bool:
    """プロジェクトをアトミックに保存する"""
    project_id = project.get("id")
    if not project_id:
        return False
    try:
        os.makedirs(PROJECTS_DIR, exist_ok=True)
        _atomic_write_json(_project_path(project_id), project)
        _project_cache.pop(f"{project_id}.json", None)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("プロジェクト保存エラー (%s): %s", project_id, e)
        return False


def create_project(name: str, model: str = "") -> Optional[Dict[str, Any]]:
    project = {
        "id": new_project_id(),
        "name": name.strip() or "無題のプロジェクト",
        "model": model or "",
        "rag_model": "",
        "overrides": {},
        "files": [],
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    return project if save_project(project) else None


def load_projects() -> List[Dict[str, Any]]:
    """すべてのプロジェクトを読み込む（mtime キャッシュ付き）。名前順。破損ファイルは退避する"""
    projects: List[Dict[str, Any]] = []
    if not os.path.exists(PROJECTS_DIR):
        return projects
    new_cache: Dict[str, tuple] = {}
    for filename in os.listdir(PROJECTS_DIR):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(PROJECTS_DIR, filename)
        try:
            mtime = os.stat(path).st_mtime_ns
            cached = _project_cache.get(filename)
            if cached and cached[0] == mtime:
                data = cached[1]
            else:
                with open(path, "r", encoding="utf-8") as f:
                    data = _normalize_project(json.load(f))
                if data is None:
                    continue
            new_cache[filename] = (mtime, data)
            # 呼び出し側が編集してもキャッシュを汚さないよう、可変部分をコピーして返す
            projects.append(dict(data, overrides=dict(data["overrides"]), files=[dict(f) for f in data["files"]]))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.error("破損したプロジェクトファイルを検知しました (%s): %s", filename, e)
            _quarantine(path)
        except OSError as e:
            logger.warning("プロジェクトファイルを読み込めませんでした (%s): %s", filename, e)
    _project_cache.clear()
    _project_cache.update(new_cache)
    projects.sort(key=lambda p: (p["name"].lower(), p["id"]))
    return projects


def delete_project(project_id: str) -> bool:
    """プロジェクトと、その中のチャット（添付画像のコピーを含む）をすべて削除する"""
    path = _project_path(project_id)
    if not os.path.exists(path):
        return False
    for chat in load_chat_histories():
        if chat.get("project_id") == project_id:
            delete_chat(chat["id"])
    try:
        os.remove(path)
        _project_cache.pop(f"{project_id}.json", None)
        for suffix in ("", ".rebuild", ".corrupted", "-journal"):    # RAG のインデックスも一緒に削除する
            try:
                os.remove(rag_db_path(project_id) + suffix)
            except OSError:
                pass
        return True
    except OSError as e:
        logger.error("プロジェクト削除エラー (%s): %s", project_id, e)
        return False