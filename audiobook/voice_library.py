# audiobook/voice_library.py
"""
Persistent Voice Library:
- Store voice prompts once; auto de-duplicate by SHA1.
- Browse and preview saved prompts (name, duration).
- Assign to speakers without re-uploading.
- Index stored in voice_library/library_index.json

Requires: pydub (uses ffmpeg)
"""

from __future__ import annotations
import os, json, shutil, hashlib
from pathlib import Path
from typing import Dict, List, Optional

LIB_DIR = Path("voice_library")
INDEX_PATH = LIB_DIR / "library_index.json"

def _ensure_dirs():
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    if not INDEX_PATH.exists():
        INDEX_PATH.write_text(json.dumps({"items": {}}, indent=2), encoding="utf-8")

def _sha1_of_file(path: Path, chunk_size: int = 1<<20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b: break
            h.update(b)
    return h.hexdigest()

def _probe_duration_sec(path: Path) -> Optional[float]:
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_file(str(path))
        return round(seg.duration_seconds, 3)
    except Exception:
        return None

def _load_index() -> Dict:
    _ensure_dirs()
    try:
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"items": {}}

def _save_index(idx: Dict) -> None:
    _ensure_dirs()
    INDEX_PATH.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")

def add_prompt(file_path: str, display_name: Optional[str] = None) -> Dict:
    """
    Import an audio prompt into the library with de-dup.
    Returns dict: {status, message, item:{hash, path, name, duration}}
    """
    _ensure_dirs()
    src = Path(file_path)
    if not src.exists():
        return {"status": "error", "message": f"File not found: {file_path}"}
    h = _sha1_of_file(src)
    idx = _load_index()
    if h in idx["items"]:
        item = idx["items"][h]
        return {
            "status": "exists",
            "message": f"Already in library: {item.get('name','(unnamed)')} ({h[:8]})",
            "item": {"hash": h, "path": item["path"], "name": item.get("name",""), "duration": item.get("duration")}
        }
    # Copy into library (keep original extension)
    ext = src.suffix.lower() or ".wav"
    dst = LIB_DIR / f"{h}{ext}"
    try:
        shutil.copyfile(src, dst)
    except Exception as e:
        return {"status": "error", "message": f"Copy failed: {e}"}
    dur = _probe_duration_sec(dst)
    name = (display_name or src.stem).strip() or h[:8]
    idx["items"][h] = {"path": str(dst.resolve()), "name": name, "duration": dur}
    _save_index(idx)
    return {
        "status": "added",
        "message": f"Saved to library as '{name}' ({h[:8]})",
        "item": {"hash": h, "path": str(dst.resolve()), "name": name, "duration": dur}
    }

def list_prompts() -> List[Dict]:
    """
    Returns list of items: [{hash, path, name, duration}]
    """
    idx = _load_index()
    out = []
    for h, meta in idx.get("items", {}).items():
        out.append({"hash": h, "path": meta["path"], "name": meta.get("name",""), "duration": meta.get("duration")})
    # sort by name then hash
    return sorted(out, key=lambda x: (x.get("name","").lower(), x["hash"]))

def get_item(hash_prefix: str) -> Optional[Dict]:
    """
    Get item by full hash or unique prefix.
    """
    items = list_prompts()
    matches = [it for it in items if it["hash"].startswith(hash_prefix.lower())]
    if len(matches) == 1:
        return matches[0]
    # if multiple/none, try exact
    for it in items:
        if it["hash"] == hash_prefix.lower():
            return it
    return None
