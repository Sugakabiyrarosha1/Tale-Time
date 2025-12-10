# audiobook/bgm_orchestrator.py
"""
Background-music (BGM) pipeline using AudioX 11s tiles:
- Map emotions -> prompt templates
- Generate ~11s clips via external AudioX runner
- Option: generate ONE tile per unique emotion and reuse everywhere
- Loop/trim to match scene duration
- Crossfade between scenes (DJ-like)
- Duck under narration using sidechain compression

Requires:
  - ffmpeg in PATH
  - Env:
      AUDIOX_PY  = path to AudioX env python (e.g., C:\Miniconda3\envs\AudioX\python.exe)
      AUDIOX_DIR = path to external/AudioX repo (contains call_audiox.py)
"""

import os
import subprocess
import tempfile
import math
from pathlib import Path
from typing import List, Dict, Optional

EMOTION_PROMPTS = {
    "Surprise": "bright risers, swells, transitional tension, cinematic, seamless underscore",
    "Angry": "driving percussion, dark minor chords, distorted synths, aggressive cinematic underscore",
    "Sad": "soft piano, slow strings, minor key, low energy, emotional underscore",
    "Happy": "acoustic guitar, upbeat rhythm, major key, light cinematic underscore",
    "Fear": "tense drones, pulsing bass, dark cinematic mood, suspense underscore",
    "Neutral": "steady ambient underscore, gentle pads, neutral cinematic bed",
    "Low": "warm drones, sparse textures, very low energy, minimal underscore",
    "Hate": "harsh textures, gritty percussion, dissonant underscore, dark mood"
}

def emotion_to_prompt(emotion: str) -> str:
    key = (emotion or "Neutral").capitalize()
    desc = EMOTION_PROMPTS.get(key, EMOTION_PROMPTS["Neutral"])
    return f"A music for an audiobook sentence conveying {key}, {desc}, cinematic, seamless underscore"

def _run_ffmpeg(args: List[str]) -> None:
    p = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", errors="ignore") or "ffmpeg failed")

def _audiox_script_path() -> Path:
    audiox_dir = os.environ.get("AUDIOX_DIR", str((Path(__file__).parents[1] / "external" / "AudioX").resolve()))
    script = Path(audiox_dir) / "call_audiox.py"
    if not script.exists():
        raise FileNotFoundError(
            f"AudioX caller not found at {script}.\n"
            "Set AUDIOX_DIR to your external/AudioX folder and ensure call_audiox.py exists."
        )
    return script

def generate_music_tile(prompt: str, out_wav: Path, seconds: int = 11) -> Path:
    """Call external/AudioX/call_audiox.py in the AudioX env to generate a ~11s WAV."""
    audiox_py = os.environ.get("AUDIOX_PY", "python")
    script = _audiox_script_path()
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [audiox_py, str(script), "--prompt", prompt, "--seconds", str(seconds), "--out", str(out_wav)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"AudioX call failed.\nCMD: {' '.join(cmd)}\n{err}")
    return out_wav

def loop_or_trim(clip: Path, target_seconds: float, out_wav: Path) -> Path:
    """Loop the 11s tile to >= target, then trim with gentle fades."""
    clip = Path(clip); out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if target_seconds <= 0.2:
        raise ValueError("target_seconds too small")

    repeats = max(1, int(math.ceil(target_seconds / 11.0)))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        list_txt = td / "list.txt"
        with open(list_txt, "w", encoding="utf-8") as f:
            for _ in range(repeats):
                f.write(f"file '{clip.as_posix()}'\n")
        tmp_concat = td / "concat.wav"
        _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(tmp_concat)])

        # trim + fades (50ms in, 100ms out)
        _run_ffmpeg([
            "-i", str(tmp_concat),
            "-t", f"{target_seconds:.3f}",
            "-af", "afade=t=in:ss=0:d=0.05,afade=t=out:st={}:d=0.1".format(max(0.0, target_seconds - 0.1)),
            str(out_wav)
        ])
    return out_wav

def crossfade_sequence(clips: List[Path], xfade_seconds: float, out_wav: Path) -> Path:
    """Crossfade a sequence using acrossfade tri windows."""
    clips = [Path(c) for c in clips]
    out_wav = Path(out_wav); out_wav.parent.mkdir(parents=True, exist_ok=True)
    if not clips:
        raise ValueError("No clips provided")

    if len(clips) == 1:
        _run_ffmpeg(["-i", str(clips[0]), "-c:a", "pcm_s16le", str(out_wav)])
        return out_wav

    inputs = []
    for c in clips:
        inputs += ["-i", str(c)]

    filter_parts = []
    prev = "0:a"
    for i in range(1, len(clips)):
        cur = f"{i}:a"
        out = f"a{i:02d}"
        filter_parts.append(f"[{prev}][{cur}]acrossfade=d={xfade_seconds}:c1=tri:c2=tri[{out}]")
        prev = out

    filtergraph = ";".join(filter_parts)
    _run_ffmpeg(inputs + ["-filter_complex", filtergraph, "-map", f"[{prev}]", "-c:a", "pcm_s16le", str(out_wav)])
    return out_wav

def duck_and_mix(voice_path: Path, music_path: Path, out_mp3: Path,
                 baseline_db: float = -12.0, duck_threshold: float = 0.015,
                 ratio: float = 8.0, attack_ms: int = 200, release_ms: int = 800) -> Path:
    """Sidechain compress music against voice."""
    voice_path = Path(voice_path); music_path = Path(music_path); out_mp3 = Path(out_mp3)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)

    filter_complex = (
        f"[1:a]volume={10**(baseline_db/20.0)}[bg];"
        f"[0:a][bg]sidechaincompress=threshold={duck_threshold}:ratio={ratio}:attack={attack_ms}:release={release_ms}[mix]"
    )
    _run_ffmpeg([
        "-i", str(voice_path),
        "-i", str(music_path),
        "-filter_complex", filter_complex,
        "-map", "[mix]",
        "-c:a", "mp3", "-b:a", "192k",
        str(out_mp3)
    ])
    return out_mp3

def build_bgm_for_scenes(
    scenes: List[Dict],
    xfade_seconds: float,
    out_dir: Path,
    reuse_per_emotion: bool = True,
    emotion_tile_cache: Optional[Dict[str, Path]] = None,
) -> Path:
    """
    scenes: list of { 'emotion': str, 'duration': float } in order.
    If reuse_per_emotion=True, generate ONE 11s tile per emotion and reuse it.
    Returns path to crossfaded bgm wav.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache = {} if emotion_tile_cache is None else dict(emotion_tile_cache)

    def get_tile_for_emotion(em: str) -> Path:
        key = (em or "Neutral").capitalize()
        if reuse_per_emotion and key in cache and Path(cache[key]).exists():
            return Path(cache[key])
        prompt = emotion_to_prompt(key)
        raw = out_dir / f"tile_{key}_raw.wav"
        generate_music_tile(prompt, raw, seconds=11)
        cache[key] = raw
        return raw

    tiles_fit = []
    for i, sc in enumerate(scenes):
        key = (sc.get("emotion") or "Neutral").capitalize()
        raw_tile = get_tile_for_emotion(key)
        fit = out_dir / f"tile_{i:03d}_{key}_fit.wav"
        loop_or_trim(raw_tile, float(sc.get("duration", 5.0)), fit)
        tiles_fit.append(fit)

    bgm_wav = out_dir / "bgm_crossfaded.wav"
    crossfade_sequence(tiles_fit, xfade_seconds=xfade_seconds, out_wav=bgm_wav)
    return bgm_wav
