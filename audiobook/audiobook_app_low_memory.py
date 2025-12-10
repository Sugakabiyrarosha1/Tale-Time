# audiobook/audiobook_app_low_memory.py
# Memory-optimized version for systems with limited RAM
import os, json, traceback, shutil
from pathlib import Path
from typing import Union
import gradio as gr

# Set memory optimizations
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from audiobook_backend import TTSOrchestrator, parse_script, safe_name

# NEW: summarizer/screener (Groq + heuristic fallback) with characters
from content_screener_groq import screen_story

# NEW: voice library helpers
from voice_library import add_prompt as vl_add, list_prompts as vl_list, get_item as vl_get

OUT_DIR = Path("outputs")
PROMPTS_DIR = Path("prompts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

# Lower memory defaults
DEFAULT_CONF = 0.5
DEFAULT_SEG_TOK = 40  # Reduced for memory
LOG_PATH = OUT_DIR / "audiobook_error.log"

# ---------- logging ----------
def _log_err(msg: str):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# ---------- ffmpeg presence ----------
def _ffmpeg_status():
    try:
        from pydub import AudioSegment
        return bool(getattr(AudioSegment, "converter", None))
    except Exception:
        return False

# ---------- SINGLETON orchestrator (no model reloads) ----------
_ORCH: Union[TTSOrchestrator, None] = None

def get_orch() -> TTSOrchestrator:
    global _ORCH
    if _ORCH is None:
        _ORCH = TTSOrchestrator(
            model_dir="checkpoints",
            out_dir=str(OUT_DIR),
            use_fp16=False,  # Disabled for stability
            use_deepspeed=False, 
            use_cuda_kernel=False,
            max_text_tokens_per_segment=int(DEFAULT_SEG_TOK),
            conf_thresh=float(DEFAULT_CONF),
            base_pause_s=0.35,
        )
        _ORCH.set_serial_mode(True)  # enforce strict serialization
    return _ORCH

# ---------- Speaker extraction ----------
def parse_script_safe(text: str):
    try:
        return parse_script(text)
    except Exception as e:
        _log_err(f"[PARSE ERROR] {e}")
        return []

def list_speakers(script_text: str):
    try:
        lines = parse_script_safe(script_text)
        spks = sorted({ln.speaker for ln in lines})
        return (
            gr.update(choices=spks, value=(spks[0] if spks else None)),
            gr.update(value=f"Found speakers: {', '.join(spks) if spks else '(none)'}"),
            json.dumps({}, indent=2),
        )
    except Exception as e:
        tb = traceback.format_exc()
        _log_err(f"[PARSE ERROR] {e}\n{tb}")
        return (
            gr.update(choices=[], value=None),
            gr.update(value=f"Parse error: {e}"),
            json.dumps({}, indent=2),
        )

# ---------- Copy into prompts/ for per-run mapping ----------
def _copy_prompt_to_repo(speaker: str, src_path: str) -> str:
    spk_name = safe_name(speaker)
    dst = PROMPTS_DIR / f"{spk_name}.wav"
    try:
        shutil.copyfile(src_path, dst)
        return str(dst.resolve())
    except Exception:
        return src_path

def set_prompt_for_speaker(speaker: str, file: str, state_map: dict):
    state_map = dict(state_map or {})
    if not speaker:
        return state_map, "Select a speaker first.", json.dumps(state_map, indent=2)
    if not file:
        return state_map, f"No file provided for {speaker}.", json.dumps(state_map, indent=2)
    if not Path(file).exists():
        return state_map, f"File not found: {file}", json.dumps(state_map, indent=2)
    stable = _copy_prompt_to_repo(speaker, file)
    state_map[speaker] = stable
    return state_map, f"Assigned prompt for [{speaker}] → {stable}", json.dumps(state_map, indent=2)

# ---------- Voice Library helpers ----------
def _fmt_item_label(item: dict) -> str:
    name = item.get("name","(unnamed)")
    dur = item.get("duration")
    dur_s = f"{dur:.1f}s" if isinstance(dur, (int,float)) else "?"
    return f"{name} [{dur_s}] ({item['hash'][:8]})"

def vl_refresh():
    items = vl_list()
    if not items:
        return gr.update(choices=[], value=None), gr.update(visible=False, value=None), "[]", "No items in library yet."
    labels = [_fmt_item_label(it) for it in items]
    return gr.update(choices=labels, value=labels[0]), gr.update(visible=True, value=None), json.dumps(items, indent=2), f"{len(items)} item(s) found."

def vl_preview(selected_label: str):
    if not selected_label:
        return gr.update(visible=False, value=None), "(no selection)"
    import re
    m = re.search(r"\(([0-9a-fA-F]{8,40})\)$", selected_label.strip())
    if not m:
        return gr.update(visible=False, value=None), "Invalid label format."
    hp = m.group(1)
    item = vl_get(hp)
    if not item:
        return gr.update(visible=False, value=None), f"No library item for hash/prefix {hp}"
    return gr.update(visible=True, value=item["path"]), f"Selected: {item.get('name','(unnamed)')} ({item['hash'][:8]})"

def vl_save_new(file_path: str, display_name: str):
    if not file_path:
        return "Upload or record a file first.", *vl_refresh()
    res = vl_add(file_path, display_name.strip() or None)
    msg = f"{res['status'].upper()}: {res['message']}"
    dd, aud, js, info = vl_refresh()
    return msg, dd, aud, js, info

def assign_selected_library_to_speaker(speaker: str, selected_label: str, state_map: dict):
    state_map = dict(state_map or {})
    if not speaker:
        return state_map, "Select a speaker first.", json.dumps(state_map, indent=2)
    if not selected_label:
        return state_map, "Select a library item first.", json.dumps(state_map, indent=2)
    import re
    m = re.search(r"\(([0-9a-fA-F]{8,40})\)$", selected_label.strip())
    if not m:
        return state_map, "Invalid library selection.", json.dumps(state_map, indent=2)
    hp = m.group(1)
    item = vl_get(hp)
    if not item:
        return state_map, f"No library item for {hp}", json.dumps(state_map, indent=2)
    state_map[speaker] = item["path"]
    return state_map, f"Assigned library sample [{item.get('name','(unnamed)')}] to [{speaker}].", json.dumps(state_map, indent=2)

# ---------- Build / render (memory optimized) ----------
def run_build(script_text: str,
              speaker_map: dict,
              chapter_name: str,
              conf_thresh: float,
              seg_tokens: int,
              verbose: bool,
              use_random: bool,
              bgm_enabled: bool,
              scene_window_lines: int,
              xfade_seconds: float,
              baseline_db: float,
              duck_threshold: float,
              ratio: float,
              attack_ms: int,
              release_ms: int):
    if not script_text.strip():
        return "Paste a tagged script first.", None, None

    if not _ffmpeg_status():
        return ("FFmpeg not found. Install it and ensure it's on PATH "
                "(e.g., `scoop install ffmpeg` on Windows). Then restart PowerShell."), None, None

    try:
        # Force garbage collection before starting
        import gc
        gc.collect()
        
        orch = get_orch()
        orch.conf_thresh = float(conf_thresh)
        orch.max_text_tokens_per_segment = int(seg_tokens)

        # Feed speaker prompts
        for spk, path in (speaker_map or {}).items():
            orch.set_speaker(spk, path)

        # Disable BGM for memory optimization
        if bgm_enabled:
            print("⚠️ BGM disabled for memory optimization")

        manifest = orch.run(
            script_text=script_text,
            speaker_prompts=speaker_map or {},
            chapter_name=chapter_name or "chapter",
            use_random=use_random,
            verbose=verbose,
            bgm_enabled=False,  # Force disabled
            scene_window_lines=int(scene_window_lines),
            xfade_seconds=float(xfade_seconds),
            baseline_db=float(baseline_db),
            duck_threshold=float(duck_threshold),
            ratio=float(ratio),
            attack_ms=int(attack_ms),
            release_ms=int(release_ms),
        )
        mp3 = manifest["outputs"]["voice_only_mp3"]
        
        # Force cleanup
        gc.collect()
        
        return "Done.", mp3, json.dumps(manifest, ensure_ascii=False, indent=2)

    except Exception as e:
        tb = traceback.format_exc()
        _log_err(f"[RENDER ERROR] {e}\n{tb}")
        return f"Error: {e}", None, None

# ---------- UI ----------
with gr.Blocks(title="Audiobook Builder (Low Memory Mode)") as demo:
    gr.Markdown("## Low Memory Audiobook Builder")
    gr.Markdown("**⚠️ Memory-optimized version. BGM disabled. Use shorter scripts.**")

    # ---- Tab 1: Manual Tagged Script Input ----
    with gr.Tab("1) Tagged Script Input"):
        with gr.Row():
            script = gr.Textbox(lines=10, label="Tagged Script (format: [Speaker] line)")
            info = gr.Markdown("Paste your tagged script here. Format: [Speaker] dialogue")
        with gr.Row():
            extract = gr.Button("Extract Speakers from Script")
            speakers = gr.Dropdown(choices=[], label="Speakers")

            # Voice Library Panel
            with gr.Column():
                gr.Markdown("### Voice Library")
                lib_info = gr.Markdown("")
                lib_list = gr.Dropdown(choices=[], label="Saved samples")
                lib_preview = gr.Audio(label="Preview selected", visible=False)
                lib_refresh_btn = gr.Button("Refresh Library")
                assign_from_lib_btn = gr.Button("Assign Selected to Speaker")

                # Upload new into library
                lib_uploader = gr.Audio(
                    label="Upload/record to save in Library",
                    sources=["upload","microphone"],
                    type="filepath",
                )
                lib_name = gr.Textbox(label="Display name (optional)")
                lib_save_btn = gr.Button("Save to Library (de-dup)")
                lib_raw_json = gr.Code(label="Library Items (JSON)", language="json")

            # Direct prompt (still supported)
            with gr.Column():
                gr.Markdown("### Direct Prompt for This Run")
                prompt_uploader = gr.Audio(
                    label="Upload/record reference voice for selected speaker",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                assign_btn = gr.Button("Assign This Prompt")

            mapping_state = gr.State({})
            status = gr.Markdown()

        mapping_preview = gr.Code(
            label="Current speaker → prompt map (JSON)",
            language="json",
        )

        with gr.Accordion("Engine Settings (Memory Optimized)", open=False):
            chapter = gr.Textbox(value="chapter_1", label="Chapter name")
            conf = gr.Slider(0.0, 1.0, value=DEFAULT_CONF, step=0.05, label="Emotion confidence threshold τ")
            seg_tok = gr.Slider(20, 100, value=DEFAULT_SEG_TOK, step=2, label="Max text tokens per segment (lower = less memory)")
            verbose = gr.Checkbox(value=False, label="Verbose inference logs")
            use_random = gr.Checkbox(value=False, label="Enable randomness")

        run_btn = gr.Button("Render Audiobook (Low Memory Mode)")
        out_audio = gr.Audio(label="Output Audio (MP3)")
        out_manifest = gr.Code(label="manifest.json", language="json")

        # Wiring
        extract.click(
            list_speakers,
            inputs=[script],
            outputs=[speakers, info, mapping_preview],
        )

        assign_btn.click(
            set_prompt_for_speaker,
            inputs=[speakers, prompt_uploader, mapping_state],
            outputs=[mapping_state, status, mapping_preview],
        )

        lib_refresh_btn.click(
            vl_refresh,
            inputs=[],
            outputs=[lib_list, lib_preview, lib_raw_json, lib_info]
        )

        _dd, _aud, _js, _inf = vl_refresh()
        lib_list.value = _dd
        lib_preview.value = _aud
        lib_raw_json.value = _js
        lib_info.value = _inf

        lib_list.change(
            vl_preview,
            inputs=[lib_list],
            outputs=[lib_preview, lib_info]
        )
        
        lib_save_btn.click(
            vl_save_new,
            inputs=[lib_uploader, lib_name],
            outputs=[status, lib_list, lib_preview, lib_raw_json, lib_info]
        )
        
        assign_from_lib_btn.click(
            assign_selected_library_to_speaker,
            inputs=[speakers, lib_list, mapping_state],
            outputs=[mapping_state, status, mapping_preview]
        )

        run_btn.click(
            run_build,
            inputs=[script, mapping_state, chapter, conf, seg_tok, verbose, use_random,
                    gr.State(False), gr.State(3), gr.State(2.0), gr.State(-12), gr.State(0.015),
                    gr.State(8.0), gr.State(200), gr.State(800)],
            outputs=[status, out_audio, out_manifest],
        )

if __name__ == "__main__":
    # STRICT: single job at a time to avoid RAM spikes
    demo.queue(max_size=1)
    demo.launch(server_name="127.0.0.1", server_port=7872, show_error=True)

