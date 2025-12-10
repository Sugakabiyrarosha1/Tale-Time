# file: audiobook/audiobook_app.py
import os, json, traceback, shutil
from pathlib import Path
import gradio as gr

from audiobook_backend import TTSOrchestrator, parse_script, safe_name

# Groq tagger (uses inline key inside the file)
import importlib.util, sys
TAGGER_PATH = Path(__file__).parent / "deepseek_dialogue_tagger_groq.py"
spec = importlib.util.spec_from_file_location("deepseek_dialogue_tagger_groq", str(TAGGER_PATH))
tagger = importlib.util.module_from_spec(spec); sys.modules[spec.name] = tagger; spec.loader.exec_module(tagger)

OUT_DIR = Path("outputs")
PROMPTS_DIR = Path("prompts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONF = 0.5
DEFAULT_SEG_TOK = 80  # smaller default for CPU stability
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
        # If converter is None, pydub can't find ffmpeg
        return bool(getattr(AudioSegment, "converter", None))
    except Exception:
        return False

# ---------- SINGLETON orchestrator (no model reloads) ----------
_ORCH: TTSOrchestrator | None = None

def get_orch() -> TTSOrchestrator:
    global _ORCH
    if _ORCH is None:
        _ORCH = TTSOrchestrator(
            model_dir="checkpoints",
            out_dir=str(OUT_DIR),
            use_fp16=False, use_deepspeed=False, use_cuda_kernel=False,
            max_text_tokens_per_segment=int(DEFAULT_SEG_TOK),
            conf_thresh=float(DEFAULT_CONF),
            base_pause_s=0.35,
        )
    return _ORCH

# ---------- Groq auto-tag ----------
def auto_tag_with_groq(user_input, groq_model, max_characters, min_cast, chunk_chars, scan_chars, stream):
    try:
        tmp_out = OUT_DIR / "tagged_transcript.txt"
        tagger.run_pipeline(
            input_value=user_input.strip(),
            out_path=str(tmp_out),
            groq_model=groq_model.strip(),
            max_characters=int(max_characters),
            chunk_chars=int(chunk_chars),
            forced_cast=None,
            scan_chars=int(scan_chars),
            min_cast=int(min_cast),
            stream=bool(stream),
        )
        tagged = tmp_out.read_text(encoding="utf-8")
        meta = {"characters": int(max_characters), "model": groq_model}
        return gr.update(value=tagged), "Tagged successfully.", json.dumps(meta, indent=2)
    except Exception as e:
        tb = traceback.format_exc()
        _log_err(f"[AUTO-TAG ERROR] {e}\n{tb}")
        return gr.update(value=""), f"Tagging error: {e}", None

# ---------- Speaker extraction & mapping ----------
def list_speakers(script_text: str):
    try:
        lines = parse_script(script_text)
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

def _copy_prompt_to_repo(speaker: str, src_path: str) -> str:
    """
    Copy uploaded/recorded temp file into ./prompts with a stable name.
    Returns the new absolute path.
    """
    spk_name = safe_name(speaker)
    dst = PROMPTS_DIR / f"{spk_name}.wav"
    try:
        # Always copy to WAV extension; if mp3/flac uploaded, IndexTTS2 handles path; keeping .wav is fine too
        shutil.copyfile(src_path, dst)
        return str(dst.resolve())
    except Exception:
        # If copy fails, fall back to original path
        return src_path

def set_prompt_for_speaker(speaker: str, file: str, state_map: dict):
    state_map = dict(state_map or {})
    if not speaker:
        return state_map, "Select a speaker first.", json.dumps(state_map, indent=2)
    if not file:
        return state_map, f"No file provided for {speaker}.", json.dumps(state_map, indent=2)
    # Ensure path exists
    if not Path(file).exists():
        return state_map, f"File not found: {file}", json.dumps(state_map, indent=2)
    # Copy temp file to stable path inside repo
    stable = _copy_prompt_to_repo(speaker, file)
    state_map[speaker] = stable
    return state_map, f"Assigned prompt for [{speaker}] → {stable}", json.dumps(state_map, indent=2)

# ---------- Build / render ----------
def run_build(script_text: str,
              speaker_map: dict,
              chapter_name: str,
              conf_thresh: float,
              seg_tokens: int,
              verbose: bool,
              use_random: bool):
    if not script_text.strip():
        return "Paste or auto-tag a script first.", None, None

    if not _ffmpeg_status():
        return ("FFmpeg not found. Install it and ensure it's on PATH "
                "(e.g., `scoop install ffmpeg` on Windows). Then restart PowerShell."), None, None

    try:
        orch = get_orch()
        # Update runtime knobs without rebuilding models
        orch.conf_thresh = float(conf_thresh)
        orch.max_text_tokens_per_segment = int(seg_tokens)

        # Feed speaker prompts
        for spk, path in (speaker_map or {}).items():
            orch.set_speaker(spk, path)

        # (Optional) trim extremely long scripts on CPU: uncomment to test stability
        # script_text = "\n".join(script_text.splitlines()[:120])

        manifest = orch.run(
            script_text=script_text,
            speaker_prompts=speaker_map or {},
            chapter_name=chapter_name or "chapter",
            use_random=use_random,
            verbose=verbose,
        )
        mp3 = manifest["outputs"]["voice_only_mp3"]
        return "Done.", mp3, json.dumps(manifest, ensure_ascii=False, indent=2)

    except Exception as e:
        tb = traceback.format_exc()
        _log_err(f"[RENDER ERROR] {e}\n{tb}")
        return f"Error: {e}", None, None

# ---------- UI ----------
with gr.Blocks(title="Audiobook Builder (IndexTTS2 + Groq Tagger)") as demo:
    gr.Markdown("## URL/PDF/Text → Tagged Script → Multi-Speaker Audiobook (8-slider emotions)")

    # ---- Tab 1: Auto-tag (Groq) ----
    with gr.Tab("1) Auto-tag (Groq)"):
        with gr.Row():
            src = gr.Textbox(lines=10, label="INPUT (URL, .pdf/.txt path, or literal text)")
            tag_info = gr.Markdown("Uses inline GROQ_API_KEY defined in the tagger file.")
        with gr.Row():
            groq_model = gr.Dropdown(
                choices=["llama-3.1-8b-instant", "llama-3.1-70b-instant"],
                value="llama-3.1-8b-instant", label="Groq model",
            )
            max_characters = gr.Slider(2, 20, value=12, step=1, label="Max characters in cast")
            min_cast = gr.Slider(1, 6, value=1, step=1, label="Minimum cast size")
            chunk_chars = gr.Slider(2000, 12000, value=6000, step=500, label="Characters per chunk")
            scan_chars = gr.Slider(5000, 80000, value=40000, step=5000, label="Scan characters for cast inference")
            stream = gr.Checkbox(value=True, label="Stream Groq responses")
        tag_btn = gr.Button("Auto-tag with Groq")
        tag_meta = gr.Code(label="Tagging meta (JSON)", interactive=False)
        tagged_script = gr.Textbox(lines=20, label="Tagged Script (editable)")

        tag_btn.click(
            auto_tag_with_groq,
            inputs=[src, groq_model, max_characters, min_cast, chunk_chars, scan_chars, stream],
            outputs=[tagged_script, tag_info, tag_meta],
        )

    # ---- Tab 2: Assign Voices & Render ----
    with gr.Tab("2) Assign Voices & Render"):
        with gr.Row():
            script = tagged_script  # reuse from Tab 1
            info = gr.Markdown("Paste tagged lines here or use the Auto-tag tab first.")
        with gr.Row():
            extract = gr.Button("Extract Speakers from Script")
            speakers = gr.Dropdown(choices=[], label="Speakers")
            prompt_uploader = gr.Audio(
                label="Upload/record reference voice for selected speaker",
                sources=["upload", "microphone"],
                type="filepath",
            )
            mapping_state = gr.State({})
            status = gr.Markdown()
        mapping_preview = gr.Code(
            label="Current speaker → prompt map (JSON)",
            language="json",
        )

        assign_btn = gr.Button("Assign prompt to selected speaker")

        with gr.Accordion("Engine Settings", open=False):
            chapter = gr.Textbox(value="chapter_1", label="Chapter name")
            conf = gr.Slider(0.0, 1.0, value=DEFAULT_CONF, step=0.05, label="Emotion confidence threshold τ")
            seg_tok = gr.Slider(20, 300, value=DEFAULT_SEG_TOK, step=2, label="Max text tokens per segment")
            verbose = gr.Checkbox(value=False, label="Verbose inference logs")
            use_random = gr.Checkbox(value=False, label="Enable randomness")

        run_btn = gr.Button("Render Audiobook")
        out_audio = gr.Audio(label="Chapter Voice Only (MP3)")
        out_manifest = gr.Code(label="manifest.json", language="json")

        # wiring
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
        run_btn.click(
            run_build,
            inputs=[script, mapping_state, chapter, conf, seg_tok, verbose, use_random],
            outputs=[status, out_audio, out_manifest],
        )

if __name__ == "__main__":
    demo.queue()  # Gradio 5: keep a queue; no args
    demo.launch(server_name="127.0.0.1", server_port=7871, show_error=True)
