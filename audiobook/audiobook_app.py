# audiobook/audiobook_app.py
import os, json, traceback, shutil
from pathlib import Path
from typing import Union
import gradio as gr

from audiobook_backend import TTSOrchestrator, parse_script, safe_name

# NEW: summarizer/screener (Groq + heuristic fallback) with characters
from content_screener_groq import screen_story

# NEW: voice library helpers
from voice_library import add_prompt as vl_add, list_prompts as vl_list, get_item as vl_get

# Optional: Groq tagger (you already have this file and key)
import importlib.util, sys
TAGGER_PATH = Path(__file__).parent / "deepseek_dialogue_tagger_groq.py"
spec = importlib.util.spec_from_file_location("deepseek_dialogue_tagger_groq", str(TAGGER_PATH))
tagger = importlib.util.module_from_spec(spec); sys.modules[spec.name] = tagger; spec.loader.exec_module(tagger)

OUT_DIR = Path("outputs")
PROMPTS_DIR = Path("prompts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONF = 0.5
DEFAULT_SEG_TOK = 80  # small default for CPU stability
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
            use_fp16=False, use_deepspeed=False, use_cuda_kernel=False,
            max_text_tokens_per_segment=int(DEFAULT_SEG_TOK),
            conf_thresh=float(DEFAULT_CONF),
            base_pause_s=0.35,
        )
        _ORCH.set_serial_mode(True)  # enforce strict serialization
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

# ---------- Copy into prompts/ for per-run mapping (still supported) ----------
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

# ---------- Voice Library helpers (UI) ----------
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
    # parse hash from "(xxxxxxxx)"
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
    # refresh list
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

# ---------- Wiki-style renderer for Summary tab ----------
def _render_wiki_markdown(res: dict) -> str:
    story_summary = res.get("story_summary","(no summary)")
    age_rating = res.get("age_rating","All Ages")
    has_happy = "Yes" if bool(res.get("has_happy_ending", False)) else "No"
    themes = res.get("themes", []) or []
    flags  = res.get("flags", []) or []
    notes  = res.get("notes","")
    characters = res.get("characters", []) or []

    md = []
    md.append("# 📚 Story Wiki Overview\n")
    md.append("**This page is auto-generated to help parents quickly review a story before producing the audiobook.**\n")

    md.append("## Story Summary")
    md.append(story_summary.strip() + "\n")

    md.append("## Suitability")
    md.append(f"- **Age Rating:** {age_rating}")
    md.append(f"- **Happy Ending:** {has_happy}")
    if themes:
        md.append(f"- **Themes:** " + ", ".join(themes))
    if flags:
        md.append("- **Red Flags:**")
        for f in flags:
            md.append(f"  - {f}")
    if notes:
        md.append(f"- **Notes for Parents:** {notes}")
    md.append("")

    md.append("## Characters")
    if not characters:
        md.append("_No characters extracted._\n")
    else:
        md.append("**Cast**")
        for c in characters:
            anchor = c.get("name","Character").strip().replace(" ", "-")
            md.append(f"- [{c.get('name','Character')}]({'#' + anchor})")
        md.append("")
        for c in characters:
            name = c.get("name","Character").strip()
            role = c.get("role","Character").strip()
            summ = c.get("summary","").strip()
            anchor = name.replace(" ","-")
            md.append(f"### {name} — _{role}_")
            if summ:
                md.append(summ)
            else:
                md.append("_No summary available._")
            md.append("")
    md.append("> If this looks good, continue to **Auto-tag** → **Assign Voices & Render**.")
    return "\n".join(md)

# ---------- Build / render ----------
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
        return "Paste or auto-tag a script first.", None, None

    if not _ffmpeg_status():
        return ("FFmpeg not found. Install it and ensure it's on PATH "
                "(e.g., `scoop install ffmpeg` on Windows). Then restart PowerShell."), None, None

    try:
        orch = get_orch()
        orch.conf_thresh = float(conf_thresh)
        orch.max_text_tokens_per_segment = int(seg_tokens)

        # Feed speaker prompts (can be direct path or library path)
        for spk, path in (speaker_map or {}).items():
            orch.set_speaker(spk, path)

        manifest = orch.run(
            script_text=script_text,
            speaker_prompts=speaker_map or {},
            chapter_name=chapter_name or "chapter",
            use_random=use_random,
            verbose=verbose,
            bgm_enabled=bgm_enabled,
            scene_window_lines=int(scene_window_lines),
            xfade_seconds=float(xfade_seconds),
            baseline_db=float(baseline_db),
            duck_threshold=float(duck_threshold),
            ratio=float(ratio),
            attack_ms=int(attack_ms),
            release_ms=int(release_ms),
        )
        mp3 = manifest["outputs"]["final_mix_mp3"] if bgm_enabled and "final_mix_mp3" in manifest["outputs"] else manifest["outputs"]["voice_only_mp3"]
        return "Done.", mp3, json.dumps(manifest, ensure_ascii=False, indent=2)

    except Exception as e:
        tb = traceback.format_exc()
        _log_err(f"[RENDER ERROR] {e}\n{tb}")
        return f"Error: {e}", None, None

# ---------- UI ----------
with gr.Blocks(title="Audiobook Builder (Wiki → Tag → Voices → Render)") as demo:
    gr.Markdown("## Parent Safety Wiki → Auto-tag → Multi-Speaker Audiobook (with optional background music)")

    # ---- Tab 0: Summary & Safety (Wiki) ----
    with gr.Tab("0) Summary & Safety (Wiki)"):
        with gr.Row():
            story_in = gr.Textbox(lines=14, label="Paste full story text (or large excerpt)")
        with gr.Row():
            groq_model_scr = gr.Dropdown(
                choices=["llama-3.1-8b-instant","llama-3.1-70b-instant"],
                value="llama-3.1-8b-instant", label="Groq model (optional)"
            )
            check_btn = gr.Button("Build Wiki Summary")
        wiki_md = gr.Markdown(value="(Your wiki summary will appear here.)")

        with gr.Accordion("Raw Fields (optional)", open=False):
            summary = gr.Textbox(lines=4, label="Story Summary", interactive=False)
            age = gr.Textbox(label="Age Rating", interactive=False)
            happy = gr.Textbox(label="Happy Ending?", interactive=False)
            themes = gr.Textbox(label="Themes", interactive=False)
            flags  = gr.Textbox(label="Red Flags", interactive=False)
            notes = gr.Textbox(lines=3, label="Notes for Parents", interactive=False)
            chars_json = gr.Code(label="Characters (JSON)", language="json")

        def _ui_screen(story_text, mdl):
            try:
                res = screen_story(story_text or "", groq_model=mdl)
                md = _render_wiki_markdown(res)
                return (
                    md,
                    res.get("story_summary",""),
                    res.get("age_rating",""),
                    "Yes" if bool(res.get("has_happy_ending", False)) else "No",
                    ", ".join(res.get("themes", [])),
                    "• " + "\n• ".join(res.get("flags", [])) if res.get("flags") else "",
                    res.get("notes",""),
                    json.dumps(res.get("characters", []), indent=2, ensure_ascii=False)
                )
            except Exception as e:
                _log_err(f"[SCREEN ERROR] {e}")
                return ("(error running screener)","","","","","","","[]")

        check_btn.click(
            _ui_screen,
            inputs=[story_in, groq_model_scr],
            outputs=[wiki_md, summary, age, happy, themes, flags, notes, chars_json]
        )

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
            info = gr.Markdown("Paste tagged lines here or use the Auto-tag tab first. Format: [Speaker] line")
        with gr.Row():
            extract = gr.Button("Extract Speakers from Script")
            speakers = gr.Dropdown(choices=[], label="Speakers")

            # =========== Voice Library Panel ===========
            with gr.Column():
                gr.Markdown("### Voice Library")
                lib_info = gr.Markdown("")
                lib_list = gr.Dropdown(choices=[], label="Saved samples")
                lib_preview = gr.Audio(label="Preview selected", visible=False)
                lib_refresh_btn = gr.Button("Refresh Library")
                assign_from_lib_btn = gr.Button("Assign Selected to Speaker")

                # upload new into library
                lib_uploader = gr.Audio(
                    label="Upload/record to save in Library",
                    sources=["upload","microphone"],
                    type="filepath",
                )
                lib_name = gr.Textbox(label="Display name (optional)")
                lib_save_btn = gr.Button("Save to Library (de-dup)")
                lib_raw_json = gr.Code(label="Library Items (JSON)", language="json")

            # =========== Per-run direct prompt (still supported) ===========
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

        with gr.Accordion("Engine Settings", open=False):
            chapter = gr.Textbox(value="chapter_1", label="Chapter name")
            conf = gr.Slider(0.0, 1.0, value=DEFAULT_CONF, step=0.05, label="Emotion confidence threshold τ")
            seg_tok = gr.Slider(20, 300, value=DEFAULT_SEG_TOK, step=2, label="Max text tokens per segment")
            verbose = gr.Checkbox(value=False, label="Verbose inference logs")
            use_random = gr.Checkbox(value=False, label="Enable randomness")

        with gr.Accordion("Background Music (AudioX 11s tiles)", open=False):
            bgm_enabled = gr.Checkbox(value=False, label="Enable BGM generation/mix (AudioX)")
            scene_window_lines = gr.Slider(1, 10, value=3, step=1, label="Lines per scene (emotion cluster)")
            xfade_seconds = gr.Slider(0.5, 4.0, value=2.0, step=0.1, label="Crossfade seconds between scenes")
            baseline_db = gr.Slider(-24, -3, value=-12, step=0.5, label="Music baseline (dB)")
            duck_threshold = gr.Slider(0.005, 0.05, value=0.015, step=0.001, label="Duck threshold")
            ratio = gr.Slider(2.0, 12.0, value=8.0, step=0.5, label="Sidechain ratio")
            attack_ms = gr.Slider(10, 800, value=200, step=10, label="Attack (ms)")
            release_ms = gr.Slider(100, 2000, value=800, step=20, label="Release (ms)")

        run_btn = gr.Button("Render Audiobook (Serial)")
        out_audio = gr.Audio(label="Output Audio (MP3)")
        out_manifest = gr.Code(label="manifest.json", language="json")

        # wiring: speakers
        extract.click(
            list_speakers,
            inputs=[script],
            outputs=[speakers, info, mapping_preview],
        )

        # wiring: direct prompt assign (per run)
        assign_btn.click(
            set_prompt_for_speaker,
            inputs=[speakers, prompt_uploader, mapping_state],
            outputs=[mapping_state, status, mapping_preview],
        )

        # wiring: voice library
        lib_refresh_btn.click(
            vl_refresh,
            inputs=[],
            outputs=[lib_list, lib_preview, lib_raw_json, lib_info]
        )
        # initial load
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

        # render
        run_btn.click(
            run_build,
            inputs=[script, mapping_state, chapter, conf, seg_tok, verbose, use_random,
                    bgm_enabled, scene_window_lines, xfade_seconds, baseline_db, duck_threshold,
                    ratio, attack_ms, release_ms],
            outputs=[status, out_audio, out_manifest],
        )

if __name__ == "__main__":
    # STRICT: single job at a time to avoid RAM spikes
    demo.queue(max_size=1)
    demo.launch(server_name="127.0.0.1", server_port=7871, show_error=True)
