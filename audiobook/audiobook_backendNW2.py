# audiobook/audiobook_backend.py
import os, re, json, time, subprocess
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import numpy as np
from pydub import AudioSegment
from indextts.infer_v2 import IndexTTS2

# ---- reduce CPU RAM pressure a bit (optional) ----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# GROQ_API_KEY should be set as environment variable
# Use: setx GROQ_API_KEY "your_api_key_here" (Windows) or export GROQ_API_KEY="your_api_key_here" (Linux/Mac)

def _ts(): return time.strftime("%Y%m%d-%H%M%S")
def safe_name(s: str) -> str:
    import re
    return re.sub(r'[^a-zA-Z0-9_\-]+', '_', s.strip())[:60] or "speaker"

SPEAK_LINE_RE = re.compile(r'^\s*\[(?P<spk>[^\]]+)\]\s*(?P<txt>.+?)\s*$')
@dataclass
class ScriptLine: idx:int; speaker:str; text:str
def parse_script(text: str) -> List[ScriptLine]:
    lines=[]; i=0
    for raw in text.splitlines():
        raw=raw.strip()
        if not raw: continue
        m=SPEAK_LINE_RE.match(raw)
        if not m: spk="Narrator"; content=raw
        else: spk=m.group("spk").strip(); content=m.group("txt").strip()
        lines.append(ScriptLine(i,spk,content)); i+=1
    return lines

class SpeakerRegistry:
    def __init__(self, base_dir: str = "prompts"):
        self.base = Path(base_dir); self.base.mkdir(parents=True, exist_ok=True)
        self.map: Dict[str,str] = {}
    def set(self,speaker,audio_path): self.map[speaker]=audio_path
    def get(self,speaker)->Optional[str]: return self.map.get(speaker)
    def auto_pick_or_none(self,speaker)->Optional[str]:
        prefix=safe_name(speaker)
        for ext in (".wav",".mp3",".flac",".m4a"):
            p=self.base/f"{prefix}{ext}"
            if p.exists(): return str(p)
        return None

# ---- NEW: learned emotion predictor (13 -> UI-8) ----
class EmotionDetector:
    """
    Wrapper that prefers a fine-tuned classifier if present (EMO_MODEL_DIR or default path),
    else returns a neutral-ish fallback.
    Outputs are converted to your 8 sliders.
    """
    def __init__(self, conf_bias: float = 0.75):
        self.conf_bias = conf_bias
        self.predictor = None
        try:
            from audiobook.emotion_predictor import EmotionPredictor
            # You can point EMO_MODEL_DIR env var to your fine-tuned folder.
            # Default: ./audiobook/artifacts/clf_model
            self.predictor = EmotionPredictor()
        except Exception as e:
            print("[EmotionDetector] predictor unavailable -> using neutral fallback:", e)
            self.predictor = None

    def predict(self, text: str):
        """
        Returns a lightweight struct compatible with previous code:
          EmotionDetOut(label, intensity, arousal, valence, confidence)
        but we also thread full sliders from the UI-8 probabilities downstream.
        """
        if self.predictor is None:
            return EmotionDetOut("neutral",0.1,0.2,0.5,self.conf_bias)

        out = self.predictor.predict(text)
        # Map to a pseudo (label,intensity,arousal,valence,confidence)
        # Intensity/confidence proxies from 8-way top prob:
        ui = out["emo8_probs"]
        top_p = float(max(ui.values()))
        label = out["emo8_label"].lower()
        intensity = max(0.05, min(1.0, top_p))
        # crude proxies (you can refine later):
        arousal = float(ui.get("Angry",0)+ui.get("Surprise",0)+ui.get("Happy",0) - ui.get("Low",0))
        arousal = max(0.0, min(1.0, (arousal+1.0)/2.0))  # squash to [0..1]
        valence = float(ui.get("Happy",0)+ui.get("Neutral",0) - ui.get("Hate",0)-ui.get("Sad",0)-ui.get("Fear",0))
        valence = max(0.0, min(1.0, (valence+1.0)/2.0))
        conf = max(self.conf_bias, top_p)

        # We stash the full UI-8 sliders on the object for downstream use
        obj = EmotionDetOut(label, intensity, arousal, valence, conf)
        setattr(obj, "_ui8_sliders", ui)  # attach for TTS mapping
        return obj

@dataclass
class EmotionDetOut:
    label:str; intensity:float; arousal:float; valence:float; confidence:float


# These are your 8 sliders
SLIDER_KEYS = ["Happy","Angry","Sad","Fear","Hate","Low","Surprise","Neutral"]
def _zero_sliders(): return {k:0.0 for k in SLIDER_KEYS}

def map_emotion_to_sliders(label,I,arousal,confidence,conf_thresh=0.5, attached_ui8:Optional[Dict[str,float]]=None):
    """
    If the learned predictor attached a full UI-8 distribution, use it directly.
    Else, apply your previous label->slider heuristic.
    """
    if attached_ui8 is not None:
        # Directly use the predicted UI-8 distribution as sliders
        s = {k: float(max(0.0, attached_ui8.get(k, 0.0))) for k in SLIDER_KEYS}
        # Normalize and lightly sharpen based on confidence
        tot = sum(s.values()) or 1.0
        s = {k: v/tot for k,v in s.items()}
        boost = max(0.0, min(1.0, confidence))
        if boost > 0.6:
            # emphasize the top emotion slightly
            topk = max(s.keys(), key=lambda k:s[k])
            s[topk] = min(1.0, s[topk] + 0.15*(boost-0.6)/(1.0-0.6+1e-6))
            # renormalize
            tot = sum(s.values()) or 1.0
            s = {k: v/tot for k,v in s.items()}
        return s

    # --------- fallback: your previous heuristic ---------
    s=_zero_sliders()
    if confidence<conf_thresh:
        s["Neutral"]=0.7; s["Low"]=0.2; return s
    lab=label.lower().strip()
    def add(k,v): s[k]=min(1.0, s[k]+float(max(0.0,v)))
    if lab in {"joy","happy","happiness","content","delighted","joyful"}:
        add("Happy",I); add("Low", max(0.0,min(0.3,0.3-arousal)))
    elif lab in {"anger","angry","rage","irritation","irritated"}:
        add("Angry",I); add("Fear",0.1*I); add("Hate",0.4*I)
    elif lab in {"sad","sadness","grief","melancholic"}:
        add("Sad",I); add("Low",0.3*I)
    elif lab in {"fear","anxiety","anxious","afraid"}:
        add("Fear",I); add("Angry",0.1*I); add("Sad",0.1*I); add("Low",0.1*I); add("Surprise",0.1*I)
    elif lab in {"disgust","contempt"}:
        add("Hate",I); add("Angry",0.2*I)
    elif lab in {"surprise","astonishment","astonished","confusion"}:
        add("Surprise",I); add("Happy",0.2*I); add("Fear",0.2*I)
    elif lab in {"neutral"}:
        add("Neutral",0.6); add("Low",0.1)
    elif lab in {"calm","relaxed","low","low-energy"}:
        add("Low",0.6); add("Happy",0.2*I); add("Neutral",0.2)
    else:
        add("Neutral",0.6); add("Low",0.1)
    if arousal<0.35: add("Low",0.2)
    if arousal>0.7:
        prim=max(["Happy","Angry","Fear","Surprise"], key=lambda k:s[k]); add(prim,0.1)
    s["Hate"]=min(s["Hate"],0.8)
    for k in SLIDER_KEYS:
        if s[k]<0.05: s[k]=0.0
        s[k]=min(1.0,s[k])
    return s

def median_smooth_intensities(vals, window=3):
    if window<=1 or len(vals)<window: return vals
    import numpy as np
    arr=np.array(vals,dtype=float); pad=window//2; out=[]
    for i in range(len(arr)):
        lo=max(0,i-pad); hi=min(len(arr),i+pad+1)
        out.append(float(np.median(arr[lo:hi])))
    return out

@dataclass
class LineResult:
    idx:int; speaker:str; text:str; detected:dict; sliders:dict; audio_path:str; duration_s:float

class TTSOrchestrator:
    def __init__(self, model_dir="checkpoints", out_dir="outputs",
                 use_fp16=False, use_deepspeed=False, use_cuda_kernel=False,
                 max_text_tokens_per_segment=120, conf_thresh=0.5, base_pause_s=0.35):
        self.model_dir=model_dir
        self.out_dir=Path(out_dir); self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tts = IndexTTS2(
            cfg_path=os.path.join(model_dir,"config.yaml"),
            model_dir=model_dir,
            use_fp16=use_fp16, use_deepspeed=use_deepspeed, use_cuda_kernel=use_cuda_kernel
        )
        self.detector=EmotionDetector(conf_bias=0.75)
        self.registry=SpeakerRegistry("prompts")
        self.max_text_tokens_per_segment=int(max_text_tokens_per_segment)
        self.conf_thresh=conf_thresh; self.base_pause_s=base_pause_s
        self.decoding=dict(do_sample=False, top_p=0.0, top_k=0, temperature=1.0,
                           length_penalty=0.0, num_beams=1, repetition_penalty=8.0,
                           max_mel_tokens=900)

    def set_speaker(self, speaker, prompt_audio_path): self.registry.set(speaker,prompt_audio_path)
    def _pause_for_mix(self, s):
        longer=s["Low"]+s["Sad"]+s["Fear"]; pause=self.base_pause_s
        if longer>=0.8: pause+=0.15
        if s["Angry"]>=0.7: pause=max(0.0, pause-0.1)
        return pause

    def _render_one_line(self, line: ScriptLine, sliders: dict, prompt_audio: str,
                         use_random=False, verbose=False)->Tuple[str,float]:
        line_dir=self.out_dir/"lines"; line_dir.mkdir(parents=True, exist_ok=True)
        out_path=str(line_dir / f"{line.idx:04d}_{safe_name(line.speaker)}.wav")
        self.tts.infer(spk_audio_prompt=prompt_audio, text=line.text,
                       output_path=out_path, emo_audio_prompt=None, emo_alpha=1.0,
                       emo_vector=[sliders[k] for k in SLIDER_KEYS], use_emo_text=False,
                       emo_text=None, use_random=use_random, verbose=verbose,
                       max_text_tokens_per_segment=self.max_text_tokens_per_segment, **self.decoding)
        seg=AudioSegment.from_file(out_path)
        return out_path, seg.duration_seconds

    def run(self, script_text: str, speaker_prompts: Dict[str,str],
            chapter_name="chapter", use_random=False, verbose=False)->Dict:
        lines=parse_script(script_text)
        speakers=sorted({ln.speaker for ln in lines})
        for spk in speakers:
            if spk in speaker_prompts and speaker_prompts[spk]:
                self.registry.set(spk, speaker_prompts[spk])
            else:
                auto=self.registry.auto_pick_or_none(spk)
                if auto: self.registry.set(spk, auto)
                else: raise ValueError(f"No prompt audio for speaker '{spk}'")

        # Predict emotions per line
        dets=[]
        for ln in lines:
            det = self.detector.predict(ln.text)
            dets.append(det)

        # Smooth intensities per speaker (light)
        by_spk={}
        for i,ln in enumerate(lines): by_spk.setdefault(ln.speaker,[]).append(i)
        smoothed=dets[:]
        for spk,idxs in by_spk.items():
            vals=[dets[i].intensity for i in idxs]
            vs=median_smooth_intensities(vals,window=3)
            for j,i_line in enumerate(idxs):
                d=dets[i_line]
                smoothed[i_line]=EmotionDetOut(d.label,float(vs[j]),d.arousal,d.valence,d.confidence)
                # keep attached ui8 sliders if present
                if hasattr(d, "_ui8_sliders"):
                    setattr(smoothed[i_line], "_ui8_sliders", getattr(d, "_ui8_sliders"))

        # Convert to 8-slider controls (prefer attached UI-8 from predictor)
        sliders_list=[]
        for det in smoothed:
            ui8 = getattr(det, "_ui8_sliders", None)
            sliders_list.append(map_emotion_to_sliders(det.label, det.intensity, det.arousal, det.confidence, self.conf_thresh, attached_ui8=ui8))

        # Render lines
        results=[]; voice_mix=AudioSegment.silent(duration=0)
        for ln,sl,det in zip(lines,sliders_list,smoothed):
            prompt=self.registry.get(ln.speaker)
            path,dur=self._render_one_line(ln,sl,prompt,use_random,verbose)
            if dur<0.4 and len(ln.text)>5:
                sl["Happy"]=max(0.0,sl["Happy"]*0.9)
                sl["Angry"]=max(0.0,sl["Angry"]*0.9)
                path,dur=self._render_one_line(ln,sl,prompt,use_random,verbose)
            results.append(LineResult(ln.idx,ln.speaker,ln.text,asdict(det),sl,path,dur))
            voice_mix+=AudioSegment.from_file(path)
            voice_mix+=AudioSegment.silent(duration=int(self._pause_for_mix(sl)*1000))

        out_dir = self.out_dir
        out_mp3=str(out_dir/f"{safe_name(chapter_name)}_voice_only.mp3")
        voice_mix.export(out_mp3, format="mp3", bitrate="192k")

        manifest={"chapter":chapter_name,"created":_ts(),"model_dir":self.model_dir,
                  "max_text_tokens_per_segment":self.max_text_tokens_per_segment,"conf_thresh":self.conf_thresh,
                  "lines":[asdict(r) for r in results],
                  "outputs":{"voice_only_mp3":out_mp3}}
        out_manifest=str(out_dir/"manifest.json")
        with open(out_manifest,"w",encoding="utf-8") as f: json.dump(manifest,f,ensure_ascii=False,indent=2)

        # --- Build chapter_with_bgm.mp3 via AudioX (kept minimal/optional) ---
        try:
            from audiobook.bgm_orchestrator import add_bgm_to_chapter
            voice_only_wav = str(out_dir / "voice_only_for_mix.wav")
            subprocess.run(['ffmpeg','-y','-i', out_mp3, voice_only_wav], check=True)

            out_mix = str(out_dir / f"{safe_name(chapter_name)}_with_bgm.mp3")
            add_bgm_to_chapter(
                manifest_path=Path(out_manifest),
                voice_only_path=Path(voice_only_wav),
                out_mix_path=Path(out_mix),
                target_sr=22050,
                max_scene_s=45.0
            )
            manifest["outputs"]["with_bgm_mp3"] = out_mix
            with open(out_manifest,"w",encoding="utf-8") as f: json.dump(manifest,f,ensure_ascii=False,indent=2)
        except Exception as e:
            print("[BGM] Skipped due to error:", e)

        return manifest
