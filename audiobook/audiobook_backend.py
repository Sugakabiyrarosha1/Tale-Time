# audiobook/audiobook_backend.py
import os, re, json, time, sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import numpy as np
from pydub import AudioSegment

# Add parent directory to path to find indextts module
sys.path.append(str(Path(__file__).parent.parent))
from indextts.infer_v2 import IndexTTS2

# Voice library
from voice_library import list_prompts as vl_list, get_item as vl_get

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

@dataclass
class EmotionDetOut:
    label:str; intensity:float; arousal:float; valence:float; confidence:float

# ======= Emotion detector (placeholder – swap with your GoEmotions model as needed) =======
class EmotionDetector:
    def __init__(self, conf_bias: float = 0.75): self.conf_bias=conf_bias
    def predict(self, text: str) -> EmotionDetOut:
        # default neutral
        return EmotionDetOut("neutral",0.1,0.2,0.5,self.conf_bias)

# ======= 8D sliders used by IndexTTS2 =======
SLIDER_KEYS = ["Happy","Angry","Sad","Fear","Hate","Low","Surprise","Neutral"]
def _zero_sliders(): return {k:0.0 for k in SLIDER_KEYS}

def map_emotion_to_sliders(label,I,arousal,confidence,conf_thresh=0.5):
    s=_zero_sliders()
    if confidence<conf_thresh:
        s["Neutral"]=0.7; s["Low"]=0.2; return s
    lab=label.lower().strip()
    def add(k,v): s[k]=min(1.0, s[k]+float(max(0.0,v)))
    if lab in {"joy","happy","happiness","content","delighted","joyful"}:
        add("Happy",I); add("Low", max(0.0,min(0.3,0.3-arousal)))
    elif lab in {"anger","angry","rage","irritation","irritated"}:
        add("Angry",I); add("Fear",0.1*I); add("Hate",0.4*I)
    elif lab in {"sad","sadness","grief"}:
        add("Sad",I); add("Low",0.3*I)
    elif lab in {"fear","anxiety","anxious"}:
        add("Fear",I); add("Angry",0.1*I); add("Sad",0.1*I); add("Low",0.1*I); add("Surprise",0.1*I)
    elif lab in {"disgust","contempt"}:
        add("Hate",I); add("Angry",0.2*I)
    elif lab in {"surprise","astonishment","astonished"}:
        add("Surprise",I); add("Happy",0.2*I); add("Fear",0.2*I)
    elif lab in {"neutral"}:
        add("Neutral",0.6); add("Low",0.1)
    elif lab in {"calm","relaxed"}:
        add("Low",0.6); add("Happy",0.2*I); add("Neutral",0.2)
    elif lab in {"bored","boredom","tired","low-energy"}:
        add("Low",0.8); add("Sad",0.2*I)
    elif lab in {"excitement","enthusiasm","excited","enthusiastic"}:
        add("Happy",0.8*I); add("Surprise",0.1*I); add("Fear",0.1*I)
    elif lab in {"love","affection","warmth","affectionate"}:
        add("Happy",0.7*I); add("Sad",0.2*I); add("Low",0.1*I)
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

# ======= Speaker Registry with Voice Library support =======
class SpeakerRegistry:
    """
    Maintains (speaker -> prompt path) mapping.
    - set(speaker, path)           : assign arbitrary filesystem path
    - set_from_library(speaker, h) : assign using voice_library hash (or unique prefix)
    - auto_pick_or_none(speaker)   : search ./prompts/<speaker>.(wav|mp3|...)
    """
    def __init__(self, base_dir: str = "prompts"):
        self.base = Path(base_dir); self.base.mkdir(parents=True, exist_ok=True)
        self.map: Dict[str,str] = {}

    def set(self, speaker: str, audio_path: str):
        self.map[speaker] = audio_path

    def set_from_library(self, speaker: str, hash_or_prefix: str) -> bool:
        item = vl_get(hash_or_prefix)
        if not item: return False
        self.map[speaker] = item["path"]
        return True

    def get(self, speaker) -> Optional[str]:
        return self.map.get(speaker)

    def auto_pick_or_none(self, speaker) -> Optional[str]:
        prefix=safe_name(speaker)
        for ext in (".wav",".mp3",".flac",".m4a"):
            p=self.base/f"{prefix}{ext}"
            if p.exists(): return str(p)
        return None

# ======= TTS Orchestrator =======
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
        self.decoding=dict(do_sample=True, top_p=0.8, top_k=30, temperature=0.8,
                           length_penalty=0.0, num_beams=3, repetition_penalty=10.0,
                           max_mel_tokens=1500)
        # serial rendering only
        self._serial_mode = True

    def set_speaker(self, speaker, prompt_audio_path): self.registry.set(speaker,prompt_audio_path)
    def set_speaker_from_library(self, speaker, hash_or_prefix): return self.registry.set_from_library(speaker, hash_or_prefix)
    def set_serial_mode(self, flag: bool): self._serial_mode = bool(flag)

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

    def _emotion_clusters(self, results: List[LineResult], window_lines: int = 3) -> List[Dict]:
        """
        Build scenes as rolling windows with a dominant emotion, each with a total duration.
        """
        if window_lines <= 0: window_lines = 3
        scenes=[]
        i=0
        while i < len(results):
            block = results[i:i+window_lines]
            # dominant by max slider across lines
            emo_sum={}
            dur_sum=0.0
            for r in block:
                dur_sum += r.duration_s + self._pause_for_mix(r.sliders)
                for k,v in r.sliders.items():
                    emo_sum[k] = emo_sum.get(k,0.0) + v
            if not emo_sum:
                dom="Neutral"
            else:
                dom = max(emo_sum, key=lambda k: emo_sum[k])
            scenes.append({"emotion": dom, "duration": max(2.0, dur_sum)})
            i += window_lines
        return scenes

    def run(self, script_text: str, speaker_prompts: Dict[str,str],
            chapter_name="chapter", use_random=False, verbose=False,
            bgm_enabled=False, scene_window_lines=3, xfade_seconds=2.0,
            baseline_db=-12.0, duck_threshold=0.015, ratio=8.0, attack_ms=200, release_ms=800
            )->Dict:
        # ---------- parse & resolve speakers ----------
        lines=parse_script(script_text)
        speakers=sorted({ln.speaker for ln in lines})
        for spk in speakers:
            if spk in speaker_prompts and speaker_prompts[spk]:
                self.registry.set(spk, speaker_prompts[spk])
            else:
                auto=self.registry.auto_pick_or_none(spk)
                if auto: self.registry.set(spk, auto)
                else: raise ValueError(f"No prompt audio for speaker '{spk}'")

        # ---------- detect emotions & smooth ----------
        dets=[self.detector.predict(ln.text) for ln in lines]
        by_spk={}
        for i,ln in enumerate(lines): by_spk.setdefault(ln.speaker,[]).append(i)
        smoothed=dets[:]
        for spk,idxs in by_spk.items():
            vals=[dets[i].intensity for i in idxs]
            vs=median_smooth_intensities(vals,window=3)
            for j,i_line in enumerate(idxs):
                d=dets[i_line]
                smoothed[i_line]=EmotionDetOut(d.label,float(vs[j]),d.arousal,d.valence,d.confidence)
        sliders_list=[map_emotion_to_sliders(d.label,d.intensity,d.arousal,d.confidence,self.conf_thresh) for d in smoothed]

        # ---------- render serially ----------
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

        out_dir=self.out_dir
        out_voice_mp3=str(out_dir/f"{safe_name(chapter_name)}_voice_only.mp3")
        voice_mix.export(out_voice_mp3, format="mp3", bitrate="192k")
        manifest={"chapter":chapter_name,"created":_ts(),"model_dir":self.model_dir,
                  "max_text_tokens_per_segment":self.max_text_tokens_per_segment,"conf_thresh":self.conf_thresh,
                  "lines":[asdict(r) for r in results],"outputs":{"voice_only_mp3":out_voice_mp3}}

        # ---- OPTIONAL BGM INTEGRATION (AudioX tiles with reuse-per-emotion) ----
        if bgm_enabled and len(results) > 0:
            from audiobook.bgm_orchestrator import build_bgm_for_scenes, duck_and_mix
            scenes = self._emotion_clusters(results, window_lines=scene_window_lines)
            bgm_work = out_dir / "bgm_tiles"
            bgm_wav = build_bgm_for_scenes(
                scenes,
                xfade_seconds=xfade_seconds,
                out_dir=bgm_work,
                reuse_per_emotion=True,  # generate once per unique emotion
            )
            out_mix_mp3 = out_dir / f"{safe_name(chapter_name)}_final_mix.mp3"
            duck_and_mix(
                voice_path=Path(out_voice_mp3),
                music_path=bgm_wav,
                out_mp3=out_mix_mp3,
                baseline_db=baseline_db,
                duck_threshold=duck_threshold,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms
            )
            manifest["bgm"]={"scenes":scenes,"bgm_wav":str(bgm_wav)}
            manifest["outputs"]["final_mix_mp3"]=str(out_mix_mp3)

        return manifest
