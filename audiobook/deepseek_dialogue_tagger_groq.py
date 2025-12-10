# file: deepseek_dialogue_tagger_groq.py
# Python 3.10+
# -----------------------------------------------------------
# WHAT IT DOES
#   - Uses Groq hosted LLMs for speed (no local models).
#   - Ingests: URL, PDF, .txt, or raw text ("text:...")
#   - Dynamically discovers speakers (regex candidates + LLM canonicalization)
#   - Tags lines: [Speaker] <line>
#   - Handles:  "Quote," said he.  ->  [X] "Quote,"  +  [Narrator] said he.
#
# QUICK START
#   pip install groq requests beautifulsoup4 lxml pypdf
#
#   python deepseek_dialogue_tagger_groq.py \
#     --input "https://americanliterature.com/childrens-stories/jack-and-the-beanstalk" \
#     --out jack_tagged.txt
#
# NOTES
#   - Default model: llama-3.1-8b-instant (change with --groq-model).
#   - You provided an API key; it's inlined below. Consider moving to env var later.
# -----------------------------------------------------------

import argparse, os, re, sys, json, requests
from dataclasses import dataclass
from typing import List, Optional, Counter

from bs4 import BeautifulSoup
from pypdf import PdfReader

# ====== GROQ SDK ======
from groq import Groq 

# ========== API KEY CONFIGURATION ==========
# Set your API key as an environment variable:
# Windows: setx GROQ_API_KEY "your_actual_api_key_here"
# Linux/Mac: export GROQ_API_KEY="your_actual_api_key_here"
# Or create a .env file with: GROQ_API_KEY=your_key_here
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # Get from environment variable

# ====== Prompts ======
SYSTEM_PROMPT_CAST = """You are a careful script analyst for audiobook production.
You receive: (1) a story sample and (2) a candidate list of speakers.
Pick a clean, canonical cast for the whole story.
RULES:
- Always include 'Narrator'.
- Return ONLY a JSON array of strings.
- Use canonical names; for variants add aliases in parentheses, e.g., "Grandmother (Granny/Grandma)".
- Keep it concise; omit uncertain characters.
"""

SYSTEM_PROMPT_TAGGING = """You are an audiobook dialogue tagger. You receive:
1) A canonical cast list (character names).
2) A chunk of the story text.

TASK:
- Split the chunk into short, audiobook-ready lines.
- Label each line with a single speaker using the exact format:
  [Speaker] <line>
- If a line contains quoted dialog with an attribution like:
  "Good-day, Little Red Riding Hood," said he.
  Then produce:
  [<actual speaker>] "Good-day, Little Red Riding Hood,"
  [Narrator] said he.
- The 'Narrator' speaks all non-dialogue narration and attributions ("said he", "she replied", etc.).
- Resolve pronouns ("he", "she") to the most likely named character speaker when possible; if unclear, prefer 'Narrator' for attribution while keeping the quoted speech under the actual speaker if determinable from context.
- Keep each line concise. Preserve story order. Do NOT invent new content.
- Output ONLY the tagged lines, one per line. No explanations.
"""

# ====== Content Loading ======
def is_url(s: str) -> bool:
    return s.lower().startswith(("http://", "https://"))

def is_pdf_path(path: str) -> bool:
    return path.lower().endswith(".pdf") and os.path.exists(path)

def is_txt_path(path: str) -> bool:
    return path.lower().endswith(".txt") and os.path.exists(path)

def cleanup_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    trans = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
    text = text.translate(trans)
    return text.strip()

def load_text_from_input(user_input: str) -> str:
    if is_url(user_input):
        resp = requests.get(user_input, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        candidates = []
        for css in ["article", "main", ".post-content", ".entry-content", ".content", "#content"]:
            for tag in soup.select(css):
                candidates.append(tag.get_text(separator="\n"))
        if not candidates:
            candidates = ["\n".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))]
        text = max(candidates, key=lambda t: len(t)) if candidates else soup.get_text(" ")
        return cleanup_text(text)

    if is_pdf_path(user_input):
        reader = PdfReader(user_input)
        pages = [p.extract_text() or "" for p in reader.pages]
        return cleanup_text("\n".join(pages))

    if is_txt_path(user_input):
        with open(user_input, "r", encoding="utf-8", errors="ignore") as f:
            return cleanup_text(f.read())

    return cleanup_text(user_input)  # raw text

# ====== Simple Chunking (char-based, model-agnostic) ======
def chunk_text_by_chars(text: str, max_chars: int = 6000) -> List[str]:
    # Preserve paragraph boundaries where possible
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur, cur_len = [], [], 0
    for p in paras:
        L = len(p)
        if cur_len + L + 2 > max_chars and cur:
            chunks.append("\n\n".join(cur))
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += L + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks or [text[:max_chars]]

# ====== Groq Chat ======
def groq_client() -> Groq:
    key = GROQ_API_KEY or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Inline key is empty and no env var set.")
    return Groq(api_key=key)

def groq_chat(system_prompt: str, user_prompt: str, model: str = "llama-3.1-8b-instant", stream: bool = True, timeout: int = 180) -> str:
    client = groq_client()
    if stream:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            temperature=0.2,
            top_p=0.9,
            stream=True,
        )
        parts = []
        for e in resp:
            delta = getattr(getattr(e, "choices", [None])[0], "delta", None)
            if delta and delta.content:
                parts.append(delta.content)
        return "".join(parts).strip()
    else:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            temperature=0.2,
            top_p=0.9,
        )
        return resp.choices[0].message.content.strip()

# ====== Regex-based candidate discovery ======
ROLE_WORDS = {
    "Mother","Father","Grandmother","Grandfather","Granny","Grandma","Grandpa",
    "Girl","Boy","Prince","Princess","King","Queen","Servant","Maid","Fairy","Witch","Wizard",
    "Giant","Ogre","Troll","Wolf","Fox","Cat","Dog","Hunter","Woodcutter","Farmer","Miller",
    "Stepmother","Stepfather","Stepson","Stepdaughter","Butcher","Baker","Cook",
    "Merchant","Sailor","Captain","Soldier","Knight","Beggar","Stranger","Sorcerer","Sorceress",
    "Fairy Godmother","Godmother","Nurse","Doctor","Teacher","Old Woman","Old Man",
}
ROLE_PAT = re.compile(r'\b(' + '|'.join(sorted(map(re.escape, ROLE_WORDS), key=len, reverse=True)) + r')\b', re.I)
ATTRIB_PATTERNS = [
    re.compile(r'"\s*[^"]+?"\s*(?:,?\s*)?(?:said|cried|replied|asked|shouted|yelled|whispered|muttered|roared|growled|answered|exclaimed)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', re.I),
    re.compile(r'(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*(?:said|cried|replied|asked|shouted|yelled|whispered|muttered|roared|growled|answered|exclaimed)\b.*?"', re.I),
    re.compile(r'(his|her|the)\s+([A-Z][a-z]+)\b\s*(?:said|cried|replied|asked|roared|growled)', re.I),
]
NAME_CHUNK = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b')

def likely_name(token: str) -> bool:
    bad = {"I","The","A","An","He","She","They","We","You","It","And","But","Then","When","Where","There","Once","One","Two","Three","Four","Five","Six","Seven","Eight","Nine","Ten"}
    return token not in bad and len(token) > 1

def extract_candidate_names(text: str, scan_chars: int = 40000, topk: int = 12) -> List[str]:
    t = text[:scan_chars]
    counts = {}

    # Weighted add
    def add(name, w):
        if not name: return
        name = name.strip()
        if not name: return
        counts[name] = counts.get(name, 0) + w

    # 1) From attributions
    for pat in ATTRIB_PATTERNS:
        for m in pat.finditer(t):
            g = m.groups()[-1] if m.groups() else None
            if g: add(g, 4)

    # 2) From role words
    for m in ROLE_PAT.finditer(t):
        role = " ".join(w.capitalize() for w in m.group(0).split())
        add(role, 3)

    # 3) Capitalized multiword names
    for ln in [ln.strip() for ln in t.splitlines() if ln.strip()]:
        for m in NAME_CHUNK.finditer(ln):
            cand = m.group(1).strip()
            if len(cand.split()) <= 4 and likely_name(cand):
                add(cand, 2 if not ln.startswith(cand) else 1)

    # Normalize variants
    variant_map = {
        "Granny":"Grandmother","Grandma":"Grandmother","Grandpa":"Grandfather",
        "Stepmother":"Step-Mother","Stepfather":"Step-Father"
    }
    merged = {}
    for k, v in counts.items():
        base = variant_map.get(k, k)
        merged[base] = merged.get(base, 0) + v

    candidates = [c for c,_ in sorted(merged.items(), key=lambda kv: kv[1], reverse=True)]
    return candidates[:topk]

# ====== Cast inference: hybrid (regex + Groq) ======
def infer_cast_hybrid_groq(full_text: str, groq_model: str, max_characters: int = 12, scan_chars: int = 40000, min_cast: int = 1, stream: bool = True) -> List[str]:
    sample = full_text[:min(len(full_text), scan_chars)]
    candidates = extract_candidate_names(full_text, scan_chars=scan_chars, topk=max_characters*3)

    seed = candidates.copy()
    if not any(s.lower().startswith("narrator") for s in seed):
        seed.insert(0, "Narrator")

    user = f"""STORY SAMPLE (truncated):
{sample[:2500]}

CANDIDATE SPEAKERS (noisy, dedupe, choose best <= {max_characters}):
{json.dumps(seed[:max_characters*2], ensure_ascii=False)}

Return ONLY a JSON array of canonical cast strings."""
    raw = groq_chat(SYSTEM_PROMPT_CAST, user, model=groq_model, stream=stream)
    cast = []
    m = re.search(r"\[[\s\S]*\]", raw)
    if m:
        try:
            cast = json.loads(m.group(0))
        except Exception:
            cast = []

    if not cast:
        cast = seed[:max_characters]
    if not any(x.lower().startswith("narrator") for x in cast):
        cast.insert(0, "Narrator")
    if len(cast) < min_cast:
        extras = [c for c in candidates if c not in cast][: (min_cast - len(cast))]
        cast.extend(extras)
    cast = [c.strip() for c in cast if c.strip()][:max_characters]
    return cast

# ====== Tagging ======
def tag_chunk_groq(cast: List[str], chunk: str, groq_model: str, stream: bool = True) -> str:
    cast_line = ", ".join(cast)
    user = f"CAST: {cast_line}\n\nTEXT CHUNK:\n{chunk}\n\nReturn ONLY tagged lines."
    out = groq_chat(SYSTEM_PROMPT_TAGGING, user, model=groq_model, stream=stream)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    fixed = []
    speaker_pat = re.compile(r"^\s*\[([^\]]+)\]\s*")
    for ln in lines:
        if not speaker_pat.match(ln):
            ln = f"[Narrator] {ln}"
        fixed.append(ln)
    return "\n".join(fixed)

def normalize_quote_attribution(lines: List[str]) -> List[str]:
    return [ln.strip() for ln in lines if ln.strip()]

# ====== Pipeline ======
def run_pipeline(
    input_value: str,
    out_path: str,
    groq_model: str = "llama-3.1-8b-instant",
    max_characters: int = 12,
    chunk_chars: int = 6000,
    forced_cast: Optional[List[str]] = None,
    scan_chars: int = 40000,
    min_cast: int = 1,
    stream: bool = True,
):
    print("Loading content…")
    story_text = load_text_from_input(input_value)
    print(f"Loaded {len(story_text)} characters of text.")
    print(f"Using Groq model: {groq_model}")

    if forced_cast:
        cast = [c.strip() for c in forced_cast if c.strip()]
        if not any(x.lower().startswith("narrator") for x in cast):
            cast.insert(0, "Narrator")
        cast = cast[:max_characters]
        print("CAST (forced):", cast)
    else:
        print("Inferring cast of characters…")
        cast = infer_cast_hybrid_groq(
            story_text, groq_model,
            max_characters=max_characters,
            scan_chars=scan_chars,
            min_cast=min_cast,
            stream=stream
        )
        print("CAST (dynamic):", cast)

    print("Chunking story…")
    chunks = chunk_text_by_chars(story_text, max_chars=chunk_chars)

    print(f"Tagging {len(chunks)} chunk(s)…")
    all_lines: List[str] = []
    for i, ch in enumerate(chunks, 1):
        print(f"  -> chunk {i}/{len(chunks)}")
        tagged = tag_chunk_groq(cast, ch, groq_model, stream=stream)
        all_lines.extend(tagged.splitlines())

    all_lines = normalize_quote_attribution(all_lines)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines) + "\n")
    print(f"Done. Wrote tagged transcript to: {out_path}")

# ====== CLI ======
def main():
    ap = argparse.ArgumentParser(description="Audiobook dialogue tagger (Groq backend)")
    ap.add_argument("--input", required=True,
                    help="URL, path to .pdf/.txt, or literal text (prefix with 'text:' to force raw text).")
    ap.add_argument("--out", default="tagged_transcript.txt", help="Output text file")
    ap.add_argument("--groq-model", default="llama-3.1-8b-instant",
                    help="Groq model (e.g., llama-3.1-8b-instant, llama-3.1-70b-instant).")
    ap.add_argument("--max-characters", type=int, default=12, help="Maximum number of speakers")
    ap.add_argument("--min-cast", type=int, default=1, help="Minimum speakers to return")
    ap.add_argument("--chunk-chars", type=int, default=6000, help="Approx characters per LLM chunk")
    ap.add_argument("--scan-chars", type=int, default=40000, help="How many story characters to scan for candidates")
    ap.add_argument("--cast", default=None,
                    help='Force a cast list, e.g.: "Narrator, Jack, Mother, Giant"')
    ap.add_argument("--no-stream", action="store_true",
                    help="Disable Groq streaming (returns full result at end).")
    args = ap.parse_args()

    inp = args.input
    if inp.startswith("text:"):
        inp = inp[len("text:"):]

    forced_cast = None
    if args.cast:
        forced_cast = [c.strip() for c in args.cast.split(",") if c.strip()]

    run_pipeline(
        input_value=inp,
        out_path=args.out,
        groq_model=args.groq_model,
        max_characters=args.max_characters,
        chunk_chars=args.chunk_chars,
        forced_cast=forced_cast,
        scan_chars=args.scan_chars,
        min_cast=args.min_cast,
        stream=not args.no_stream,
    )

if __name__ == "__main__":
    main()