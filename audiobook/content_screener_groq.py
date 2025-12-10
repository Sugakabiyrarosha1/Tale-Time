# audiobook/content_screener_groq.py
"""
Parent-facing summarization & safety screener (wiki-style).

- If GROQ_API_KEY is available, uses Groq LLM to summarize, rate, and extract characters.
- Otherwise, uses stronger heuristics for name extraction and roles (keeps multi-word names).
- Designed for quick gating before the audiobook pipeline.

Public API:
    screen_story(story: str, groq_model: str = "llama-3.1-8b-instant") -> dict

Returned dict keys:
  {
    "story_summary": str,
    "age_rating": "All Ages" | "7+" | "10+" | "13+" | "16+" | "18+",
    "has_happy_ending": bool,
    "themes": [str, ...],
    "flags": [str, ...],
    "notes": str,
    "characters": [
        {"name": str, "role": str, "summary": str}
    ],
  }
"""

import os
import re
from typing import Dict, List, Optional

# --------- Optional Groq LLM ----------
def _groq_client_or_none():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=key)
    except Exception:
        return None

_SYSTEM = """You are a careful children's-content safety rater and wiki summarizer.
Output short, clear, parent-friendly JSON. Avoid spoilers except minimal needed to judge suitability.
"""

_PROMPT_WIKI = """Summarize the story like a fan wiki page for parents.
Return a compact JSON object with fields:
- story_summary: 3-6 sentences
- age_rating: One of ["All Ages","7+","10+","13+","16+","18+"]
- has_happy_ending: true/false
- themes: array of 3-8 major themes (e.g., friendship, bravery, loss, monsters)
- flags: array of red-flag bullets (e.g., violence, strong fear, death, bullying, profanity)
- notes: 1-2 sentences of guidance for parents (spoiler-light)
- characters: array of up to 12 objects: { "name": string, "role": short phrase, "summary": 1-3 sentences }

STORY:
===
{story}
===
Return ONLY valid JSON, no markdown, no commentary.
"""

def _llm_screen(story: str, groq_model: str) -> Optional[Dict]:
    client = _groq_client_or_none()
    if client is None:
        return None
    try:
        resp = client.chat.completions.create(
            model=groq_model,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": _PROMPT_WIKI.format(story=story[:120000])},
            ],
            temperature=0.2,
            top_p=0.9,
        )
        txt = resp.choices[0].message.content.strip()
        import json
        data = json.loads(txt)
        # normalize keys if the model used "summary" instead of "story_summary"
        if "story_summary" not in data and "summary" in data:
            data["story_summary"] = data.pop("summary")
        # ensure minimal structure
        data.setdefault("characters", [])
        data.setdefault("themes", [])
        data.setdefault("flags", [])
        data.setdefault("notes", "")
        return data
    except Exception:
        return None

# --------- Offline heuristic fallback (improved) ----------
_STOPWORDS = {
    "the","a","an","and","or","but","if","then","when","where","there","he","she","they","we",
    "you","it","once","one","two","three","four","five","six","seven","eight","nine","ten",
    "chapter","part","prologue","epilogue","in","on","of","to","for","with","at","by","from",
    "as","is","was","are","were","be","been","being","this","that","these","those","all","who",
    "open","long","her","his","their","its","our","my","your","i","pick","set","met","got",
    "ate","bed","wait","house","forest","girl","mother","bread","butter","milk","hungry",
    "later","soon","then","now","here","there","back","away","down","up","out","off","over",
    "under","through","around","basket","fresh","some","please","take","asked","going"
}
_THEMES   = ["friendship","bravery","family","love","loss","kindness","betrayal","courage","magic","quest","adventure"]
_VIOLENCE = ["kill","murder","blood","dead","death","slay","stab","gun","sword","fight","war","battle","shoot","monster","beast"]
_FEAR     = ["witch","ghost","demon","curse","haunted","terrifying","scary","horror","scream"]
_BULLY    = ["bully","bullying","tease","mock","ridicule","harass"]
_PROF     = ["damn","hell","shit","bastard","bitch","asshole","fuck"]
_ROMANCE  = ["kiss","romance","seduce","lover","intimate","wedding","marry","marriage"]

# Comprehensive role words (adapted from tagger)
_ROLE_WORDS = {
    "Mother","Father","Grandmother","Grandfather","Granny","Grandma","Grandpa",
    "Girl","Boy","Prince","Princess","King","Queen","Servant","Maid","Fairy","Witch","Wizard",
    "Giant","Ogre","Troll","Wolf","Fox","Cat","Dog","Hunter","Woodcutter","Farmer","Miller",
    "Stepmother","Stepfather","Stepson","Stepdaughter","Butcher","Baker","Cook",
    "Merchant","Sailor","Captain","Soldier","Knight","Beggar","Stranger","Sorcerer","Sorceress",
    "Fairy Godmother","Godmother","Nurse","Doctor","Teacher","Old Woman","Old Man",
}

# Role pattern for matching
_ROLE_PAT = re.compile(r'\b(' + '|'.join(sorted(map(re.escape, _ROLE_WORDS), key=len, reverse=True)) + r')\b', re.I)

# Attribution patterns (adapted from tagger)
_ATTRIB_PATTERNS = [
    re.compile(r'"\s*[^"]+?"\s*(?:,?\s*)?(?:said|cried|replied|asked|shouted|yelled|whispered|muttered|roared|growled|answered|exclaimed)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', re.I),
    re.compile(r'(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*(?:said|cried|replied|asked|shouted|yelled|whispered|muttered|roared|growled|answered|exclaimed)\b.*?"', re.I),
    re.compile(r'(his|her|the)\s+([A-Z][a-z]+)\b\s*(?:said|cried|replied|asked|roared|growled)', re.I),
]

# Name chunk pattern
_NAME_CHUNK = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b')

# Role mapping for better role assignment
_ROLE_MAPPING = {
    "wolf": "Wolf / Antagonist",
    "grandmother": "Grandmother",
    "grandma": "Grandmother", 
    "granny": "Grandmother",
    "mother": "Mother / Parent",
    "father": "Father / Parent",
    "hunter": "Hunter / Rescuer",
    "woodcutter": "Hunter / Rescuer",
    "king": "King / Royalty",
    "queen": "Queen / Royalty",
    "princess": "Princess / Royalty",
    "prince": "Prince / Royalty",
    "witch": "Witch / Antagonist",
    "ogre": "Ogre / Antagonist",
    "giant": "Giant / Antagonist",
}

# Recognize famous multiword fairy-tale names explicitly
_CANONICAL_COMPOUNDS = [
    "Little Red Riding Hood",
    "Snow White",
    "Sleeping Beauty",
    "Cinderella",
    "Hansel and Gretel",
    "Beauty and the Beast",
]

# Attribution patterns are now defined above with _ATTRIB_PATTERNS

def _count_hits(text: str, words: List[str]) -> int:
    n=0; low=text.lower()
    for w in words:
        n += len(re.findall(r"\b" + re.escape(w.lower()) + r"\b", low))
    return n

def _guess_happy_ending(text: str) -> bool:
    tail = text[-1500:].lower()
    return any(k in tail for k in ["happily ever after","happy ending","reunited","peaceful","celebrate","smile","joy","safe","restored","hopeful"])

def _extract_themes(text: str) -> List[str]:
    low=text.lower()
    hits=[]
    for t in _THEMES:
        if t in low:
            hits.append(t)
    if "mother" in low or "father" in low or "family" in low:
        if "family" not in hits: hits.append("family")
    if "brave" in low or "courage" in low:
        if "bravery" not in hits: hits.append("bravery")
    if not hits:
        hits = ["adventure"]
    return hits[:8]

def _longest_first(strings: List[str]) -> List[str]:
    return sorted(strings, key=lambda s: (-len(s), s))

def _merge_contained(cands: List[str]) -> List[str]:
    kept=[]
    for s in _longest_first(cands):
        if not any(s != t and s in t for t in kept):
            kept.append(s)
    # restore a stable-ish order by first occurrence length/alpha
    return sorted(kept, key=lambda s: (len(s.split())*-1, s.lower()))

def _likely_name(token: str) -> bool:
    """Check if a token is likely to be a name (adapted from tagger)"""
    bad = {"I","The","A","An","He","She","They","We","You","It","And","But","Then","When","Where","There","Once","One","Two","Three","Four","Five","Six","Seven","Eight","Nine","Ten",
           "In","On","Of","To","For","With","At","By","From","As","Is","Was","Are","Were","Be","Been","Being","This","That","These","Those","All","Who",
           "Later","Soon","Now","Here","Back","Away","Down","Up","Out","Off","Over","Under","Through","Around","Long","Open","Her","His","Their","Its","Our","My","Your"}
    return token not in bad and len(token) > 1

def _candidate_names(text: str, max_n: int = 12, min_freq: int = 1) -> List[str]:
    """Extract candidate names using tagger's superior methodology"""
    t = text[:40000]  # scan first 40k chars like tagger
    counts = {}

    # Weighted add function (from tagger)
    def add(name, w):
        if not name: return
        name = name.strip()
        if not name: return
        counts[name] = counts.get(name, 0) + w

    # 1) From attributions (highest weight - most reliable)
    for pat in _ATTRIB_PATTERNS:
        for m in pat.finditer(t):
            g = m.groups()[-1] if m.groups() else None
            if g: add(g, 4)

    # 2) From role words (high weight - character roles)
    for m in _ROLE_PAT.finditer(t):
        role = " ".join(w.capitalize() for w in m.group(0).split())
        add(role, 3)

    # 3) Capitalized multiword names (medium weight)
    for ln in [ln.strip() for ln in t.splitlines() if ln.strip()]:
        for m in _NAME_CHUNK.finditer(ln):
            cand = m.group(1).strip()
            if len(cand.split()) <= 4 and _likely_name(cand):
                # Additional filter: reject single words that are clearly not names
                if len(cand.split()) == 1 and len(cand) < 4:
                    continue
                add(cand, 2 if not ln.startswith(cand) else 1)

    # 4) Handle titles like "Dr. Sarah Johnson" (high weight)
    title_spans = re.findall(r'\b(?:Dr|Professor|Mr|Mrs|Ms|Miss|Captain|General|Sir|Lady)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b', t)
    for span in title_spans:
        add(span, 3)

    # 5) Add canonical compounds (highest weight)
    for name in _CANONICAL_COMPOUNDS:
        if name in t:
            add(name, 5)

    # 6) Normalize variants (from tagger)
    variant_map = {
        "Granny":"Grandmother","Grandma":"Grandmother","Grandpa":"Grandfather",
        "Stepmother":"Step-Mother","Stepfather":"Step-Father"
    }
    merged = {}
    for k, v in counts.items():
        base = variant_map.get(k, k)
        merged[base] = merged.get(base, 0) + v

    # 7) Filter and sort
    def _is_roley(name: str) -> bool:
        ln = name.lower()
        return any(k in ln for k in _ROLE_MAPPING)

    # Keep names meeting frequency threshold or with role hints
    filtered = [n for n,c in merged.items() if c >= min_freq or _is_roley(n)]

    if not filtered:
        return ["Narrator"]

    # 8) Prefer longer multi-word forms (merge contained names)
    filtered = _merge_contained(filtered)

    # 9) Sort by score (roley names first, then by frequency/length)
    scored = []
    for n in filtered:
        base = merged.get(n, 1)
        bonus = 2 if _is_roley(n) else 0
        scored.append((-(base+bonus), -len(n.split()), n))
    scored.sort()
    names = [n for _,__,n in scored][:max_n]

    # 10) Ensure "Narrator" present
    if not any(n.lower() == "narrator" for n in names):
        names.insert(0, "Narrator")

    # 11) Deduplicate final list by case-insensitive equality
    out=[]; seen=set()
    for n in names:
        k=n.lower()
        if k in seen: continue
        seen.add(k); out.append(n)
    return out

def _role_guess(name: str) -> str:
    """Guess character role using improved mapping"""
    ln = name.lower()
    if ln == "narrator": return "Narrator"
    
    # Check for specific role mappings
    for k, role in _ROLE_MAPPING.items():
        if k in ln:
            return role
    
    # Check for role words in the name
    for role_word in _ROLE_WORDS:
        if role_word.lower() in ln:
            return f"{role_word} / Character"
    
    # Generic fallbacks
    if "little red riding hood" in ln: return "Protagonist"
    if "grand" in ln and "mother" in ln: return "Grandmother"
    if "girl" in ln: return "Girl / Protagonist"
    if "boy" in ln: return "Boy / Protagonist"
    if "princess" in ln: return "Princess / Royalty"
    if "prince" in ln: return "Prince / Royalty"
    if "king" in ln: return "King / Royalty"
    if "queen" in ln: return "Queen / Royalty"
    
    # Modern name patterns
    if len(name.split()) >= 2:  # Multi-word names often indicate importance
        return "Main Character"
    return "Character"

def _char_summary(name: str, context: str) -> str:
    # take 1–2 sentences around the first mention
    idx = context.find(name)
    if idx < 0:
        return f"{name} appears in the story and contributes to key events."
    # grab a window around the name
    start = max(0, idx - 300)
    end   = min(len(context), idx + 300)
    window = context[start:end]
    # clip to sentence boundaries
    parts = re.split(r'(?<=[.!?])\s+', window)
    if parts:
        snippet = " ".join(parts[:2])
        return (snippet[:300] + "...") if len(snippet) > 300 else snippet
    return f"{name} appears in the story and contributes to key events."

def _flags_and_rating(story: str):
    flags=[]
    v = _count_hits(story, _VIOLENCE)
    f = _count_hits(story, _FEAR)
    b = _count_hits(story, _BULLY)
    p = _count_hits(story, _PROF)
    r = _count_hits(story, _ROMANCE)

    if v>0: flags.append("Violence")
    if f>0: flags.append("Strong fear/scary elements")
    if b>0: flags.append("Bullying/unkind behavior")
    if p>0: flags.append("Profanity")
    if r>0: flags.append("Romance/affection themes")

    # crude age rating
    if p>0 or v>=3 or (v>0 and f>0):
        age="13+"
    elif f>=3 or v==2:
        age="10+"
    elif f>0 or v>0:
        age="7+"
    else:
        age="All Ages"

    return flags, age

def _heuristic_wiki(story: str) -> Dict:
    story = story.strip()
    flags, age = _flags_and_rating(story)
    names = _candidate_names(story, max_n=10, min_freq=1)

    chars=[]
    for n in names:
        chars.append({
            "name": n,
            "role": _role_guess(n),
            "summary": _char_summary(n, story)
        })

    return {
        "story_summary": "Heuristic summary (enable GROQ_API_KEY for richer results).",
        "age_rating": age,
        "has_happy_ending": _guess_happy_ending(story),
        "themes": _extract_themes(story),
        "flags": flags,
        "notes": "Parental guidance suggested if the child is sensitive to the flagged elements.",
        "characters": chars
    }

# --------- Public API ----------
def screen_story(story: str, groq_model: str = "llama-3.1-8b-instant") -> Dict:
    """
    Return a dict with story_summary, age_rating, has_happy_ending, themes, flags, notes, characters.
    """
    story = (story or "").strip()
    if not story:
        return {
            "story_summary":"(empty input)",
            "age_rating":"All Ages",
            "has_happy_ending":False,
            "themes":[],
            "flags":[],
            "notes":"No content provided.",
            "characters":[]
        }
    out = _llm_screen(story, groq_model)
    if isinstance(out, dict) and "story_summary" in out:
        return out
    return _heuristic_wiki(story)


if __name__ == "__main__":
    sample = (
        "Long ago, Little Red Riding Hood lived with her mother near a dark forest. "
        "One day, her mother said: 'Grandmother is ill; bring her this basket.' "
        "In the forest, a Wolf asked where she was going. Later, a Hunter arrived. "
        "They were reunited happily."
    )
    print(screen_story(sample))