"""
server.py — Sherlock Holmes Consulting Detective game companion backend.

Local FastAPI server that:
  - Loads parsed case JSONs.
  - Resolves player-entered locations into ordered narration segments.
  - Routes segments to the right ElevenLabs voice (narrator vs dealer).
  - Holds in-memory game state (circled letters, lead history) for one session.
"""

import json
import os
import re
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="SHCD Companion")

# In-memory game state (single-session POC).
game_state: dict = {
    "case": None,
    "circled_letters": {},
    "leads_followed": [],   # list of {location, free, skipped_conditions: [letter,...]}
    "directed_from": None,
}


# ---------- Helpers ----------

def normalize_location(loc_str: str) -> tuple[Optional[str], Optional[str]]:
    """Parse flexible location input into (number, area). Accepts '42 NW', '42NW', 'NW42', etc."""
    loc = (loc_str or "").strip().upper().replace(" ", "")
    m = re.match(r"^(\d+)([A-Z]+)$", loc) or re.match(r"^([A-Z]+)(\d+)$", loc)
    if not m:
        return None, None
    g = m.groups()
    if g[0].isdigit():
        return g[0], g[1]
    return g[1], g[0]


def state_snapshot() -> dict:
    leads = game_state["leads_followed"]
    return {
        "circled_letters": game_state["circled_letters"],
        "leads_followed": leads,
        "lead_count": sum(1 for l in leads if not l.get("free")),
        "free_count": sum(1 for l in leads if l.get("free")),
    }


def find_history_entry(code: str) -> Optional[dict]:
    for entry in game_state["leads_followed"]:
        if entry["location"] == code:
            return entry
    return None


def condition_letters(cond: dict) -> list[str]:
    """Return the letters a condition references (single 'letter' or plural 'letters')."""
    if not isinstance(cond, dict):
        return []
    if cond.get("letter"):
        return [cond["letter"]]
    return [l for l in (cond.get("letters") or []) if l]


def letters_phrase(letters: list[str]) -> str:
    """Format letters naturally: 'B' / 'B and S' / 'B, S, and W'."""
    if not letters:
        return ""
    if len(letters) == 1:
        return letters[0]
    if len(letters) == 2:
        return f"{letters[0]} and {letters[1]}"
    return ", ".join(letters[:-1]) + f", and {letters[-1]}"


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _artifact_is_redundant(section: dict) -> bool:
    """True if the section's artifact_readable_text substantially duplicates section.text.

    Gemini sometimes flags ordinary descriptive text as an artifact and copies it into
    artifact_readable_text. In that case the narrator would read the same content twice.
    """
    art = _normalize(section.get("artifact_readable_text") or "")
    body = _normalize(section.get("text") or "")
    if not art:
        return True  # has_artifact=true with no transcript → nothing useful to read
    if not body:
        return False
    # If either is contained in the other, or they overlap heavily (≥80% shorter in longer),
    # treat the artifact as redundant.
    if art in body or body in art:
        return True
    short, long = (art, body) if len(art) <= len(body) else (body, art)
    if len(short) == 0:
        return True
    # crude token overlap
    short_tokens = set(short.split())
    long_tokens = set(long.split())
    if not short_tokens:
        return True
    overlap = len(short_tokens & long_tokens) / len(short_tokens)
    return overlap >= 0.8


# ---------- Routes ----------

@app.get("/")
async def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/api/cases")
async def list_cases():
    """Scan cases/ for parsed case JSONs."""
    out = []
    cases_dir = "cases"
    if not os.path.isdir(cases_dir):
        return out
    for name in sorted(os.listdir(cases_dir)):
        json_path = os.path.join(cases_dir, name, f"{name}.json")
        if not os.path.isfile(json_path):
            continue
        try:
            with open(json_path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        out.append({
            "folder": name,
            "case_number": data.get("case_number"),
            "case_title": data.get("case_title"),
            "case_date": data.get("case_date"),
            "lead_count": len(data.get("leads", {})),
            "letters": data.get("letters_used", []),
        })
    return out


class LoadCaseRequest(BaseModel):
    folder: str


@app.post("/api/load-case")
async def load_case(body: LoadCaseRequest):
    json_path = f"cases/{body.folder}/{body.folder}.json"
    if not os.path.isfile(json_path):
        raise HTTPException(404, f"Case file not found: {json_path}")

    with open(json_path) as f:
        case = json.load(f)

    game_state["case"] = case
    game_state["circled_letters"] = {l: False for l in case.get("letters_used", [])}
    game_state["leads_followed"] = []
    game_state["directed_from"] = None

    # Group lead numbers by area for the frontend's cascading dropdown.
    leads_by_area: dict[str, list[int]] = {}
    for lead in case.get("leads", {}).values():
        a = lead.get("area")
        if not a:
            continue
        try:
            n = int(lead.get("number") or 0)
        except (TypeError, ValueError):
            continue
        if n <= 0:
            continue
        leads_by_area.setdefault(a, []).append(n)
    for a in leads_by_area:
        leads_by_area[a] = sorted(set(leads_by_area[a]))

    return {
        "case_number": case.get("case_number"),
        "case_title": case.get("case_title"),
        "case_date": case.get("case_date"),
        "letters": case.get("letters_used", []),
        "introduction": (case.get("introduction") or {}).get("text", ""),
        "areas": sorted(leads_by_area.keys()),
        "leads_by_area": leads_by_area,
    }


@app.get("/api/state")
async def get_state():
    return state_snapshot()


class LetterRequest(BaseModel):
    letter: str


@app.post("/api/toggle-letter")
async def toggle_letter(body: LetterRequest):
    letter = body.letter.upper()
    if letter in game_state["circled_letters"]:
        game_state["circled_letters"][letter] = not game_state["circled_letters"][letter]
    return {"circled_letters": game_state["circled_letters"]}


@app.post("/api/circle-letter")
async def force_circle(body: LetterRequest):
    letter = body.letter.upper()
    if letter in game_state["circled_letters"]:
        game_state["circled_letters"][letter] = True
    return {"circled_letters": game_state["circled_letters"]}


class ResolveRequest(BaseModel):
    location: str
    is_redirect: bool = False


@app.post("/api/resolve-lead")
async def resolve_lead(req: ResolveRequest):
    """
    Resolve a player-entered lead into a list of narration segments.

    Each segment has a voice ('dealer' or 'narrator'), a type, and a
    requires_confirmation flag. The frontend plays them in order, pausing
    on requires_confirmation segments until the player clicks Yes/No.
    """
    case = game_state["case"]
    if not case:
        raise HTTPException(400, "No case loaded")

    number, area = normalize_location(req.location)
    if not number or not area:
        return {
            "found": False,
            "segments": [{
                "voice": "dealer", "type": "meta",
                "text": "I couldn't understand that location. Try something like '42 NW'.",
                "requires_confirmation": False,
            }],
        }

    key = f"{number}_{area}"
    code = f"{number} {area}"

    if key not in case.get("leads", {}):
        return {
            "found": False,
            "location_code": code,
            "segments": [{
                "voice": "dealer", "type": "meta",
                "text": f"There's nothing at {code} in this case. Pick another destination.",
                "requires_confirmation": False,
            }],
        }

    lead = case["leads"][key]
    circled = game_state["circled_letters"]
    was_directed = req.is_redirect
    already_visited = find_history_entry(code) is not None

    segments: list[dict] = []
    letters_earned: list[str] = []
    skipped_conditions: list[str] = []
    confirmation_group = 0

    if already_visited:
        segments.append({
            "voice": "dealer", "type": "meta",
            "text": f"We've been to {code} before. Let me read it again.",
            "requires_confirmation": False,
        })
    else:
        segments.append({
            "voice": "dealer", "type": "meta",
            "text": f"Let's head to {code}. Here's what we find.",
            "requires_confirmation": False,
        })

    def add_section_extras(section: dict, grp: Optional[int]) -> None:
        """Append artifact / circle_letter / redirect segments tied to a section."""
        if section.get("has_artifact") and not _artifact_is_redundant(section):
            seg = {
                "voice": "dealer", "type": "artifact_intro",
                "text": section.get("artifact_voice_note",
                                    "There's an embedded document here. Check the booklet for the image."),
                "requires_confirmation": False,
            }
            if grp is not None:
                seg["confirmation_group"] = grp
            segments.append(seg)
            if section.get("artifact_readable_text"):
                seg = {
                    "voice": "narrator", "type": "artifact_text",
                    "text": section["artifact_readable_text"],
                    "requires_confirmation": False,
                }
                if grp is not None:
                    seg["confirmation_group"] = grp
                segments.append(seg)

        if section.get("circle_letter"):
            letter = section["circle_letter"]
            letters_earned.append(letter)
            seg = {
                "voice": "dealer", "type": "circle_letter",
                "text": f"Circle the letter {letter}.",
                "requires_confirmation": False,
                "letter": letter,
            }
            if grp is not None:
                seg["confirmation_group"] = grp
            segments.append(seg)

        if section.get("redirect"):
            free = section.get("is_free_lead", False)
            free_note = " This is a free lead and won't count against your score." if free else ""
            seg = {
                "voice": "dealer", "type": "redirect_prompt",
                "text": f"This leads us to {section['redirect']}.{free_note} Shall we go there now? Click Yes or No.",
                "requires_confirmation": True,
                "confirmation_context": {
                    "type": "redirect",
                    "target": section["redirect"],
                    "free": free,
                },
            }
            if grp is not None:
                seg["confirmation_group"] = grp
            segments.append(seg)

    for section in lead.get("sections", []):
        cond = section.get("condition")

        # Unconditional
        if cond is None:
            segments.append({
                "voice": "narrator", "type": "lead_text",
                "text": section["text"],
                "requires_confirmation": False,
                "section_id": section.get("id"),
            })
            add_section_extras(section, None)
            continue

        ctype = cond.get("type") if isinstance(cond, dict) else None

        # Player has-letter (gated text). Supports single letter or list of letters (ALL required).
        if ctype == "requires_letter":
            letters = condition_letters(cond)
            if not letters:
                continue
            phrase = letters_phrase(letters)
            grp = confirmation_group
            confirmation_group += 1

            all_have = all(circled.get(l) for l in letters)
            missing = [l for l in letters if not circled.get(l)]

            if all_have:
                if len(letters) == 1:
                    check_text = (
                        f"Because you have {phrase} circled, there's an additional "
                        f"section here. Shall I read it? Click Yes or No."
                    )
                else:
                    check_text = (
                        f"Because you have {phrase} all circled, there's an additional "
                        f"section here. Shall I read it? Click Yes or No."
                    )
                ctx = {"type": "has_letter", "letters": letters,
                       "section_id": section.get("id")}
            else:
                missing_phrase = letters_phrase(missing)
                verb_is = "is" if len(missing) == 1 else "are"
                check_text = (
                    f"This section requires {phrase} to be circled. "
                    f"I see {missing_phrase} {verb_is} not currently circled. "
                    f"Do you actually have {missing_phrase}? Click Yes or No."
                )
                ctx = {"type": "letter_check", "letters": missing,
                       "section_id": section.get("id")}

            segments.append({
                "voice": "dealer", "type": "conditional_check",
                "text": check_text,
                "requires_confirmation": True,
                "confirmation_context": ctx,
                "confirmation_group": grp,
            })
            segments.append({
                "voice": "narrator", "type": "conditional_text",
                "text": section["text"],
                "requires_confirmation": False,
                "confirmation_group": grp,
                "section_id": section.get("id"),
                "gated_letters": letters,
            })
            add_section_extras(section, grp)
            for l in letters:
                if l not in skipped_conditions:
                    skipped_conditions.append(l)
            continue

        # Fallback text when player does NOT have the letter(s) — plays only if ALL letters absent.
        if ctype == "requires_letter_absent":
            letters = condition_letters(cond)
            if not letters:
                continue
            none_circled = all(not circled.get(l) for l in letters)
            if none_circled:
                segments.append({
                    "voice": "narrator", "type": "fallback_text",
                    "text": section["text"],
                    "requires_confirmation": False,
                    "section_id": section.get("id"),
                })
                add_section_extras(section, None)
            continue

        # Player choice (optionally letter-gated). If choice has 'requires_letter' and that
        # letter isn't circled, skip the entire section silently (player can't reach it).
        if ctype == "choice":
            required = cond.get("requires_letter")
            if required and not circled.get(required):
                continue

            grp = confirmation_group
            confirmation_group += 1
            prompt = cond.get("prompt", "Do you want to proceed?")
            segments.append({
                "voice": "dealer", "type": "choice_prompt",
                "text": f"{prompt} Click Yes or No.",
                "requires_confirmation": True,
                "confirmation_context": {"type": "choice", "section_id": section.get("id")},
                "confirmation_group": grp,
            })
            segments.append({
                "voice": "narrator", "type": "choice_text",
                "text": section["text"],
                "requires_confirmation": False,
                "confirmation_group": grp,
                "section_id": section.get("id"),
            })
            add_section_extras(section, grp)
            continue

        # Directed-only sections
        if ctype == "directed_only":
            if was_directed:
                segments.append({
                    "voice": "narrator", "type": "lead_text",
                    "text": section["text"],
                    "requires_confirmation": False,
                    "section_id": section.get("id"),
                })
                add_section_extras(section, None)
            else:
                segments.append({
                    "voice": "dealer", "type": "meta",
                    "text": f"There is nothing of interest at {code}.",
                    "requires_confirmation": False,
                })
            continue

        # Unknown condition type — fall through, treat as unconditional (defensive).
        segments.append({
            "voice": "narrator", "type": "lead_text",
            "text": section.get("text", ""),
            "requires_confirmation": False,
            "section_id": section.get("id"),
        })
        add_section_extras(section, None)

    # Track lead in history (or update existing entry on re-visit).
    is_free = any(s.get("is_free_lead") for s in lead.get("sections", [])) or req.is_redirect
    existing = find_history_entry(code)
    if existing is None:
        game_state["leads_followed"].append({
            "location": code,
            "area": lead.get("area", area),
            "number": int(lead.get("number") or number),
            "free": bool(is_free),
            "skipped_conditions": list(skipped_conditions),
            "sections_read": [],
        })
    else:
        # On re-visit, reset skipped tracking; the frontend will record what got read this time.
        existing["skipped_conditions"] = list(skipped_conditions)

    # Auto-circle any letters earned from unconditional/directed sections.
    # (Letters earned inside gated sections only fire if the player confirms;
    # the frontend calls /api/circle-letter when those play.)
    for seg in segments:
        if seg.get("type") == "circle_letter" and "confirmation_group" not in seg:
            game_state["circled_letters"][seg["letter"]] = True

    # Clear the directed_from flag now that we've used it.
    game_state["directed_from"] = None

    return {
        "found": True,
        "location_code": code,
        "already_visited": already_visited,
        "segments": segments,
        "letters_earned": letters_earned,
        "state": state_snapshot(),
    }


class ConfirmRequest(BaseModel):
    context: dict
    answer: bool


@app.post("/api/confirm")
async def confirm_action(body: ConfirmRequest):
    """Handle player Yes/No on a confirmation segment."""
    context = body.context or {}
    answer = body.answer
    ctype = context.get("type")

    result = {"action": "skip", "state": state_snapshot()}

    if not answer:
        return result

    if ctype == "letter_check":
        # Single ('letter') or multiple ('letters') letters to circle on confirm.
        letters = []
        if context.get("letter"):
            letters = [context["letter"]]
        elif context.get("letters"):
            letters = list(context["letters"])
        for l in letters:
            if l in game_state["circled_letters"]:
                game_state["circled_letters"][l] = True
        result["action"] = "play_section"
        result["letters_circled"] = letters
        if letters:
            result["letter_circled"] = letters[0]  # backward-compat for the old frontend field
    elif ctype == "has_letter":
        result["action"] = "play_section"
    elif ctype == "choice":
        result["action"] = "play_section"
    elif ctype == "redirect":
        target = context.get("target")
        if target:
            game_state["directed_from"] = target.replace(" ", "_")
        result["action"] = "redirect"
        result["target"] = target
        result["free"] = context.get("free", False)

    result["state"] = state_snapshot()
    return result


class SectionReadRequest(BaseModel):
    location: str
    section_id: str
    text: str
    voice: str  # 'narrator' typically


@app.post("/api/record-read")
async def record_read(body: SectionReadRequest):
    """Frontend tells us a narrator section was actually played, so history can show it."""
    entry = find_history_entry(body.location)
    if entry is None:
        return {"ok": False}
    sections_read = entry.setdefault("sections_read", [])
    if not any(sr["section_id"] == body.section_id for sr in sections_read):
        sections_read.append({
            "section_id": body.section_id,
            "text": body.text,
            "voice": body.voice,
        })
    return {"ok": True}


# ---------- TTS proxy ----------

class TTSRequest(BaseModel):
    text: str
    voice: str = "narrator"  # "narrator" or "dealer"


@app.post("/api/tts")
async def tts(body: TTSRequest):
    """Proxy ElevenLabs TTS, picking voice ID by segment role."""
    voice_type = (body.voice or "narrator").lower()
    if voice_type == "dealer":
        voice_id = os.getenv("ELEVENLABS_DEALER_VOICE_ID")
    else:
        voice_id = os.getenv("ELEVENLABS_NARRATOR_VOICE_ID")

    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        raise HTTPException(500, "ELEVENLABS_API_KEY not set")
    if not voice_id:
        raise HTTPException(500, f"ELEVENLABS_{voice_type.upper()}_VOICE_ID not set")

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream",
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": body.text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {
                    "stability": 0.6,
                    "similarity_boost": 0.8,
                },
            },
            timeout=30.0,
        )

    if response.status_code != 200:
        raise HTTPException(502, f"ElevenLabs error {response.status_code}: {response.text[:200]}")

    return StreamingResponse(iter([response.content]), media_type="audio/mpeg")


@app.post("/api/undo-last-lead")
async def undo_last_lead():
    if game_state["leads_followed"]:
        removed = game_state["leads_followed"].pop()
        return {"removed": removed, "state": state_snapshot()}
    return {"removed": None, "state": state_snapshot()}
