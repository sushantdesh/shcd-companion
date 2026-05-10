"""Convert gemini_manual_parsed.json (asterisk-marked text) into the structured
case JSON the FastAPI server consumes.

Schema produced:
{
  "case_number": 2,
  "case_title": "...",
  "case_date": "...",
  "letters_used": [...],
  "introduction": {"text": "..."},
  "leads": {
    "53_SE": {
      "location_code": "53 SE",
      "area": "SE",
      "number": 53,
      "sections": [
        {"id": "...", "condition": null|{...}, "text": "...",
         "circle_letter": null|"X", "is_free_lead": false,
         "redirect": null|"63 NW",
         "has_artifact": true|false, "artifact_readable_text": "...",
         "artifact_voice_note": "..."}
      ]
    }
  }
}

Conditions used:
  null
  {"type": "requires_letter", "letter": "X"}
  {"type": "requires_letter", "letters": ["B","S"]}        # ALL must be circled
  {"type": "requires_letter_absent", "letter": "X"}
  {"type": "requires_letter_absent", "letters": ["B","C"]} # ALL must be absent
  {"type": "choice", "prompt": "..."}
  {"type": "choice", "prompt": "...", "requires_letter": "V"}  # V must be circled
  {"type": "directed_only"}
"""

import json
import re
import sys
from pathlib import Path

CASE_DIR = Path("cases/case2")
INPUT = CASE_DIR / "gemini_manual_parsed.json"
OUTPUT = CASE_DIR / "case2.json"

CASE_META = {
    "case_number": 2,
    "case_title": "The Mudlark Mystery",
    "case_date": "Friday, June 17th, 1887",
}


# ---------- Pre-processing ----------

# Plain-text instruction patterns. Order matters: we apply them sequentially,
# and after each wrap the rejoined text is re-split by asterisks so subsequent
# patterns don't reach into the new marker.
_INSTRUCTION_PATTERNS: list[tuple[str, int]] = [
    # Skip-jump-alt (52 EC): "Do you have a circled W? If so, skip ... If you do not, read on."
    (r"(Do you have a circled [A-Z]\?\s*If so,\s*skip.*?If you do not,?\s*read on\.)", re.DOTALL),
    # Standard check: "Do you have a circled X[ and/or [a] circled Y]? [If not, ...] If you do, read on[:.]"
    (r"(Do you have a circled [A-Z](?:\s+(?:and|or)\s+(?:a\s+)?(?:circled\s+)?[A-Z])?\?"
     r"(?:[^*]*?If you do,)?[^*]*?read on[:.])", re.DOTALL),
    # "Only read this section if you have a circled X:" / "Only read on if you have a circled X[:.]"
    (r"(Only read (?:on|this section) if you have a circled [A-Z][:.]?)", 0),
    # "Only read on if you have been directed here from another location, ..."
    (r"(Only read on if you have been directed here from another location[^*]*?\.)", re.DOTALL),
    # "Circle the letter X."
    (r"(Circle the letter [A-Z]\.)", 0),
    # "Turn to XX YY[, ... extra lead ...]."
    (r"(Turn to \d+\s*[A-Z]+(?:\s*,\s*but do not count it as an extra lead[^.]*)?\.)", 0),
]


def _apply_to_non_markers(text: str, pattern: str, flags: int) -> str:
    """Apply re.sub(pattern, '*\\1*', ...) only to regions OUTSIDE existing *...* spans."""
    out = []
    pos = 0
    for m in re.finditer(r"\*[^*]+?\*", text, re.DOTALL):
        chunk = text[pos:m.start()]
        out.append(re.sub(pattern, r"*\1*", chunk, flags=flags))
        out.append(m.group(0))
        pos = m.end()
    out.append(re.sub(pattern, r"*\1*", text[pos:], flags=flags))
    return "".join(out)


def normalize_markers(text: str) -> str:
    """Wrap unmarked plain-text instructions in *...*. Applies patterns sequentially,
    re-splitting on asterisks between each so a wrapped match isn't reopened by a later pattern."""
    for pattern, flags in _INSTRUCTION_PATTERNS:
        text = _apply_to_non_markers(text, pattern, flags)
    return text


# ---------- Tokenization ----------

def tokenize(text: str) -> list[tuple[str, str]]:
    """Split text into ('text', value) and ('marker', value) tokens.
    Markers are *...* (asterisk-delimited italic instructions in the booklet)."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in re.finditer(r"\*([^*]+?)\*", text, re.DOTALL):
        if m.start() > pos:
            t = text[pos:m.start()].strip()
            if t:
                tokens.append(("text", t))
        v = m.group(1).strip()
        if v:
            tokens.append(("marker", v))
        pos = m.end()
    if pos < len(text):
        t = text[pos:].strip()
        if t:
            tokens.append(("text", t))
    return tokens


# ---------- Marker classification ----------

def parse_check_tail(tail: str) -> dict:
    """Extract optional fallback text from the part after 'Do you have ...?'."""
    tail = tail.strip()
    m = re.match(r"^If not,\s*(.+?)\.\s*If (?:you do|so)\b.*$", tail, re.DOTALL)
    if m:
        return {"fallback": m.group(1).strip()}
    return {"fallback": None}


def classify(marker: str) -> tuple[str, object]:
    t = marker.strip()

    # *Circle the letter X.*
    cm = re.match(r"^Circle the letter ([A-Z])\.?$", t)
    if cm:
        return ("circle_letter", cm.group(1))

    # *Turn to XX YY[, but do not count it as an extra lead...].*
    rm = re.match(r"^Turn to (\d+\s*[A-Z]+)\s*(.*?)\.?$", t, re.DOTALL)
    if rm:
        target = re.sub(r"\s+", " ", rm.group(1).strip())
        free = "do not count it as an extra lead" in (rm.group(2) or "").lower()
        return ("redirect", {"target": target, "free": free})

    # 27 NW pattern: "If you have a circled V, skip... If you do not have a circled V, read on:"
    sj = re.match(
        r"^If you have a circled ([A-Z]),\s*skip.*?If you do not have a circled \1,?\s*read on:?$",
        t, re.DOTALL | re.IGNORECASE,
    )
    if sj:
        return ("enter_letter_absent", sj.group(1))

    # 52 EC pattern: "Do you have a circled W? If so, skip... If you do not, read on."
    sja = re.match(
        r"^Do you have a circled ([A-Z])\?\s*If so,\s*skip.*?If you do not,?\s*read on\.?$",
        t, re.DOTALL | re.IGNORECASE,
    )
    if sja:
        return ("enter_letter_absent", sja.group(1))

    # "Only read on if you have a circled V:" / "Only read this section if you have a circled W:"
    irm = re.match(r"^Only read (?:on|this section) if you have a circled ([A-Z]):?\s*$", t)
    if irm:
        return ("enter_letter_present", irm.group(1))

    # Directed only
    if "directed here from another location" in t.lower():
        return ("directed_only", t)

    # Choice
    if re.match(r"^If you want to ", t, re.IGNORECASE):
        return ("choice", t)

    # Multi-letter AND check
    am = re.match(r"^Do you have a circled ([A-Z]) and a circled ([A-Z])\s*\?\s*(.*)$", t, re.DOTALL)
    if am:
        return ("check_and", {
            "letters": [am.group(1), am.group(2)],
            **parse_check_tail(am.group(3)),
        })

    # OR check (with multi-letter sub-sections following)
    # Accepts: "circled X or a circled Y" / "circled X or circled Y" / "circled X or Y"
    om = re.match(r"^Do you have a circled ([A-Z]) or (?:a )?(?:circled )?([A-Z])\s*\?\s*(.*)$", t, re.DOTALL)
    if om:
        return ("check_or", {
            "letters": [om.group(1), om.group(2)],
            **parse_check_tail(om.group(3)),
        })

    # Single-letter check
    sc = re.match(r"^Do you have a circled ([A-Z])\s*\?\s*(.*)$", t, re.DOTALL)
    if sc:
        return ("check_single", {
            "letter": sc.group(1),
            **parse_check_tail(sc.group(2)),
        })

    # *Circled X:* sub-section header (used after a check_or marker)
    sh = re.match(r"^Circled\s+([A-Z]):\s*(.*)$", t, re.DOTALL)
    if sh:
        return ("subhead", {"letter": sh.group(1), "inline_text": sh.group(2)})

    return ("unknown", t)


# ---------- Section building ----------

def make_section(*, sid, condition, text, circle_letter=None, is_free_lead=False,
                 redirect=None, has_artifact=False, artifact_readable_text=None,
                 artifact_description=None):
    sec = {
        "id": sid,
        "condition": condition,
        "text": (text or "").strip(),
        "circle_letter": circle_letter,
        "is_free_lead": is_free_lead,
        "redirect": redirect,
    }
    if has_artifact:
        sec["has_artifact"] = True
        sec["artifact_readable_text"] = (artifact_readable_text or "").strip()
        sec["artifact_voice_note"] = (
            f"There's a document here — "
            f"{artifact_description or 'an embedded artifact'}. "
            f"I'll read what I can make out, but you may want to check the booklet for the actual image."
        )
    return sec


def parse_lead(entry: dict) -> tuple[str, dict] | None:
    """Convert one manual-JSON entry (non-introduction) into (key, lead-dict)."""
    section_label = entry["section"].strip()
    m = re.match(r"^(\d+)\s+([A-Z]+)$", section_label)
    if not m:
        return None
    number = int(m.group(1))
    area = m.group(2)
    code = f"{number} {area}"
    key = f"{number}_{area}"

    raw_text = entry["text"]
    has_artifact = bool(entry.get("artifact"))
    artifact_text = (entry.get("artifact_text") or "").strip() or None

    tokens = tokenize(normalize_markers(raw_text))

    sections: list[dict] = []
    sid_counter = 0

    def next_sid():
        nonlocal sid_counter
        sid = f"{key}_s{sid_counter}"
        sid_counter += 1
        return sid

    # State during the walk
    pending_text = ""        # accumulated narrator text waiting to be flushed
    pending_condition = None # condition for the next section to be flushed
    context_letter = None    # set when we enter "Only read on if you have a circled X:" — gates subsequent sections
    last_section: dict | None = None  # last emitted section, for circle_letter/redirect/artifact attachment

    def flush(condition_override="__keep__"):
        """Flush pending_text into a new section with current pending_condition (or override)."""
        nonlocal pending_text, pending_condition, last_section
        if not pending_text.strip() and condition_override == "__keep__":
            return None
        cond = pending_condition if condition_override == "__keep__" else condition_override
        sec = make_section(sid=next_sid(), condition=cond, text=pending_text)
        sections.append(sec)
        last_section = sec
        pending_text = ""
        pending_condition = None
        return sec

    def attach_artifact_to_last(art_text, description=None):
        """Mark the most recently emitted section as having an artifact."""
        nonlocal last_section
        if last_section is None:
            return
        last_section["has_artifact"] = True
        last_section["artifact_readable_text"] = art_text or ""
        last_section["artifact_voice_note"] = (
            f"There's a document here — "
            f"{description or 'an embedded artifact'}. "
            f"I'll read what I can make out, but you may want to check the booklet for the actual image."
        )

    def with_context(cond):
        """If we're inside an 'Only read on if you have a circled X:' block, gate the condition by X."""
        if context_letter is None:
            return cond
        if cond is None:
            return {"type": "requires_letter", "letter": context_letter}
        if cond.get("type") == "choice":
            return {**cond, "requires_letter": context_letter}
        # Already has a condition (e.g. another requires_letter): leave as-is.
        return cond

    i = 0
    while i < len(tokens):
        kind, val = tokens[i]

        if kind == "text":
            pending_text = (pending_text + " " + val).strip() if pending_text else val
            i += 1
            continue

        # kind == "marker"
        role, payload = classify(val)

        if role == "circle_letter":
            # Attach to last section if we have one and no pending text;
            # otherwise flush pending text first as its own section.
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            if last_section is not None:
                last_section["circle_letter"] = payload
            i += 1
            continue

        if role == "redirect":
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            if last_section is not None:
                last_section["redirect"] = payload["target"]
                if payload["free"]:
                    last_section["is_free_lead"] = True
            i += 1
            continue

        if role == "directed_only":
            # Flush any prior pending_text (rare for this pattern), then
            # start a directed_only section with whatever text follows.
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            pending_condition = {"type": "directed_only"}
            i += 1
            continue

        if role == "choice":
            # Choice marker: dealer-prompt = the marker text. Subsequent narrator
            # text becomes the "yes" payload of this choice.
            if pending_text:
                # Anything before the choice is its own section (or merged into prior context).
                flush(condition_override=with_context(pending_condition))
            choice_cond = {"type": "choice", "prompt": payload}
            pending_condition = with_context(choice_cond)
            i += 1
            continue

        if role == "enter_letter_absent":
            # 27 NW / 52 EC pattern — what follows (until enter_letter_present) is the X-absent section.
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            pending_condition = {"type": "requires_letter_absent", "letter": payload}
            context_letter = None
            i += 1
            continue

        if role == "enter_letter_present":
            # 27 NW / 52 EC pattern — set context: subsequent sections require this letter.
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            context_letter = payload
            pending_condition = {"type": "requires_letter", "letter": payload}
            i += 1
            continue

        if role == "check_single":
            # Single-letter check: emit fallback (if any) + requires_letter section.
            # Flush any prior unconditional text first.
            letter = payload["letter"]
            fallback = payload["fallback"]
            if pending_text:
                flush(condition_override=with_context(pending_condition))

            if fallback:
                # Emit fallback section (independent of pending_text).
                pending_text = fallback
                flush(condition_override=with_context(
                    {"type": "requires_letter_absent", "letter": letter}
                ))

            # Set up the requires_letter section to be filled by following text.
            pending_condition = with_context({"type": "requires_letter", "letter": letter})
            i += 1
            continue

        if role == "check_and":
            letters = payload["letters"]
            fallback = payload["fallback"]
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            if fallback:
                pending_text = fallback
                flush(condition_override=with_context(
                    {"type": "requires_letter_absent", "letters": letters}
                ))
            pending_condition = with_context({"type": "requires_letter", "letters": letters})
            i += 1
            continue

        if role == "check_or":
            letters = payload["letters"]
            fallback = payload["fallback"]
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            if fallback:
                pending_text = fallback
                flush(condition_override=with_context(
                    {"type": "requires_letter_absent", "letters": letters}
                ))
            # No pending_condition — the next markers should be subhead/letter sub-sections.
            pending_condition = None
            i += 1
            continue

        if role == "subhead":
            letter = payload["letter"]
            inline_text = payload["inline_text"]
            if pending_text:
                flush(condition_override=with_context(pending_condition))
            pending_condition = with_context({"type": "requires_letter", "letter": letter})
            if inline_text:
                pending_text = inline_text
            i += 1
            continue

        # Unknown marker: keep its text as part of the narrator stream so we don't lose it.
        pending_text = (pending_text + " " + val).strip() if pending_text else val
        i += 1

    # Final flush of text + condition.
    # Special case: when the lead's text ENDS with "...read on:*" (no body follows),
    # the artifact_text is the narrator content for the pending condition (e.g. 5 SW).
    artifact_consumed = False
    if pending_text:
        flush(condition_override=with_context(pending_condition))
    elif pending_condition is not None and has_artifact and artifact_text:
        pending_text = artifact_text
        flush(condition_override=with_context(pending_condition))
        sections[-1]["has_artifact"] = True
        sections[-1]["artifact_readable_text"] = artifact_text
        sections[-1]["artifact_voice_note"] = (
            "There's a document here — an embedded artifact. "
            "I'll read what I can make out, but you may want to check the booklet for the actual image."
        )
        artifact_consumed = True

    # Attach the artifact to the last narrative-bearing section that's plausibly its host.
    # Skip empty fallbacks like "go elsewhere" — artifacts belong to substantive sections.
    if has_artifact and artifact_text and not artifact_consumed:
        target = None
        for s in reversed(sections):
            body = s["text"].strip()
            cond = s.get("condition")
            is_short_fallback = (
                isinstance(cond, dict)
                and cond.get("type") == "requires_letter_absent"
                and len(body) < 60
            )
            if body and not is_short_fallback:
                target = s
                break
        if target is not None:
            target["has_artifact"] = True
            target["artifact_readable_text"] = artifact_text
            target["artifact_voice_note"] = (
                "There's a document here — an embedded artifact. "
                "I'll read what I can make out, but you may want to check the booklet for the actual image."
            )

    # Drop sections with truly empty text (e.g. dangling choice with no body).
    sections = [s for s in sections if s["text"].strip()]

    # Re-id sections sequentially so IDs are tidy after dropping any.
    for idx, s in enumerate(sections):
        s["id"] = f"{key}_s{idx}"

    return key, {
        "location_code": code,
        "area": area,
        "number": number,
        "sections": sections,
    }


# ---------- Letter collection ----------

def collect_letters(case: dict) -> list[str]:
    letters: set[str] = set()
    for lead in case["leads"].values():
        for s in lead["sections"]:
            cl = s.get("circle_letter")
            if cl:
                letters.add(cl)
            cond = s.get("condition")
            if isinstance(cond, dict):
                if cond.get("letter"):
                    letters.add(cond["letter"])
                for x in cond.get("letters") or []:
                    letters.add(x)
                if cond.get("requires_letter"):
                    letters.add(cond["requires_letter"])
    return sorted(letters)


# ---------- Main ----------

def main():
    if not INPUT.is_file():
        print(f"ERROR: {INPUT} not found", file=sys.stderr)
        sys.exit(1)

    data = json.load(open(INPUT))

    case = {
        **CASE_META,
        "letters_used": [],
        "introduction": None,
        "leads": {},
    }

    for entry in data:
        if entry.get("area", "").upper() == "INTRODUCTION":
            case["introduction"] = {"text": entry["text"].strip()}
            continue
        result = parse_lead(entry)
        if not result:
            print(f"  Skipped (couldn't parse section label): {entry.get('section')}", file=sys.stderr)
            continue
        key, lead = result
        case["leads"][key] = lead

    case["letters_used"] = collect_letters(case)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(case, f, indent=2)

    areas = sorted({l["area"] for l in case["leads"].values() if l.get("area")})
    print(f"Done! Written to {OUTPUT}")
    print(f"  Case {case['case_number']}: {case['case_title']} — {case['case_date']}")
    print(f"  {len(case['leads'])} leads across {len(areas)} areas ({', '.join(areas)})")
    print(f"  Letters used: {' '.join(case['letters_used'])}")

    # Empty-section check.
    empty = []
    for code_key, lead in case["leads"].items():
        for i, s in enumerate(lead["sections"]):
            if not s["text"].strip():
                empty.append((lead["location_code"], i, s.get("condition")))
    if empty:
        print(f"\n  ⚠ {len(empty)} EMPTY section(s):")
        for c, i, cond in empty:
            print(f"    {c} sec[{i}] cond={cond}")


if __name__ == "__main__":
    main()
