"""
parse_case.py — Sherlock Holmes Consulting Detective casebook parser.

Reads photographed casebook page images from cases/<case_name>/raw/ and uses
the Gemini Vision API to extract structured JSON for game playback.
"""

import argparse
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-2.5-pro"

# Each physical page is split into TWO virtual pages: left column and right column.
# This eliminates Gemini's need to reason about column reading order — every input
# image is now a single-column strip, read top-to-bottom.

EXTRACTION_PROMPT = """You are parsing photographed pages from the board game "Sherlock Holmes Consulting Detective: The Baker Street Irregulars."

This is column {page_num} of {total_pages} for this case. The image you see is a SINGLE COLUMN of text — the original casebook is two-column, and the image has already been pre-cropped to one column. Read the column TOP TO BOTTOM in straight reading order.
{continuation_note}

Section badges look like a number followed by an area code (e.g. "42 NW", "53 SE", "23 SW"), often in larger or bold type. They mark the START of a new lead. Text that follows directly under a badge belongs to that lead until the next badge.

CONTINUATION:
- If this column starts mid-section (no badge at the very TOP of the column), it is a continuation of the LAST section from the PREVIOUS column. Set is_continuation=true and continues_location to the location code from the previous column (provided in the NOTE above). Emit a single entry with is_continuation=true, continues_location set, and one section containing the continued text.
- Empty section.text values are FORBIDDEN — every section must have its full text from this column.

Extract ALL content into the following JSON structure. Be EXACT with every word — the text will be read aloud during gameplay and must match the booklet precisely.

Return a JSON object with this structure:
{{
  "page_number": {page_num},
  "case_metadata": null,
  "entries": [ ... ]
}}

case_metadata (ONLY on page 1, null otherwise):
{{
  "case_number": 2,
  "case_title": "The Mudlark Mystery",
  "case_date": "Friday, June 17th, 1887"
}}

Each entry in the entries array:
{{
  "location_code": "42 NW",
  "area": "NW",
  "number": 42,
  "is_introduction": false,
  "is_continuation": false,
  "continues_location": null,
  "sections": [
    {{
      "condition_text": null,
      "condition_parsed": null,
      "text": "Full exact text...",
      "circle_letter": null,
      "is_free_lead": false,
      "redirect": null,
      "has_artifact": false,
      "artifact_description": null,
      "artifact_readable_text": null
    }}
  ]
}}

CONDITION TYPES — parse the booklet's conditional instructions into exactly one of these:

1. null — Unconditional, always shown.

2. {{"type": "requires_letter", "letter": "S"}}
   — Triggered by: "Do you have a circled S? If you do, read on:"
   — This is the section you READ when you HAVE the letter.

3. {{"type": "requires_letter_absent", "letter": "S"}}
   — Triggered by: "If not, you learn nothing at X" / "If not, go elsewhere"
   — This is the SHORT FALLBACK text when you DON'T have the letter.

4. {{"type": "choice", "prompt": "Do you want to enter the house? If not, leave and go elsewhere."}}
   — Triggered by: player-choice text like "If you want to enter..."

5. {{"type": "directed_only"}}
   — Triggered by: "Only read on if you have been directed here from another location"

SPLITTING RULES:
- When a lead says "Do you have a circled X? If not, [fallback]. If you do, read on: [text]",
  create TWO sections: one with requires_letter_absent (the fallback), one with requires_letter (the full text).
- When a lead has multiple letter sub-sections like "Circled S: [text]" and "Circled W: [text]",
  each gets its OWN section with its own requires_letter condition.
- The unconditional/main text (before any conditional check) is a separate section with condition: null.

CONTINUATION DETECTION:
- WITHIN-PAGE: As described above, if the TOP of the right column has no section badge, merge it into the section that ended at the bottom of the left column. This produces ONE entry, NOT two.
- CROSS-PAGE: If text at the very TOP of the LEFT column of THIS page has no section badge, it is a continuation of the LAST section from the PREVIOUS page. Set is_continuation: true and continues_location to the location code it continues. Do NOT create a fake entry for this — emit it as a continuation entry with sections that contain only the continuing text.

ARTIFACTS:
- Handwritten notes, logbook entries, torn documents, schedules embedded in the page = artifacts.
- Set has_artifact: true.
- artifact_description: describe what it looks like ("A handwritten patrol schedule on aged paper")
- artifact_readable_text: transcribe everything you can read. For illegible parts, use "[illegible]".

OTHER:
- "Circle the letter X" at end of a section → circle_letter: "X"
- "Turn to 63 NW" → redirect: "63 NW"
- "Turn to 63 NW, but do not count it as an extra lead" → redirect: "63 NW" + is_free_lead: true
- Area banners ("SE AREA", "NW AREA", "WC AREA", "EC AREA") are visual dividers, NOT leads.
- Page 1 has the case introduction — set is_introduction: true for that entry.

Return ONLY valid JSON. No markdown fencing, no commentary, no explanation."""


def parse_column(client, img_bytes: bytes, page_num: int, total_pages: int,
                 prev_last_location: str | None = None) -> dict:
    """Parse a single column image via Gemini Vision."""

    continuation_note = ""
    if page_num > 1 and prev_last_location:
        continuation_note = (
            f"NOTE: The previous column ended with location {prev_last_location}. "
            f"If text at the top of this column has no section header, "
            f"it continues from {prev_last_location}."
        )

    prompt = EXTRACTION_PROMPT.format(
        page_num=page_num,
        total_pages=total_pages,
        continuation_note=continuation_note,
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=16000,
            temperature=0.1,
        ),
    )

    text = (response.text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    return json.loads(text)


def crop_columns(image_path: str) -> tuple[bytes, bytes]:
    """Split a two-column page into (left_jpeg_bytes, right_jpeg_bytes).

    Splits at the horizontal midpoint. The booklet has a clean gutter so a
    50/50 split lands in white space. We add a tiny overlap (a few percent
    each side) to be defensive against off-center photographs — duplicate
    text near the gutter shows up in both halves but Gemini will dedupe by
    section badge boundaries.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    mid = w // 2
    overlap = max(8, int(w * 0.02))  # ~2% overlap each side
    left = img.crop((0, 0, min(w, mid + overlap), h))
    right = img.crop((max(0, mid - overlap), 0, w, h))

    def to_jpeg(im: Image.Image) -> bytes:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    return to_jpeg(left), to_jpeg(right)


def build_section(key: str, index: int, s: dict) -> dict:
    sec = {
        "id": f"{key}_s{index}",
        "condition": s.get("condition_parsed"),
        "text": s["text"],
        "circle_letter": s.get("circle_letter"),
        "is_free_lead": s.get("is_free_lead", False),
        "redirect": s.get("redirect"),
    }
    if s.get("has_artifact"):
        sec["has_artifact"] = True
        sec["artifact_readable_text"] = s.get("artifact_readable_text")
        sec["artifact_voice_note"] = (
            f"There's a document here — "
            f"{s.get('artifact_description', 'an embedded artifact')}. "
            f"I'll read what I can make out, but you may want to check the booklet for the actual image."
        )
    return sec


def collect_letters(case: dict, s: dict) -> None:
    cl = s.get("circle_letter")
    if cl:
        if isinstance(cl, list):
            for x in cl:
                case["letters_used"].add(x)
        else:
            case["letters_used"].add(cl)
    cond = s.get("condition_parsed")
    if cond and isinstance(cond, dict) and cond.get("letter"):
        ltr = cond["letter"]
        if isinstance(ltr, list):
            for x in ltr:
                case["letters_used"].add(x)
        else:
            case["letters_used"].add(ltr)


def expand_list_letter_sections(sections: list) -> list:
    """If Gemini returns a condition with letter as a list (e.g. ['S','W']),
    split it into one section per letter so the server only ever handles single-letter conditions."""
    out = []
    for s in sections:
        cond = s.get("condition_parsed")
        if cond and isinstance(cond, dict) and isinstance(cond.get("letter"), list):
            for letter in cond["letter"]:
                copy = dict(s)
                copy["condition_parsed"] = {**cond, "letter": letter}
                out.append(copy)
        else:
            out.append(s)
    return out


def fix_within_page_orphans(pages: list) -> None:
    """Mutate `pages` in place: fold orphan continuations into the preceding entry on the same page.

    An "orphan continuation" is an entry with is_continuation=true and continues_location null/empty.
    Gemini emits these when it correctly detects a column-break continuation but doesn't link it
    back to the lead at the bottom of the left column. We fold the orphan's text into the FIRST
    empty section of the preceding entry; if no empty section exists, we append it to the last section.
    """
    for page in pages:
        entries = page.get("entries", [])
        new_entries = []
        for entry in entries:
            is_orphan = (
                entry.get("is_continuation")
                and not entry.get("continues_location")
            )
            if is_orphan and new_entries:
                # Find the preceding non-introduction entry to fold into.
                target = None
                for prev in reversed(new_entries):
                    if not prev.get("is_introduction"):
                        target = prev
                        break
                if target is None:
                    new_entries.append(entry)
                    continue

                orphan_text = " ".join(
                    s.get("text", "") for s in entry.get("sections", []) if s.get("text")
                ).strip()

                target_sections = target.setdefault("sections", [])
                empty_idx = next(
                    (i for i, s in enumerate(target_sections) if not (s.get("text") or "").strip()),
                    None,
                )
                if empty_idx is not None:
                    target_sections[empty_idx]["text"] = orphan_text
                elif target_sections:
                    target_sections[-1]["text"] = (
                        (target_sections[-1].get("text") or "").rstrip() + " " + orphan_text
                    ).strip()
                else:
                    # Defensive: target has no sections at all; just attach the orphan's sections.
                    target["sections"] = entry.get("sections", [])

                # Propagate any letter/redirect/artifact metadata the orphan carried.
                for s in entry.get("sections", []):
                    if s.get("circle_letter") and target_sections:
                        target_sections[-1]["circle_letter"] = s["circle_letter"]
                    if s.get("redirect") and target_sections:
                        target_sections[-1]["redirect"] = s["redirect"]
                        if s.get("is_free_lead"):
                            target_sections[-1]["is_free_lead"] = True
                    if s.get("has_artifact") and target_sections:
                        target_sections[-1]["has_artifact"] = True
                        target_sections[-1]["artifact_description"] = s.get("artifact_description")
                        target_sections[-1]["artifact_readable_text"] = s.get("artifact_readable_text")
                # Drop the orphan; its content lives in the target now.
                continue

            new_entries.append(entry)
        page["entries"] = new_entries


def merge_pages(pages: list) -> dict:
    """Merge per-page extractions into a unified case JSON."""
    fix_within_page_orphans(pages)
    case = {
        "case_number": None,
        "case_title": None,
        "case_date": None,
        "letters_used": set(),
        "introduction": None,
        "leads": {},
    }

    for page in pages:
        if page.get("case_metadata"):
            m = page["case_metadata"]
            case["case_number"] = m.get("case_number")
            case["case_title"] = m.get("case_title")
            case["case_date"] = m.get("case_date")

        for entry in page.get("entries", []):
            entry["sections"] = expand_list_letter_sections(entry.get("sections", []))
            if entry.get("is_introduction"):
                intro_text = " ".join(s["text"] for s in entry.get("sections", []))
                if case["introduction"]:
                    case["introduction"]["text"] += " " + intro_text
                else:
                    case["introduction"] = {"text": intro_text}
                continue

            if entry.get("is_continuation") and entry.get("continues_location"):
                key = entry["continues_location"].replace(" ", "_")
                if key in case["leads"] and case["leads"][key]["sections"]:
                    last = case["leads"][key]["sections"][-1]
                    for s in entry.get("sections", []):
                        last["text"] += " " + s["text"]
                        if s.get("circle_letter"):
                            last["circle_letter"] = s["circle_letter"]
                            case["letters_used"].add(s["circle_letter"])
                        if s.get("has_artifact"):
                            last["has_artifact"] = True
                            last["artifact_readable_text"] = s.get("artifact_readable_text")
                            last["artifact_voice_note"] = (
                                f"There's a document here — "
                                f"{s.get('artifact_description', 'an embedded artifact')}. "
                                f"I'll read what I can make out, but you may want to check the booklet for the actual image."
                            )
                continue

            if not entry.get("location_code"):
                continue

            key = entry["location_code"].replace(" ", "_")

            if key in case["leads"]:
                existing = case["leads"][key]
                for s in entry.get("sections", []):
                    sec = build_section(key, len(existing["sections"]), s)
                    collect_letters(case, s)
                    existing["sections"].append(sec)
                continue

            lead = {
                "location_code": entry["location_code"],
                "area": entry.get("area", ""),
                "number": entry.get("number", 0),
                "sections": [],
            }

            for i, s in enumerate(entry.get("sections", [])):
                sec = build_section(key, i, s)
                collect_letters(case, s)
                lead["sections"].append(sec)

            case["leads"][key] = lead

    case["letters_used"] = sorted(case["letters_used"])
    return case


def parse_pages_arg(s: str | None) -> set[int] | None:
    """Parse --pages argument like '2,3,7-9' into a set of page numbers, or None for all."""
    if not s:
        return None
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def parse_case(case_name: str, force: bool = False, only_pages: set[int] | None = None) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set. Add it to your .env file.", file=sys.stderr)
        print("Get a key at: https://aistudio.google.com/apikey", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    raw_dir = f"cases/{case_name}/raw"
    output_path = f"cases/{case_name}/{case_name}.json"

    image_files = sorted(
        glob.glob(os.path.join(raw_dir, "*.jpg"))
        + glob.glob(os.path.join(raw_dir, "*.jpeg"))
        + glob.glob(os.path.join(raw_dir, "*.png"))
        + glob.glob(os.path.join(raw_dir, "*.JPG"))
        + glob.glob(os.path.join(raw_dir, "*.JPEG"))
        + glob.glob(os.path.join(raw_dir, "*.PNG"))
    )

    if not image_files:
        print(f"No images found in {raw_dir}", file=sys.stderr)
        sys.exit(1)

    # Build the column sequence: each physical page → 2 virtual columns (L then R).
    # Caller's --pages refers to PHYSICAL page numbers; we re-fetch both columns of those pages.
    columns: list[dict] = []  # {col_num, page_num, side, src_path, cache_path}
    for i, img_path in enumerate(image_files):
        page_num = i + 1
        for side in ("L", "R"):
            col_num = len(columns) + 1
            columns.append({
                "col_num": col_num,
                "page_num": page_num,
                "side": side,
                "src_path": img_path,
                "cache_path": f"cases/{case_name}/_parsed_pages/col_{col_num:02d}_{side}.json",
            })

    total_cols = len(columns)
    print(f"Parsing {total_cols} columns ({len(image_files)} pages × 2) for {case_name} with {MODEL}...")

    cache_dir = f"cases/{case_name}/_parsed_pages"
    os.makedirs(cache_dir, exist_ok=True)

    all_pages = []
    prev_last_location = None
    crop_cache: dict[str, tuple[bytes, bytes]] = {}

    for col in columns:
        cache_path = col["cache_path"]
        page_num = col["col_num"]
        page_data = None

        wants_refetch = force or (only_pages is not None and col["page_num"] in only_pages)
        if wants_refetch and os.path.isfile(cache_path):
            os.remove(cache_path)

        if not wants_refetch and os.path.isfile(cache_path):
            print(f"  Col {col['col_num']:02d} (page {col['page_num']} {col['side']}): cached")
            try:
                with open(cache_path) as f:
                    page_data = json.load(f)
            except (OSError, json.JSONDecodeError):
                page_data = None

        if page_data is None:
            print(f"  Col {col['col_num']:02d} (page {col['page_num']} {col['side']}): {os.path.basename(col['src_path'])}")
            if col["src_path"] not in crop_cache:
                crop_cache[col["src_path"]] = crop_columns(col["src_path"])
            left_bytes, right_bytes = crop_cache[col["src_path"]]
            img_bytes = left_bytes if col["side"] == "L" else right_bytes

            try:
                page_data = parse_column(client, img_bytes, page_num, total_cols, prev_last_location)
                with open(cache_path, "w") as f:
                    json.dump(page_data, f, indent=2)
            except json.JSONDecodeError as e:
                print(f"    ERROR: Could not parse JSON from col {col['col_num']}: {e}", file=sys.stderr)
                continue
            except Exception as e:
                print(f"    ERROR on col {col['col_num']}: {e}", file=sys.stderr)
                continue

        all_pages.append(page_data)

        entries = page_data.get("entries", [])
        if entries:
            last_entry = entries[-1]
            if not last_entry.get("is_introduction") and last_entry.get("location_code"):
                prev_last_location = last_entry["location_code"]

    case = merge_pages(all_pages)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(case, f, indent=2)

    areas = sorted({lead["area"] for lead in case["leads"].values() if lead.get("area")})
    print(f"\nDone! Written to {output_path}")
    print(f"  Case {case['case_number']}: {case['case_title']} — {case['case_date']}")
    print(f"  {len(case['leads'])} leads across {len(areas)} areas ({', '.join(areas)})")
    print(f"  Letters used: {' '.join(case['letters_used'])}")

    # Warn about empty sections — these usually indicate text dropped by the vision model.
    empty = []
    for code, lead in case["leads"].items():
        for i, s in enumerate(lead.get("sections", [])):
            if not (s.get("text") or "").strip():
                empty.append((lead["location_code"], i, s.get("condition")))
    if empty:
        print(f"\n  ⚠ {len(empty)} EMPTY section(s) detected — likely dropped by vision model:")
        for code, idx, cond in empty:
            print(f"    {code} sec[{idx}] cond={cond}")
        print(f"  Try re-parsing the affected page(s) with: python parse_case.py --case {case_name} --pages <N>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse SHCD casebook pages into structured JSON",
    )
    parser.add_argument("--case", required=True, help="Case folder name, e.g., case2")
    parser.add_argument("--force", action="store_true",
                        help="Ignore cache and re-parse every page from scratch")
    parser.add_argument("--pages", type=str, default=None,
                        help="Re-parse only these pages, keep cache for others. e.g. '2,3' or '2-5'")
    args = parser.parse_args()
    parse_case(args.case, force=args.force, only_pages=parse_pages_arg(args.pages))
