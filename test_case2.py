"""Tests for the case2 conversion + server flow.

Run after starting the server (uvicorn server:app --port 8765):
    .venv/bin/python test_case2.py

Two layers:
  - Static JSON tests:  manual JSON ↔ converted case2.json fidelity + structure.
  - Server flow tests:  hits the running API to verify real game scenarios,
                        including a randomized walk for non-determinism.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8765"
CASE_FILE = Path("cases/case2/case2.json")
MANUAL_FILE = Path("cases/case2/gemini_manual_parsed.json")

client = httpx.Client(base_url=BASE, timeout=15)

# ---------- Reporting ----------

results = {"pass": 0, "fail": 0, "fails": []}


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        results["pass"] += 1
        print(f"  ✓ {name}")
    else:
        results["fail"] += 1
        full = f"{name}" + (f" — {detail}" if detail else "")
        results["fails"].append(full)
        print(f"  ✗ {name}" + (f" — {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------- API helpers ----------

def reload_case() -> dict:
    return client.post("/api/load-case", json={"folder": "case2"}).json()


def state() -> dict:
    return client.get("/api/state").json()


def resolve(loc: str, is_redirect: bool = False) -> dict:
    return client.post("/api/resolve-lead",
                       json={"location": loc, "is_redirect": is_redirect}).json()


def circle(letter: str) -> dict:
    return client.post("/api/circle-letter", json={"letter": letter}).json()


def toggle(letter: str) -> dict:
    return client.post("/api/toggle-letter", json={"letter": letter}).json()


def confirm(context: dict, answer: bool) -> dict:
    return client.post("/api/confirm",
                       json={"context": context, "answer": answer}).json()


# ---------- Static JSON tests ----------

def parse_section_label(label: str) -> tuple[int, str] | None:
    m = re.match(r"^(\d+)\s+([A-Z]+)$", (label or "").strip())
    return (int(m.group(1)), m.group(2)) if m else None


def normalize_text(t: str) -> str:
    """Strip asterisks + collapse whitespace."""
    t = re.sub(r"\*+", " ", t or "")
    return re.sub(r"\s+", " ", t).strip()


def word_set(text: str, min_len: int = 4) -> set[str]:
    """Meaningful words (alpha-only, length≥4, lowercased)."""
    return {w for w in re.findall(r"[a-zA-Z]+", (text or "").lower()) if len(w) >= min_len}


def test_files_load() -> tuple[list, dict]:
    section("Files load")
    manual = json.load(open(MANUAL_FILE))
    case = json.load(open(CASE_FILE))
    check("manual JSON has entries", len(manual) > 0)
    check("case2.json has leads", len(case.get("leads") or {}) > 0)
    return manual, case


def test_intro_preserved(manual: list, case: dict) -> None:
    section("Introduction preserved")
    intro_entry = next((e for e in manual if e["area"].upper() == "INTRODUCTION"), None)
    check("manual has introduction", intro_entry is not None)
    check("case has introduction", isinstance(case.get("introduction"), dict))
    if intro_entry and case.get("introduction"):
        m = normalize_text(intro_entry["text"])
        c = normalize_text(case["introduction"]["text"])
        check("intro text exactly matches", m == c,
              detail=f"manual={len(m)} chars, case={len(c)} chars")


def test_lead_count(manual: list, case: dict) -> None:
    section("Lead count + presence")
    manual_leads = [e for e in manual if e["area"].upper() != "INTRODUCTION"]
    check("34 leads in case", len(case["leads"]) == 34,
          detail=f"got {len(case['leads'])}")
    check("34 leads in manual", len(manual_leads) == 34,
          detail=f"got {len(manual_leads)}")
    for entry in manual_leads:
        ps = parse_section_label(entry["section"])
        if not ps:
            continue
        n, a = ps
        check(f"  {entry['section']} present in case", f"{n}_{a}" in case["leads"])


def test_word_coverage(manual: list, case: dict) -> None:
    """For each lead, ≥95% of meaningful manual words should appear somewhere in
    the case (section text + artifact text + condition prompts).
    Note: instructional vocabulary used inside markers like 'Do you have a circled X?'
    is moved to dealer-emitted prompts at runtime, not stored on sections — so we
    also collect words from condition.prompt and condition.type itself, plus a small
    allow-list of instruction stems that are never preserved verbatim."""
    section("Word coverage (manual ⊆ case + dealer prompts)")
    INSTRUCTION_STEMS = {
        "circle", "circled", "letter", "letters",
        "read", "below", "section", "sections",
        "relevant", "directed", "interest", "another",
        "have", "been", "begins", "count",
        "from", "here", "skip", "straight",
        "only", "otherwise", "location", "nothing",
    }
    for entry in manual:
        if entry["area"].upper() == "INTRODUCTION":
            continue
        ps = parse_section_label(entry["section"])
        if not ps:
            continue
        n, a = ps
        lead = case["leads"].get(f"{n}_{a}")
        if not lead:
            continue

        manual_text = entry["text"]
        if entry.get("artifact_text"):
            manual_text += " " + entry["artifact_text"]
        manual_words = word_set(manual_text) - INSTRUCTION_STEMS

        combined_parts = []
        for s in lead["sections"]:
            combined_parts.append(s.get("text") or "")
            combined_parts.append(s.get("artifact_readable_text") or "")
            cond = s.get("condition") or {}
            if isinstance(cond, dict) and cond.get("prompt"):
                combined_parts.append(cond["prompt"])
        case_words = word_set(" ".join(combined_parts))

        missing = manual_words - case_words
        coverage = (len(manual_words) - len(missing)) / max(1, len(manual_words))
        if coverage < 0.95:
            check(f"  {entry['section']} ≥95% word coverage", False,
                  detail=f"{coverage:.0%}, missing: {sorted(missing)[:8]}")
        else:
            check(f"  {entry['section']} ≥95% word coverage", True)


def test_artifacts_preserved(manual: list, case: dict) -> None:
    section("Artifacts preserved")
    for entry in manual:
        if not entry.get("artifact"):
            continue
        if entry["area"].upper() == "INTRODUCTION":
            continue
        ps = parse_section_label(entry["section"])
        if not ps:
            continue
        n, a = ps
        lead = case["leads"].get(f"{n}_{a}")
        if not lead:
            continue
        art_text = (entry.get("artifact_text") or "").strip()
        # The artifact text must appear somewhere in the lead — either as
        # artifact_readable_text on a section, or as the section's body text
        # (5 SW case where the artifact was the conditional content).
        seen = False
        for s in lead["sections"]:
            if art_text and (
                s.get("artifact_readable_text") and art_text in s["artifact_readable_text"]
                or art_text in s.get("text", "")
            ):
                seen = True
                break
        check(f"  {entry['section']} artifact text preserved somewhere", seen)


def test_letters_used_consistent(manual: list, case: dict) -> None:
    section("letters_used consistency")
    referenced: set[str] = set()
    earned: set[str] = set()
    for lead in case["leads"].values():
        for s in lead["sections"]:
            cl = s.get("circle_letter")
            if cl:
                earned.add(cl)
            cond = s.get("condition")
            if isinstance(cond, dict):
                if cond.get("letter"):
                    referenced.add(cond["letter"])
                for x in cond.get("letters") or []:
                    referenced.add(x)
                if cond.get("requires_letter"):
                    referenced.add(cond["requires_letter"])
    declared = set(case["letters_used"])
    check("declared ⊇ referenced", referenced <= declared,
          detail=f"missing: {sorted(referenced - declared)}")
    check("declared ⊇ earned", earned <= declared,
          detail=f"missing: {sorted(earned - declared)}")
    check("9 distinct letters used (B C E N R S T V W)",
          declared == {"B", "C", "E", "N", "R", "S", "T", "V", "W"},
          detail=f"got {sorted(declared)}")


def test_no_empty_sections(case: dict) -> None:
    section("No empty sections")
    for code_key, lead in case["leads"].items():
        for i, s in enumerate(lead["sections"]):
            check(f"  {lead['location_code']} sec[{i}] has text",
                  bool(s.get("text", "").strip()),
                  detail=f"cond={s.get('condition')}")


def test_specific_leads_structure(case: dict) -> None:
    """Verify the structurally complex leads have the right shape."""
    section("Specific lead structures")

    leads = case["leads"]

    # 53 SE: 2 sections — fallback S + requires_letter S
    l = leads.get("53_SE")
    check("53 SE: 2 sections", l and len(l["sections"]) == 2)
    if l:
        check("53 SE [0]: requires_letter_absent S",
              l["sections"][0]["condition"] == {"type": "requires_letter_absent", "letter": "S"})
        check("53 SE [1]: requires_letter S",
              l["sections"][1]["condition"] == {"type": "requires_letter", "letter": "S"})

    # 13 SW: 3 sections — uncond+circle R, requires_letter S, requires_letter W+circle N
    l = leads.get("13_SW")
    check("13 SW: 3 sections", l and len(l["sections"]) == 3)
    if l and len(l["sections"]) == 3:
        s0, s1, s2 = l["sections"]
        check("13 SW [0]: unconditional + circle R",
              s0["condition"] is None and s0.get("circle_letter") == "R")
        check("13 SW [1]: requires_letter S",
              s1["condition"] == {"type": "requires_letter", "letter": "S"})
        check("13 SW [2]: requires_letter W + circle N",
              s2["condition"] == {"type": "requires_letter", "letter": "W"}
              and s2.get("circle_letter") == "N")

    # 5 WC: 3 sections — fallback [B,C], requires_letter B, requires_letter C
    l = leads.get("5_WC")
    check("5 WC: 3 sections", l and len(l["sections"]) == 3)
    if l and len(l["sections"]) == 3:
        s0, s1, s2 = l["sections"]
        check("5 WC [0]: requires_letter_absent letters=[B,C]",
              s0["condition"] == {"type": "requires_letter_absent", "letters": ["B", "C"]})
        check("5 WC [1]: requires_letter B",
              s1["condition"] == {"type": "requires_letter", "letter": "B"})
        check("5 WC [2]: requires_letter C",
              s2["condition"] == {"type": "requires_letter", "letter": "C"})

    # 27 NW: 3 sections — V-absent (with redirect 63 NW free), V-present, choice w/ requires_letter V
    l = leads.get("27_NW")
    check("27 NW: 3 sections", l and len(l["sections"]) == 3)
    if l and len(l["sections"]) == 3:
        s0, s1, s2 = l["sections"]
        check("27 NW [0]: requires_letter_absent V + redirect 63 NW free",
              s0["condition"] == {"type": "requires_letter_absent", "letter": "V"}
              and s0.get("redirect") == "63 NW"
              and s0.get("is_free_lead") is True)
        check("27 NW [1]: requires_letter V",
              s1["condition"] == {"type": "requires_letter", "letter": "V"})
        check("27 NW [2]: choice with requires_letter V + circle C + artifact",
              isinstance(s2["condition"], dict)
              and s2["condition"].get("type") == "choice"
              and s2["condition"].get("requires_letter") == "V"
              and s2.get("circle_letter") == "C"
              and s2.get("has_artifact") is True)

    # 42 NW: 3 sections — uncond, fallback [B,S], requires_letter [B,S]
    l = leads.get("42_NW")
    check("42 NW: 3 sections", l and len(l["sections"]) == 3)
    if l and len(l["sections"]) == 3:
        s0, s1, s2 = l["sections"]
        check("42 NW [0]: unconditional Holmes intro",
              s0["condition"] is None and "Holmes" in s0["text"])
        check("42 NW [1]: requires_letter_absent letters=[B,S]",
              s1["condition"] == {"type": "requires_letter_absent", "letters": ["B", "S"]})
        check("42 NW [2]: requires_letter letters=[B,S]",
              s2["condition"] == {"type": "requires_letter", "letters": ["B", "S"]})

    # 63 NW: 1 section — directed_only + circle V
    l = leads.get("63_NW")
    check("63 NW: 1 section", l and len(l["sections"]) == 1)
    if l and len(l["sections"]) == 1:
        s0 = l["sections"][0]
        check("63 NW [0]: directed_only + circle V",
              s0["condition"] == {"type": "directed_only"}
              and s0.get("circle_letter") == "V")

    # 56 SE: unconditional with artifact + circle S
    l = leads.get("56_SE")
    check("56 SE: 1 section, has artifact + circle S",
          l and len(l["sections"]) == 1
          and l["sections"][0].get("has_artifact") is True
          and l["sections"][0].get("circle_letter") == "S")

    # 52 EC: 2 sections — fallback W + circle B, requires_letter W
    l = leads.get("52_EC")
    check("52 EC: 2 sections", l and len(l["sections"]) == 2)
    if l and len(l["sections"]) == 2:
        s0, s1 = l["sections"]
        check("52 EC [0]: requires_letter_absent W + circle B",
              s0["condition"] == {"type": "requires_letter_absent", "letter": "W"}
              and s0.get("circle_letter") == "B")
        check("52 EC [1]: requires_letter W",
              s1["condition"] == {"type": "requires_letter", "letter": "W"})


# ---------- Server flow tests ----------

def has_seg(segs: list[dict], **kwargs) -> bool:
    """Return True if at least one segment matches all kwargs (key=value, dotted-keys allowed)."""
    for s in segs:
        ok = True
        for k, v in kwargs.items():
            cur = s
            for part in k.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None
                    break
            if cur != v:
                ok = False
                break
        if ok:
            return True
    return False


def test_server_basic() -> None:
    section("Server: basic")
    reload_case()

    s = state()
    check("initial: 0 leads followed", s["lead_count"] == 0)
    check("initial: no letters circled",
          all(not v for v in s["circled_letters"].values()))

    r = resolve("99 NW")
    check("unknown lead: found=false", r.get("found") is False)

    r = resolve("23 SE")
    check("23 SE: found", r.get("found") is True)
    check("23 SE: has dealer meta", has_seg(r["segments"], voice="dealer", type="meta"))
    check("23 SE: has lead_text", has_seg(r["segments"], type="lead_text"))

    s = state()
    check("after 23 SE: 1 lead followed", s["lead_count"] == 1)


def test_letter_earning() -> None:
    section("Server: visit 56 SE earns S, then 53 SE plays gated content positively")
    reload_case()

    r = resolve("56 SE")
    check("56 SE: emits circle S",
          has_seg(r["segments"], type="circle_letter", letter="S"))
    s = state()
    check("after 56 SE: S auto-circled", s["circled_letters"].get("S") is True)

    r = resolve("53 SE")
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    check("53 SE: has conditional_check", cc is not None)
    if cc:
        check("53 SE: positive 'Because you have S circled' phrasing",
              "Because you have S circled" in cc["text"])
        check("53 SE: confirmation context type=has_letter",
              cc.get("confirmation_context", {}).get("type") == "has_letter")
    check("53 SE: NO fallback_text emitted (S is circled)",
          not has_seg(r["segments"], type="fallback_text"))


def test_letter_check_circles_on_yes() -> None:
    section("Server: clicking Yes on letter_check circles the letter")
    reload_case()
    r = resolve("53 SE")
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    check("53 SE has letter_check ctx", cc and cc["confirmation_context"]["type"] == "letter_check")
    if cc:
        result = confirm(cc["confirmation_context"], True)
        check("confirm yes → action play_section", result["action"] == "play_section")
        check("confirm yes → S circled",
              result["state"]["circled_letters"].get("S") is True)
        check("confirm yes → letters_circled list",
              "S" in (result.get("letters_circled") or []))


def test_letter_check_skip_on_no() -> None:
    section("Server: clicking No on letter_check leaves letter alone")
    reload_case()
    r = resolve("53 SE")
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    if cc:
        result = confirm(cc["confirmation_context"], False)
        check("confirm no → action skip", result["action"] == "skip")
        check("confirm no → S NOT circled",
              result["state"]["circled_letters"].get("S") in (False, None))


def test_42_nw_multi_letter_and() -> None:
    section("Server: 42 NW multi-letter AND")
    reload_case()
    r = resolve("42 NW")
    check("42 NW: unconditional Holmes intro plays",
          any(s["type"] == "lead_text" and "Holmes" in s["text"] for s in r["segments"]))
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    check("42 NW: conditional_check present", cc is not None)
    if cc:
        check("42 NW: prompt mentions both B and S",
              "B and S" in cc["text"])
        check("42 NW: missing letters in ctx are ['B','S']",
              cc.get("confirmation_context", {}).get("letters") == ["B", "S"])

    # Now circle B alone, only S should be reported missing
    reload_case()
    circle("B")
    r = resolve("42 NW")
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    if cc:
        check("42 NW with B alone: missing letters = ['S']",
              cc.get("confirmation_context", {}).get("letters") == ["S"])

    # Now circle B and S — should be positive
    reload_case()
    circle("B")
    circle("S")
    r = resolve("42 NW")
    cc = next((x for x in r["segments"] if x.get("type") == "conditional_check"), None)
    if cc:
        check("42 NW with B+S: 'all circled' phrasing",
              "all circled" in cc["text"])


def test_27_nw_v_gated_choice() -> None:
    section("Server: 27 NW V-gated choice")

    # Without V — choice section is hidden, redirect to 63 NW present
    reload_case()
    r = resolve("27 NW")
    check("27 NW no-V: NO choice_prompt",
          not has_seg(r["segments"], type="choice_prompt"))
    rp = next((s for s in r["segments"] if s.get("type") == "redirect_prompt"), None)
    check("27 NW no-V: redirect to 63 NW (free)",
          rp and rp.get("confirmation_context", {}).get("target") == "63 NW"
          and rp.get("confirmation_context", {}).get("free") is True)

    # With V — choice + artifact + circle C should appear
    reload_case()
    circle("V")
    r = resolve("27 NW")
    check("27 NW with V: has choice_prompt",
          has_seg(r["segments"], type="choice_prompt"))
    check("27 NW with V: has artifact_intro",
          has_seg(r["segments"], type="artifact_intro"))
    check("27 NW with V: circle C present",
          has_seg(r["segments"], type="circle_letter", letter="C"))
    check("27 NW with V: NO redirect to 63 NW (V-absent skipped)",
          not has_seg(r["segments"], type="redirect_prompt"))


def test_5_wc_or_subsections() -> None:
    section("Server: 5 WC OR sub-sections")

    # No letters: fallback + 2 conditional checks
    reload_case()
    r = resolve("5 WC")
    check("5 WC neither: 1 fallback_text",
          sum(1 for s in r["segments"] if s.get("type") == "fallback_text") == 1)
    check("5 WC neither: 2 conditional_checks",
          sum(1 for s in r["segments"] if s.get("type") == "conditional_check") == 2)

    # B circled: fallback should be skipped
    reload_case()
    circle("B")
    r = resolve("5 WC")
    check("5 WC with B: NO fallback (B circled, condition not all-absent)",
          not has_seg(r["segments"], type="fallback_text"))
    cc_segs = [s for s in r["segments"] if s.get("type") == "conditional_check"]
    check("5 WC with B: 2 conditional_checks (B positive + C negative)",
          len(cc_segs) == 2)
    if cc_segs:
        check("5 WC with B: first check positive ('Because you have B circled')",
              any("Because you have B circled" in s["text"] for s in cc_segs))


def test_artifact_dedup() -> None:
    section("Server: artifact dedup (5 SW Pearl)")
    reload_case()
    circle("N")
    r = resolve("5 SW")
    pearl_segs = [s for s in r["segments"] if "Arabelli Pearl" in s.get("text", "")]
    check("5 SW: Pearl text appears exactly once (dedup)",
          len(pearl_segs) == 1, detail=f"got {len(pearl_segs)}")
    check("5 SW: NO artifact_intro (dedup'd)",
          not has_seg(r["segments"], type="artifact_intro"))


def test_artifact_real_kept() -> None:
    section("Server: real artifact kept (56 SE patrol schedule)")
    reload_case()
    r = resolve("56 SE")
    check("56 SE: has artifact_intro", has_seg(r["segments"], type="artifact_intro"))
    check("56 SE: has artifact_text", has_seg(r["segments"], type="artifact_text"))
    art_segs = [s for s in r["segments"] if s.get("type") == "artifact_text"]
    check("56 SE: artifact text contains 'patrol schedule'",
          any("patrol schedule" in s["text"] for s in art_segs))


def test_directed_only() -> None:
    section("Server: 63 NW directed_only")

    # Direct visit: dealer meta says "nothing of interest"
    reload_case()
    r = resolve("63 NW")
    check("63 NW direct: dealer says 'nothing of interest'",
          any("nothing of interest" in s.get("text", "") for s in r["segments"]))
    check("63 NW direct: no circle V emitted",
          not has_seg(r["segments"], type="circle_letter", letter="V"))

    # Redirected: full content + circle V
    reload_case()
    r = resolve("63 NW", is_redirect=True)
    check("63 NW redirected: lead_text plays",
          any(s["type"] == "lead_text" and "boarding house" in s["text"] for s in r["segments"]))
    check("63 NW redirected: circle V emitted",
          has_seg(r["segments"], type="circle_letter", letter="V"))


def test_revisit() -> None:
    section("Server: revisiting a lead")
    reload_case()
    resolve("23 SE")
    s1 = state()
    r2 = resolve("23 SE")
    check("revisit: dealer announces 'been here before'",
          any("been to 23 SE before" in s.get("text", "") for s in r2["segments"]))
    s2 = state()
    check("revisit: lead_count unchanged (still 1)",
          s2["lead_count"] == s1["lead_count"])


def test_random_walk(seed: int = 42, ops: int = 80) -> None:
    """Non-deterministic robustness: random walk through the API.
    Verifies no exceptions, state stays consistent, every resolved lead returns valid segments."""
    section(f"Random walk: {ops} operations (seed={seed})")
    reload_case()
    rng = random.Random(seed)
    case = json.load(open(CASE_FILE))
    lead_keys = list(case["leads"].keys())
    letters = case["letters_used"]

    errors: list[str] = []
    resolves = 0
    confirms = 0
    toggles = 0

    for i in range(ops):
        action = rng.choices(
            ["resolve", "toggle", "circle"],
            weights=[5, 2, 1],
        )[0]
        try:
            if action == "resolve":
                key = rng.choice(lead_keys)
                num, area = key.split("_")
                r = resolve(f"{num} {area}")
                resolves += 1
                if not r.get("found"):
                    errors.append(f"step {i}: {key} not found")
                    continue
                # Random Yes/No on every confirmation segment
                for seg in r.get("segments", []):
                    if seg.get("requires_confirmation"):
                        confirm(seg["confirmation_context"], rng.choice([True, False]))
                        confirms += 1
            elif action == "toggle":
                toggle(rng.choice(letters))
                toggles += 1
            else:
                circle(rng.choice(letters))
                toggles += 1
        except Exception as e:
            errors.append(f"step {i}: {action} threw {type(e).__name__}: {e}")

    check(f"random walk: completed without errors ({resolves} resolves, {confirms} confirms, {toggles} letter ops)",
          not errors, detail=("; ".join(errors[:3]) if errors else ""))

    # State sanity post-walk
    s = state()
    check("post-walk: state still queryable", isinstance(s, dict))
    check("post-walk: leads_followed all have valid location codes",
          all(re.match(r"^\d+\s+[A-Z]+$", l["location"]) for l in s["leads_followed"]))


def test_property_every_lead_resolves() -> None:
    """For every lead, at every reasonable game state, resolve-lead never throws and always returns segments."""
    section("Property: every lead resolves under varied states")
    case = json.load(open(CASE_FILE))
    lead_keys = list(case["leads"].keys())
    letters = case["letters_used"]

    rng = random.Random(7)
    failures = []
    for key in lead_keys:
        num, area = key.split("_")
        for trial in range(3):
            reload_case()
            # Random subset of letters circled
            n_circle = rng.randint(0, len(letters))
            for l in rng.sample(letters, n_circle):
                circle(l)
            try:
                r = resolve(f"{num} {area}", is_redirect=rng.choice([True, False]))
                if not r.get("found"):
                    failures.append(f"{key} trial {trial}: not found")
                    continue
                if not r.get("segments"):
                    failures.append(f"{key} trial {trial}: empty segments")
                    continue
                for seg in r["segments"]:
                    if not seg.get("text", "").strip():
                        failures.append(f"{key} trial {trial}: empty segment text ({seg.get('type')})")
            except Exception as e:
                failures.append(f"{key} trial {trial}: {type(e).__name__}: {e}")

    check(f"all 34 leads resolve cleanly across varied states ({len(lead_keys)*3} trials)",
          not failures,
          detail=("; ".join(failures[:5]) if failures else ""))


def test_property_circle_then_visit() -> None:
    """For every lead with a requires_letter section, circling those letters and re-visiting
    must produce a 'Because you have X circled' positive prompt (not the negative 'I see X is not circled')."""
    section("Property: circle required letter → positive prompt on visit")
    case = json.load(open(CASE_FILE))
    failures = []
    for key, lead in case["leads"].items():
        for s in lead["sections"]:
            cond = s.get("condition")
            if not isinstance(cond, dict):
                continue
            if cond.get("type") != "requires_letter":
                continue
            letters = []
            if cond.get("letter"):
                letters = [cond["letter"]]
            elif cond.get("letters"):
                letters = list(cond["letters"])
            if not letters:
                continue

            reload_case()
            for l in letters:
                circle(l)
            num, area = key.split("_")
            r = resolve(f"{num} {area}")
            ccs = [seg for seg in r["segments"] if seg.get("type") == "conditional_check"]
            for cc in ccs:
                ctx = cc.get("confirmation_context", {})
                # Skip checks for OTHER letter conditions (e.g., 13 SW with letter S, 5 WC with C)
                cc_letters = ctx.get("letters") or ([ctx.get("letter")] if ctx.get("letter") else [])
                if set(cc_letters) != set(letters):
                    continue
                if "Because you have" not in cc["text"]:
                    failures.append(f"{lead['location_code']} letters={letters}: prompt did not say 'Because you have' — got: {cc['text'][:100]}")
    check("all requires_letter sections produce positive prompt when letter is circled",
          not failures,
          detail=("; ".join(failures[:5]) if failures else ""))


# ---------- Main ----------

def main() -> int:
    try:
        client.get("/").raise_for_status()
    except Exception as e:
        print(f"ERROR: server not reachable at {BASE} ({e})", file=sys.stderr)
        print("Start it first: .venv/bin/uvicorn server:app --port 8765", file=sys.stderr)
        return 2

    manual, case = test_files_load()
    test_intro_preserved(manual, case)
    test_lead_count(manual, case)
    test_word_coverage(manual, case)
    test_artifacts_preserved(manual, case)
    test_letters_used_consistent(manual, case)
    test_no_empty_sections(case)
    test_specific_leads_structure(case)

    test_server_basic()
    test_letter_earning()
    test_letter_check_circles_on_yes()
    test_letter_check_skip_on_no()
    test_42_nw_multi_letter_and()
    test_27_nw_v_gated_choice()
    test_5_wc_or_subsections()
    test_artifact_dedup()
    test_artifact_real_kept()
    test_directed_only()
    test_revisit()
    test_random_walk()
    test_property_every_lead_resolves()
    test_property_circle_then_visit()

    section("SUMMARY")
    print(f"  PASS: {results['pass']}")
    print(f"  FAIL: {results['fail']}")
    if results["fails"]:
        print("\n  Failures:")
        for f in results["fails"]:
            print(f"    - {f}")
    return 0 if results["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
