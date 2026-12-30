#!/usr/bin/env python3
"""
MindToNebula — Phase 4: AI Scriptwriting, Ground-Truth Fact Verification & QA Engine
--------------------------------------------------------------------------------------
Generates original 45-60s natural American English science Shorts scripts from
Phase 3 verified topics, audits every factual claim against the retrieved
primary scientific abstract, enforces the mandatory 3-5s topic-linked CTA,
scores quality (0-100), and logs real Gemini token/request usage locally.

Usage:
  python3 src/phase4_script_engine.py --limit 2
  python3 src/phase4_script_engine.py --slug how-your-brain-separates-accuracy-from-confidence
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
RULES_PATH = ROOT_DIR / "config" / "script_rules.json"
LEDGER_PATH = ROOT_DIR / "data" / "topics_ledger.json"
QUEUE_PATH = ROOT_DIR / "data" / "scripts_queue.json"
REJECTED_PATH = ROOT_DIR / "data" / "rejected_scripts.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"

USER_AGENT = "MindToNebulaScriptEngine/1.0 (mailto:mindtonebulamedia@gmail.com)"
HTTP_TIMEOUT = 30


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def estimate_duration_seconds(word_count: int, wpm: int = 155) -> float:
    return round((word_count / max(wpm, 1)) * 60.0, 1)


def log_quota_event(
    quota_log: dict[str, Any],
    model_name: str,
    step_name: str,
    response: Any,
) -> None:
    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
    total_tokens = getattr(usage, "total_token_count", None) if usage else None

    quota_log["events"].append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase4_script_engine",
            "step": step_name,
            "model": model_name,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
    )


def call_gemini_json(
    system_instruction: str,
    prompt: str,
    model_name: str,
    quota_log: dict[str, Any],
    step_name: str,
) -> tuple[dict[str, Any], str]:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in pipeline/.env")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=45_000),
    )
    env_fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    defaults = env_fallbacks or ["gemini-helium", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    models_to_try = list(dict.fromkeys([model_name, *defaults]))
    unavailable_models: set[str] = set()

    last_error: Exception | None = None
    for round_idx, round_delay in enumerate((0, 15, 30), start=1):
        if round_delay:
            print(f"  ~ All Gemini models busy; waiting {round_delay}s before retry round {round_idx}/3...")
            time.sleep(round_delay)
        for active_model in models_to_try:
            if active_model in unavailable_models:
                continue
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                    ),
                )
                log_quota_event(quota_log, active_model, step_name, response)
                parsed = json.loads((response.text or "{}").strip())
                return parsed, active_model
            except APIError as exc:
                last_error = exc
                status = getattr(exc, "code", None)
                if status == 404:
                    unavailable_models.add(active_model)
                    print(f"  ~ Model '{active_model}' unavailable (404); skipping.")
                    continue
                if status in (429, 500, 503, 504):
                    print(f"  ~ Gemini busy ({active_model}, {status}); trying next free-tier model...")
                    continue
                raise
            except (json.JSONDecodeError, OSError, TimeoutError, Exception) as exc:
                # Retry transient httpx2/httpcore2 transport resets (e.g. RemoteProtocolError)
                if isinstance(exc, APIError):
                    raise
                last_error = exc
                continue

    # Cross-provider $0 safety net: only invoked if ALL Gemini models fail all 3 rounds
    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_account and cf_token:
        try:
            print("  ~ All Gemini models busy; trying Cloudflare Llama-3.3-70B backup...")
            cf_model = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/{cf_model}"
            cf_resp = requests.post(
                cf_url,
                headers={"Authorization": f"Bearer {cf_token}", "Content-Type": "application/json"},
                json={
                    "messages": [
                        {"role": "system", "content": system_instruction + "\nRespond with valid JSON ONLY (no markdown fences)."},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "stream": False,
                },
                timeout=60,
            )
            if cf_resp.ok:
                raw_result = (cf_resp.json().get("result") or {}).get("response")
                if isinstance(raw_result, dict):
                    parsed_cf = raw_result
                else:
                    clean_txt = str(raw_result or "").strip()
                    clean_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean_txt, flags=re.IGNORECASE).strip()
                    parsed_cf = json.loads(clean_txt)
                if isinstance(parsed_cf, dict):
                    log_quota_event(quota_log, cf_model, step_name, None)
                    print(f"  + Cloudflare backup succeeded ({cf_model})!")
                    return parsed_cf, cf_model
            else:
                print(f"  ~ Cloudflare backup failed ({cf_resp.status_code}).")
        except Exception as cf_exc:
            print(f"  ~ Cloudflare backup error: {cf_exc}")

    raise RuntimeError(f"All free-tier Gemini models unavailable: {last_error}")


# ---------------------------------------------------------------------------
# Ground-Truth Primary Source Re-Fetcher (prevents abstract drift)
# ---------------------------------------------------------------------------

def fetch_ground_truth_source_text(topic: dict[str, Any]) -> str:
    """Re-fetch full abstract/summary from PubMed or Crossref when available."""
    source_id = topic.get("source_id", "")
    fallback_text = topic.get("central_concept", "")

    try:
        if source_id.startswith("PMID:"):
            pmid = source_id.split("PMID:", 1)[1].strip()
            resp = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": pmid, "retmode": "xml"},
                headers={"User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            parts = []
            for ab in root.findall(".//Article/Abstract/AbstractText"):
                chunk = "".join(ab.itertext()).strip()
                if chunk:
                    label = ab.attrib.get("Label")
                    parts.append(f"{label}: {chunk}" if label else chunk)
            abstract = " ".join(parts).strip()
            if len(abstract) >= 100:
                return abstract[:2500]

        elif source_id.startswith("DOI:"):
            doi = source_id.split("DOI:", 1)[1].strip()
            resp = requests.get(
                f"https://api.crossref.org/works/{doi}",
                headers={"User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT,
            )
            if resp.ok:
                msg = resp.json().get("message", {})
                raw_abs = msg.get("abstract", "")
                clean_abs = re.sub(r"<[^>]+>", " ", raw_abs)
                clean_abs = re.sub(r"\s+", " ", clean_abs).strip()
                if len(clean_abs) >= 100:
                    return clean_abs[:2500]
    except Exception as exc:
        print(f"  ! Ground-truth re-fetch fallback ({source_id}): {exc}")

    return fallback_text


# ---------------------------------------------------------------------------
# Prompts: Pass 1 (Scriptwriter) & Pass 2 (Fact Verifier + QA Rubric)
# ---------------------------------------------------------------------------

SCRIPTWRITER_SYSTEM = """
You are the Senior Science Script Director for MindToNebula, a science education media brand for USA, UK, Canada, and Australia.
Brand Promise: "Every Short reveals something extraordinary about the world, your body, or your mind — explained through real science."

WRITING RULES:
1. Natural, punchy, conversational American English (zero academic stiffness, short rhythmic sentences).
2. Duration: 46-54 seconds spoken narration = strictly 118-136 words total across hook + setup + mechanism + payoff + cta_narration.
3. Structure (Retention-Engineered):
   - Hook (0-2.5s, strictly <=10 words): Instant visceral stake, contradiction, or hidden threat inside "YOUR" body/brain/world.
     PROVEN WINNING EXAMPLES (adapt pattern, never copy verbatim):
     • "Your own gut cells can turn against your brain."
     • "Every night, your heart talks to your sleep switch."
     • "One hidden stress switch rewires how you feel danger."
     NEVER start with "Did you know", "Have you ever", "Scientists found", "A new study", or "In this video".
   - Open Loop / Stakes (2.5-10s): Immediately raise the curiosity gap — show why this matters to the viewer right now. Do NOT mention journal names or study citations in the first 12 seconds!
   - Re-hook (~16-22s): Include one short twist line ("Here's the part nobody expects..." / "And that's when everything flips...") to stop mid-video drop-off.
   - Central Mechanism (12-40s): Teach ONE crystal-clear biological or physical mechanism, dropping the real institution/journal naturally around seconds 22-35.
   - Payoff (40-48s): Memorable one-sentence takeaway connecting straight back to the viewer.
   - Mandatory CTA (48-53s, 3-5 seconds): Short, natural, topic-linked closing line referencing MindToNebula.
4. Accuracy & Safety:
   - ONLY state scientific facts explicitly supported by the provided verified source context.
   - NEVER fabricate statistics, percentages, sample sizes, or study years not present in the source.
   - NEVER provide medical diagnosis, treatment, or cure advice.
5. Output ONLY valid JSON.
""".strip()

AUDITOR_SYSTEM = """
You are the Independent Fact Verifier & Retention Gatekeeper for MindToNebula.
Your job is to REJECT any script that:
- fabricates facts, extrapolates unsupported statistics, or gives medical advice;
- opens with a slow, textbook, or generic hook (score hook_strength < 16/20 if it fails to create instant personal curiosity in <=10 words, or drops journal jargon in the first 12 seconds);
- drags past 145 words or lacks a mid-video twist/re-hook;
- misses a natural topic-linked 3-5s CTA.
Be strict and objective. Output ONLY valid JSON.
""".strip()
AUDITOR_SYSTEM = """
You are the Independent Fact Verifier & Editorial QA Gatekeeper for MindToNebula.
Your job is to REJECT any script that fabricates facts, extrapolates unsupported statistics, gives medical advice, sounds generic/robotic, misses timing bounds, or lacks a natural topic-linked 3-5s CTA.
Be strict and objective. Output ONLY valid JSON.
""".strip()


def generate_script_draft(
    topic: dict[str, Any],
    ground_truth_text: str,
    rules: dict[str, Any],
    recent_ctas: list[str],
    model_name: str,
    quota_log: dict[str, Any],
    revision_feedback: str | None = None,
) -> tuple[dict[str, Any], str]:
    recent_cta_block = "\n".join(f"- {c}" for c in recent_ctas[-3:]) or "- (none yet)"
    cta_examples = "\n".join(f"- {c}" for c in rules["mandatory_cta_templates"])
    revision_note = (
        f"\nREVISION FEEDBACK TO FIX STRICTLY:\n{revision_feedback}\n"
        if revision_feedback
        else ""
    )

    prompt = f"""
Write a complete, original 45-60 second MindToNebula YouTube Short script.

TOPIC BRIEF:
- Pillar: {topic['pillar_id']}
- Working Title: {topic['title_working']}
- Initial Hook Idea: {topic.get('hook_1_to_3_sec', '')}
- Visual Metaphor Idea: {topic.get('visual_metaphor', '')}
- CTA Angle Idea: {topic.get('cta_angle', '')}

VERIFIED SCIENTIFIC SOURCE (ONLY USE FACTS SUPPORTED HERE):
- Source ID: {topic['source_id']}
- Institution / Journal: {topic['source_institution']}
- Source URL: {topic['source_url']}
- Central Concept: {topic.get('central_concept', '')}
- Primary Abstract / Evidence Text:
{ground_truth_text}

CTA VARIETY CONSTRAINT (Do NOT repeat these recent CTAs verbatim):
{recent_cta_block}

CTA Inspiration Styles (adapt naturally to THIS specific topic):
{cta_examples}
{revision_note}
Return JSON with these EXACT keys:
- "youtube_title": string (<= 58 chars, curiosity-driven, truthful, no clickbait)
- "hook_1_to_3_sec": string (strictly <= 10 words, visceral personal stake using "your"/"you" when natural, NO journal name)
- "setup_paradox": string
- "mechanism_core": string (include 1 short mid-video twist/re-hook around second 16-22; drop journal citation around second 22-35)
- "payoff": string
- "cta_narration": string (3-5 seconds spoken, naturally tied to this topic + MindToNebula)
- "cta_visual_cue": string (e.g., animated MindToNebula end-badge + topic question overlay)
- "full_narration": string (exact concatenation of hook + setup + mechanism + payoff + cta_narration, strictly 118-136 words)
- "visual_beats": array of 5 to 6 objects, each with:
  - "beat_index": integer
  - "start_sec": number
  - "end_sec": number
  - "narration_segment": string
  - "caption_text": string (short punchy mobile caption chunks, 3-6 words)
  - "visual_prompt": string (9:16 vertical visual description matching MindToNebula #0A0F1E / #38BDF8 / #F59E0B editorial style)
  - "citation_badge": string (e.g., "Source: {topic['source_institution']}")
- "youtube_description": string (2-sentence summary + clear source citation with URL + MindToNebula subscribe line + 4-5 relevant hashtags)
- "youtube_tags": array of 8 to 12 concise tags
- "requires_altered_ai_disclosure": boolean (false for stylized motion graphics/diagrams; true ONLY if photorealistic synthetic real-world scenes/people are depicted)
""".strip()

    return call_gemini_json(
        SCRIPTWRITER_SYSTEM,
        prompt,
        model_name=model_name,
        quota_log=quota_log,
        step_name="scriptwriter_revision" if revision_feedback else "scriptwriter_draft",
    )


def run_deterministic_checks(
    draft: dict[str, Any],
    topic: dict[str, Any],
    rules: dict[str, Any],
    recent_ctas: list[str],
) -> tuple[bool, list[str], dict[str, Any]]:
    failures: list[str] = []
    full_text = (draft.get("full_narration") or "").strip()
    lowered = full_text.lower()

    wc = count_words(full_text)
    est_sec = estimate_duration_seconds(wc, rules["duration_target_sec"]["speaking_wpm"])
    min_wc = rules["word_count_bounds"]["min"]
    max_wc = rules["word_count_bounds"]["max"]

    if wc < min_wc or wc > max_wc:
        failures.append(f"Word count {wc} outside required [{min_wc}, {max_wc}] (~45-60s) range.")

    for banned in rules["banned_openers_and_phrases"]:
        if banned in lowered:
            failures.append(f"Contains banned phrase: '{banned}'.")

    cta_text = (draft.get("cta_narration") or "").strip()
    cta_visual = (draft.get("cta_visual_cue") or "").strip()
    if len(cta_text) < 15:
        failures.append("Mandatory CTA narration is missing or too short.")
    if len(cta_visual) < 8:
        failures.append("Mandatory CTA visual cue is missing.")
    if cta_text and cta_text.lower() not in lowered:
        failures.append("full_narration does not include cta_narration at the end.")
    if cta_text and cta_text in recent_ctas[-2:]:
        failures.append("CTA duplicates one of the last 2 Shorts verbatim; must vary naturally.")

    desc = (draft.get("youtube_description") or "")
    if topic["source_url"] not in desc:
        failures.append("youtube_description is missing the exact primary source_url.")

    beats = draft.get("visual_beats") or []
    if len(beats) < 5:
        failures.append(f"Expected >=5 visual_beats for 45-60s pacing, got {len(beats)}.")

    metrics = {"word_count": wc, "estimated_duration_sec": est_sec}
    return len(failures) == 0, failures, metrics


def audit_script_with_gemini(
    draft: dict[str, Any],
    topic: dict[str, Any],
    ground_truth_text: str,
    model_name: str,
    quota_log: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    prompt = f"""
Audit this MindToNebula Short script strictly against the verified scientific source.

VERIFIED SOURCE CONTEXT:
- Title: {topic['title_working']}
- Source ID: {topic['source_id']}
- Institution: {topic['source_institution']}
- Ground Truth Text:
{ground_truth_text}

DRAFT SCRIPT TO AUDIT:
- Title: {draft.get('youtube_title')}
- Full Narration: {draft.get('full_narration')}
- CTA Narration: {draft.get('cta_narration')}
- CTA Visual Cue: {draft.get('cta_visual_cue')}
- YouTube Description: {draft.get('youtube_description')}

Return JSON with these EXACT keys:
- "factual_hallucination_detected": boolean (true if any number, statistic, or claim is invented or contradicts the source)
- "unsupported_claims": array of strings (empty if none)
- "medical_advice_detected": boolean (true if it prescribes, diagnoses, or promises health cures)
- "cta_present_and_relevant": boolean (true ONLY if the final CTA flows naturally from the topic and isn't spammy)
- "scores": object with integer keys (0-20 each):
  - "hook_strength": integer
  - "scientific_accuracy": integer
  - "storytelling_clarity": integer
  - "pacing_and_visual_fit": integer
  - "cta_quality": integer
- "total_score": integer (sum 0-100)
- "revision_instructions": string (actionable feedback if score < 80 or any check failed; empty if strong pass)
""".strip()

    return call_gemini_json(
        AUDITOR_SYSTEM,
        prompt,
        model_name=model_name,
        quota_log=quota_log,
        step_name="fact_and_qa_audit",
    )


def run_phase4(limit: int, target_slug: str | None, model_name: str) -> int:
    load_dotenv(ROOT_DIR / ".env")
    rules = load_json(RULES_PATH)
    ledger = load_json(LEDGER_PATH)
    queue = load_json(QUEUE_PATH)
    rejected_log = load_json(REJECTED_PATH)
    quota_log = load_json(QUOTA_LOG_PATH)

    queued_slugs = {s["topic_slug"] for s in queue["scripts"]}
    recent_ctas = [s.get("cta_narration", "") for s in queue["scripts"][-5:]]

    candidates = [
        t for t in ledger["topics"]
        if t.get("status") == "approved_for_scripting" and t.get("topic_slug") not in queued_slugs
    ]
    if target_slug:
        candidates = [t for t in candidates if t.get("topic_slug") == target_slug]

    if not candidates:
        print("No 'approved_for_scripting' topics ready in topics_ledger.json.")
        print("Run Phase 3 with Gemini enabled first: python src\\phase3_topic_researcher.py --limit 4")
        return 0

    selected_topics = candidates[:limit]
    min_score = rules["quality_gate"]["min_passing_score"]
    min_hook_score = int(rules["quality_gate"].get("min_hook_score", 16))
    max_revisions = rules["quality_gate"]["max_revisions"]

    approved_count = 0
    for idx, topic in enumerate(selected_topics, start=1):
        slug = topic["topic_slug"]
        print(f"\n[{idx}/{len(selected_topics)}] Scripting & Verifying: {topic['title_working']} ({topic['source_id']})")
        ground_truth = fetch_ground_truth_source_text(topic)

        revision_feedback: str | None = None
        passed = False
        final_draft: dict[str, Any] = {}
        final_audit: dict[str, Any] = {}
        final_metrics: dict[str, Any] = {}
        last_det_failures: list[str] = []

        failed_due_to_network = False
        for attempt in range(max_revisions + 1):
            try:
                draft, writer_model = generate_script_draft(
                    topic=topic,
                    ground_truth_text=ground_truth,
                    rules=rules,
                    recent_ctas=recent_ctas,
                    model_name=model_name,
                    quota_log=quota_log,
                    revision_feedback=revision_feedback,
                )
                det_ok, det_failures, metrics = run_deterministic_checks(draft, topic, rules, recent_ctas)
                audit, audit_model = audit_script_with_gemini(
                    draft=draft,
                    topic=topic,
                    ground_truth_text=ground_truth,
                    model_name=model_name,
                    quota_log=quota_log,
                )
            except Exception as exc:
                print(f"  ! Network/Gemini error for '{slug}' (kept as approved_for_scripting to retry): {exc}")
                failed_due_to_network = True
                break

            score = int(audit.get("total_score", 0))
            hook_score = int((audit.get("scores") or {}).get("hook_strength", 0))
            no_hallucination = not audit.get("factual_hallucination_detected", True)
            no_medical = not audit.get("medical_advice_detected", True)
            cta_ok = bool(audit.get("cta_present_and_relevant", False))
            hook_ok = hook_score >= min_hook_score

            print(
                f"  - Attempt {attempt + 1}: words={metrics['word_count']} (~{metrics['estimated_duration_sec']}s), "
                f"QA score={score}/100, hook={hook_score}/20, det_ok={det_ok}, grounded={no_hallucination}, cta_ok={cta_ok}"
            )

            final_draft = draft
            final_audit = audit
            final_metrics = metrics
            last_det_failures = det_failures

            if det_ok and no_hallucination and no_medical and cta_ok and hook_ok and score >= min_score:
                passed = True
                break

            feedback_parts = list(det_failures)
            if not hook_ok:
                feedback_parts.append(
                    f"Hook too weak ({hook_score}/20; need >={min_hook_score}/20). Rewrite hook_1_to_3_sec in <=10 punchy words with direct 'your/you' stakes and ZERO journal jargon in the first 12 seconds."
                )
            if audit.get("unsupported_claims"):
                feedback_parts.append("Remove unsupported claims: " + "; ".join(audit["unsupported_claims"]))
            if audit.get("revision_instructions"):
                feedback_parts.append(audit["revision_instructions"])
            revision_feedback = "\n".join(feedback_parts) or "Tighten accuracy, hook (<=10 words), word count (118-136 words), and topic-linked CTA."

        if failed_due_to_network:
            save_json(QUOTA_LOG_PATH, quota_log)
            continue

        now_iso = datetime.now(timezone.utc).isoformat()
        if passed:
            record = {
                "topic_slug": slug,
                "pillar_id": topic["pillar_id"],
                "source_id": topic["source_id"],
                "source_url": topic["source_url"],
                "source_institution": topic["source_institution"],
                "youtube_title": final_draft["youtube_title"],
                "hook_1_to_3_sec": final_draft["hook_1_to_3_sec"],
                "setup_paradox": final_draft["setup_paradox"],
                "mechanism_core": final_draft["mechanism_core"],
                "payoff": final_draft["payoff"],
                "cta_narration": final_draft["cta_narration"],
                "cta_visual_cue": final_draft["cta_visual_cue"],
                "full_narration": final_draft["full_narration"],
                "visual_beats": final_draft["visual_beats"],
                "youtube_description": final_draft["youtube_description"],
                "youtube_tags": final_draft["youtube_tags"],
                "requires_altered_ai_disclosure": bool(final_draft.get("requires_altered_ai_disclosure", False)),
                "qa_metrics": {
                    **final_metrics,
                    "qa_score": final_audit["total_score"],
                    "scores_breakdown": final_audit.get("scores", {}),
                    "cta_verified": True,
                    "fact_verified": True,
                },
                "status": "ready_for_video_production",
                "created_at": now_iso,
            }
            queue["scripts"].append(record)
            recent_ctas.append(record["cta_narration"])
            topic["status"] = "script_approved"
            approved_count += 1
            print(f"  + APPROVED ({record['qa_metrics']['qa_score']}/100): {record['youtube_title']}")
        else:
            rejected_log["rejected"].append(
                {
                    "topic_slug": slug,
                    "source_id": topic["source_id"],
                    "deterministic_failures": last_det_failures,
                    "audit_result": final_audit,
                    "metrics": final_metrics,
                    "rejected_at": now_iso,
                }
            )
            topic["status"] = "rejected_in_qa"
            print(f"  x REJECTED after revision. Logged to data/rejected_scripts.json")

        # Save incrementally after every topic so approved scripts are never lost
        save_json(LEDGER_PATH, ledger)
        save_json(QUEUE_PATH, queue)
        save_json(REJECTED_PATH, rejected_log)
        save_json(QUOTA_LOG_PATH, quota_log)

    print(f"\nCompleted Phase 4 run. Approved {approved_count}/{len(selected_topics)} script(s) for Phase 5.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 4 Script & Fact Verification Engine")
    parser.add_argument("--limit", type=int, default=2, help="Number of approved topics to script")
    parser.add_argument("--slug", type=str, default=None, help="Optional specific topic_slug to script")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        help="Free-tier Gemini model (default: gemini-4-hydrogen)",
    )
    args = parser.parse_args()
    return run_phase4(limit=args.limit, target_slug=args.slug, model_name=args.model)


if __name__ == "__main__":
    sys.exit(main())
