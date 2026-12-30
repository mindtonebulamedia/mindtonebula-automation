#!/usr/bin/env python3
"""
MindToNebula — Phase 3: Science Research, Source Verification & Duplicate Detection Engine
-----------------------------------------------------------------------------------------
100% Free-Tier Design:
- NIH PubMed E-utilities (no key needed up to 3 req/s)
- OpenAlex scholarly API (free, no key needed)
- NASA Science RSS feed (free, no key needed)
- Google Gemini API (`gemini-4-hydrogen`, free-tier text model) via `google-genai`

Usage:
  python3 src/phase3_topic_researcher.py --sources-only --limit 4
  python3 src/phase3_topic_researcher.py --limit 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "pillars.json"
LEDGER_PATH = ROOT_DIR / "data" / "topics_ledger.json"
SOURCE_LOG_PATH = ROOT_DIR / "data" / "source_log.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"

USER_AGENT = "MindToNebulaResearchBot/1.0 (mailto:mindtonebulamedia@gmail.com)"
HTTP_TIMEOUT = 30

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "why", "with", "your",
    "study", "research", "new", "human", "science", "brain", "body", "space",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:80]


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def is_approved_domain(url: str, approved_domains: list[str]) -> bool:
    try:
        host = urlparse(url).netloc.lower()
        return any(host == d or host.endswith(f".{d}") for d in approved_domains)
    except Exception:
        return False


def check_duplicate(
    candidate_title: str,
    candidate_concept: str,
    source_id: str,
    existing_topics: list[dict[str, Any]],
    similarity_threshold: float = 0.50,
) -> tuple[bool, str]:
    cand_tokens = normalize_tokens(f"{candidate_title} {candidate_concept}")
    cand_slug = slugify(candidate_title)

    for existing in existing_topics:
        if source_id and existing.get("source_id") == source_id:
            return True, f"Exact source_id match ({source_id})"
        if existing.get("topic_slug") == cand_slug:
            return True, f"Exact slug match ({cand_slug})"
        ex_tokens = set(existing.get("concept_tokens", []))
        sim = jaccard_similarity(cand_tokens, ex_tokens)
        if sim >= similarity_threshold:
            return True, f"High semantic overlap ({sim:.2f}) with '{existing.get('title_working')}'"

    return False, "Unique"


# ---------------------------------------------------------------------------
# Free Reputable Source Harvesters
# ---------------------------------------------------------------------------

def fetch_pubmed_candidates(query: str, max_results: int = 12, retstart: int = 0) -> list[dict[str, Any]]:
    """Fetch peer-reviewed papers with full abstracts via NIH PubMed E-utilities (esearch + efetch XML)."""
    headers = {"User-Agent": USER_AGENT}
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": f"({query}) AND hasabstract[text] AND English[lang] NOT review[pt]",
        "retmax": max_results,
        "retstart": retstart,
        "sort": "relevance",
        "retmode": "json",
    }
    resp = requests.get(esearch_url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    pmids = resp.json().get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return []

    time.sleep(0.4)  # Respect NCBI 3 req/sec free limit
    efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    fetch_resp = requests.get(
        efetch_url,
        params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
        headers=headers,
        timeout=HTTP_TIMEOUT,
    )
    fetch_resp.raise_for_status()

    root = ET.fromstring(fetch_resp.text)
    candidates = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""
        if not pmid:
            continue

        title_el = article.find(".//Article/ArticleTitle")
        title = "".join(title_el.itertext()).strip().rstrip(".") if title_el is not None else ""

        journal_el = article.find(".//Article/Journal/Title")
        journal = journal_el.text.strip() if journal_el is not None and journal_el.text else "Peer-Reviewed Journal"

        year_el = article.find(".//Article/Journal/JournalIssue/PubDate/Year")
        medline_date_el = article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
        pubdate = (
            year_el.text.strip()
            if year_el is not None and year_el.text
            else (medline_date_el.text.strip() if medline_date_el is not None and medline_date_el.text else "")
        )

        abstract_parts = []
        for ab in article.findall(".//Article/Abstract/AbstractText"):
            text_chunk = "".join(ab.itertext()).strip()
            if text_chunk:
                label = ab.attrib.get("Label")
                abstract_parts.append(f"{label}: {text_chunk}" if label else text_chunk)
        abstract_text = " ".join(abstract_parts).strip()
        if not title or len(abstract_text) < 120:
            continue

        candidates.append(
            {
                "source_id": f"PMID:{pmid}",
                "source_type": "NIH PubMed",
                "source_institution": journal,
                "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "publication_date": pubdate,
                "raw_title": title,
                "raw_summary": abstract_text[:1500],
            }
        )
    return candidates


def fetch_crossref_candidates(query: str, max_results: int = 10, offset: int = 0) -> list[dict[str, Any]]:
    """Fallback peer-reviewed harvester using Crossref API (100% free, no key needed)."""
    headers = {"User-Agent": USER_AGENT}
    url = "https://api.crossref.org/works"
    params = {
        "query": query,
        "filter": "from-pub-date:2019-01-01,type:journal-article",
        "rows": max_results,
        "offset": offset,
        "select": "DOI,title,container-title,published,is-referenced-by-count",
    }
    resp = requests.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    items = resp.json().get("message", {}).get("items", [])

    candidates = []
    for item in items:
        doi = (item.get("DOI") or "").strip()
        titles = item.get("title") or []
        title = titles[0].strip() if titles else ""
        if not doi or not title:
            continue
        journals = item.get("container-title") or []
        venue = journals[0] if journals else "Peer-Reviewed Journal"
        date_parts = ((item.get("published") or {}).get("date-parts") or [[""]])[0]
        year = str(date_parts[0]) if date_parts else ""
        cites = item.get("is-referenced-by-count", 0)
        candidates.append(
            {
                "source_id": f"DOI:{doi}",
                "source_type": "Crossref Peer-Reviewed",
                "source_institution": venue,
                "source_url": f"https://doi.org/{doi}",
                "publication_date": year,
                "raw_title": title,
                "raw_summary": f"Published in {venue} ({year}), cited {cites} times.",
            }
        )
    return candidates


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not inv_index:
        return ""
    words_by_pos: dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            words_by_pos[pos] = word
    return " ".join(words_by_pos[i] for i in sorted(words_by_pos))[:1500]


def fetch_openalex_candidates(query: str, max_results: int = 10, page: int = 1) -> list[dict[str, Any]]:
    """Fetch high-citation peer-reviewed research from OpenAlex (compact select projection)."""
    headers = {"User-Agent": USER_AGENT}
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "filter": "has_doi:true,has_abstract:true,is_retracted:false,from_publication_date:2019-01-01",
        "sort": "cited_by_count:desc",
        "per-page": max_results,
        "page": page,
        "select": "id,doi,title,publication_year,cited_by_count,primary_location,abstract_inverted_index",
    }
    resp = requests.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    works = resp.json().get("results", [])

    candidates = []
    for w in works:
        doi = w.get("doi") or ""
        title = (w.get("title") or "").strip()
        if not title or not doi:
            continue
        venue = (
            (w.get("primary_location") or {})
            .get("source", {}) or {}
        ).get("display_name", "Peer-Reviewed Journal")
        year = str(w.get("publication_year") or "")
        cites = w.get("cited_by_count", 0)
        abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
        summary = abstract if len(abstract) >= 100 else f"Published in {venue} ({year}), cited {cites} times."
        candidates.append(
            {
                "source_id": doi.replace("https://doi.org/", "DOI:"),
                "source_type": "OpenAlex Peer-Reviewed",
                "source_institution": venue,
                "source_url": doi,
                "publication_date": year,
                "raw_title": title,
                "raw_summary": summary,
            }
        )
    return candidates


def fetch_nasa_candidates(max_results: int = 5) -> list[dict[str, Any]]:
    """Fetch official NASA Science news releases via RSS with explicit timeout."""
    resp = requests.get(
        "https://science.nasa.gov/feed/",
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)
    candidates = []
    for entry in feed.entries[:max_results]:
        link = entry.get("link", "")
        title = (entry.get("title") or "").strip()
        summary = re.sub(r"<[^>]+>", " ", entry.get("summary", "")).strip()
        summary = re.sub(r"\s+", " ", summary)[:400]
        pub = entry.get("published", "")
        if not link or not title:
            continue
        url_hash = hashlib.sha256(link.encode("utf-8")).hexdigest()[:12]
        candidates.append(
            {
                "source_id": f"NASA:{url_hash}",
                "source_type": "NASA Science",
                "source_institution": "NASA",
                "source_url": link,
                "publication_date": pub,
                "raw_title": title,
                "raw_summary": summary,
            }
        )
    return candidates


# ---------------------------------------------------------------------------
# Gemini Research Distillation & Editorial Filtering
# ---------------------------------------------------------------------------

RESEARCH_SYSTEM_INSTRUCTION = """
You are the Lead Science Content Director for MindToNebula, an educational YouTube Shorts media brand targeting USA, UK, Canada, and Australia in natural American English.

Brand Promise: "Every Short reveals something extraordinary about the world, your body, or your mind — explained through real science."

STRICT RULES:
1. Teach ONE genuinely interesting, scientifically supported concept per Short (45-60 seconds).
2. Avoid generic trivia, "Did you know?" fluff, clickbait, or fabricated statistics.
3. NEVER invent facts, numbers, or claims not supported by the provided scientific source.
4. NEVER give medical diagnosis, cure, or treatment advice. Frame human biology strictly as fascinating scientific mechanisms.
5. Output ONLY valid JSON matching the requested schema.
""".strip()


def distill_with_gemini(
    pillar: dict[str, Any],
    candidate: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to pipeline/.env or use --sources-only.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=45_000),
    )
    prompt = f"""
Evaluate this verified scientific source for a 45-60 second MindToNebula YouTube Short.

Content Pillar: {pillar['name']} ({pillar['id']})
Avoid Patterns: {', '.join(pillar['avoid_patterns'])}

Source Title: {candidate['raw_title']}
Source Institution/Journal: {candidate['source_institution']}
Source ID: {candidate['source_id']}
Source URL: {candidate['source_url']}
Publication Date: {candidate['publication_date']}
Source Summary: {candidate['raw_summary']}

Return JSON with these exact keys:
- "approved": boolean (false if too niche/uninteresting for general curiosity, lacks a clear visual mechanism, or risks medical/misleading claims)
- "rejection_reason": string (empty if approved)
- "title_working": string (sharp curiosity title, max 65 chars)
- "hook_1_to_3_sec": string (pattern-interrupt opening line, no 'Did you know')
- "central_concept": string (1-2 sentences explaining the single scientific mechanism accurately)
- "visual_metaphor": string (how to animate or show this visually in a vertical 9:16 Short)
- "cta_angle": string (natural 3-5 sec topic-linked closing question or CTA for MindToNebula)
- "medical_or_accuracy_risk": "low" | "medium" | "high"
""".strip()

    from google.genai.errors import APIError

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
                        system_instruction=RESEARCH_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                    ),
                )
                try:
                    qlog = load_json(QUOTA_LOG_PATH) if QUOTA_LOG_PATH.exists() else {"schema_version": "1.0", "brand": "MindToNebula", "events": []}
                    usage = getattr(response, "usage_metadata", None)
                    qlog.setdefault("events", []).append({
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "phase": "phase3_topic_researcher",
                        "step": "distill_topic",
                        "model": active_model,
                        "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
                        "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
                        "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
                    })
                    save_json(QUOTA_LOG_PATH, qlog)
                except Exception:
                    pass
                return json.loads((response.text or "{}").strip())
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
            except Exception as exc:
                last_error = exc
                print(f"  ~ Gemini timeout/network error ({active_model}): {exc}; trying next model...", flush=True)
                continue

    raise RuntimeError(f"All free-tier Gemini models temporarily unavailable: {last_error}")


def select_target_pillars(
    config: dict[str, Any],
    count: int,
    existing_topics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Round-robin pillar selection weighted toward 35/30/20/15 distribution across runs."""
    pillars_by_id = {p["id"]: p for p in config["pillars"]}
    weighted_cycle = [
        "brain_psychology",
        "human_body",
        "brain_psychology",
        "space_universe",
        "human_body",
        "strange_science",
        "brain_psychology",
        "human_body",
        "space_universe",
        "brain_psychology",
    ]
    start_offset = len(existing_topics or [])
    return [
        pillars_by_id[weighted_cycle[(start_offset + i) % len(weighted_cycle)]]
        for i in range(count)
    ]


def _safe_openalex_with_crossref_fallback(
    query: str,
    max_results: int,
    page: int = 1,
) -> list[dict[str, Any]]:
    try:
        items = fetch_openalex_candidates(query, max_results=max_results, page=page)
        if items:
            return items
    except Exception as exc:
        print(f"  ! OpenAlex warning ({exc}); falling back to Crossref...")
    try:
        offset = max(0, (page - 1) * max_results)
        return fetch_crossref_candidates(query, max_results=max_results, offset=offset)
    except Exception as exc:
        print(f"  ! Crossref fallback warning: {exc}")
        return []


def gather_candidates_for_pillar(
    pillar: dict[str, Any],
    slot_index: int = 0,
    existing_source_ids: set[str] | None = None,
    max_pool: int = 10,
) -> list[dict[str, Any]]:
    """Rotate across all pillar queries and paginate past already-used source IDs."""
    provider = pillar["source_provider"]
    queries = pillar["search_queries"]
    used_ids = existing_source_ids or set()
    fresh: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _collect(batch: list[dict[str, Any]]) -> None:
        for item in batch:
            sid = item.get("source_id", "")
            if not sid or sid in seen_ids or sid in used_ids:
                continue
            seen_ids.add(sid)
            fresh.append(item)

    if provider == "nasa_and_openalex":
        try:
            _collect(fetch_nasa_candidates(max_results=10))
        except Exception as exc:
            print(f"  ! NASA RSS warning: {exc}")

    for page_idx in range(3):
        for q_offset in range(len(queries)):
            if len(fresh) >= max_pool:
                return fresh[:max_pool]
            query = queries[(slot_index + q_offset) % len(queries)]
            try:
                if provider == "pubmed":
                    batch = fetch_pubmed_candidates(query, max_results=12, retstart=page_idx * 12)
                else:
                    batch = _safe_openalex_with_crossref_fallback(query, max_results=10, page=page_idx + 1)
                _collect(batch)
            except Exception as exc:
                print(f"  ! Source fetch warning ({provider} | '{query[:32]}' | p{page_idx + 1}): {exc}")

    return fresh[:max_pool]


def run_phase3(limit: int, sources_only: bool, model_name: str) -> int:
    load_dotenv(ROOT_DIR / ".env")
    config = load_json(CONFIG_PATH)
    ledger = load_json(LEDGER_PATH)
    source_log = load_json(SOURCE_LOG_PATH)

    approved_domains = config["approved_source_domains"]
    existing_topics = ledger["topics"]
    target_pillars = select_target_pillars(config, limit, existing_topics=existing_topics)

    added_count = 0
    for idx, pillar in enumerate(target_pillars, start=1):
        pillar_history_count = sum(1 for t in existing_topics if t.get("pillar_id") == pillar["id"])
        existing_source_ids = {t.get("source_id", "") for t in existing_topics if t.get("source_id")}
        print(f"\n[{idx}/{limit}] Harvesting pillar: {pillar['name']} (query_offset={pillar_history_count})...")
        try:
            candidates = gather_candidates_for_pillar(
                pillar,
                slot_index=pillar_history_count,
                existing_source_ids=existing_source_ids,
            )
        except Exception as exc:
            print(f"  ! Source fetch error for {pillar['id']}: {exc}")
            continue

        chosen_record = None
        chosen_source = None
        now_iso = datetime.now(timezone.utc).isoformat()

        for cand in candidates:
            if not is_approved_domain(cand["source_url"], approved_domains):
                print(f"  - Skipped unapproved domain: {cand['source_url']}")
                continue

            is_dup, reason = check_duplicate(
                cand["raw_title"], cand["raw_summary"], cand["source_id"], existing_topics
            )
            if is_dup:
                print(f"  - Duplicate skipped: {reason}")
                continue

            if sources_only:
                chosen_source = cand
                chosen_record = {
                    "topic_slug": slugify(cand["raw_title"]),
                    "pillar_id": pillar["id"],
                    "title_working": cand["raw_title"][:75],
                    "central_concept": cand["raw_summary"],
                    "hook_1_to_3_sec": "[Pending Gemini distillation]",
                    "cta_angle": "[Pending Gemini distillation]",
                    "source_id": cand["source_id"],
                    "source_url": cand["source_url"],
                    "source_institution": cand["source_institution"],
                    "concept_tokens": sorted(normalize_tokens(f"{cand['raw_title']} {cand['raw_summary']}")),
                    "status": "source_verified_pending_ai",
                    "created_at": now_iso,
                }
                break

            try:
                distilled = distill_with_gemini(pillar, cand, model_name=model_name)
            except Exception as exc:
                print(f"  ! Gemini distillation paused ({cand['source_id']}): {exc}")
                break

            if not distilled.get("approved") or distilled.get("medical_or_accuracy_risk") == "high":
                print(f"  - Rejected by AI gate ({cand['source_id']}): {distilled.get('rejection_reason', 'High risk')}")
                continue

            chosen_source = cand
            chosen_record = {
                "topic_slug": slugify(distilled["title_working"]),
                "pillar_id": pillar["id"],
                "title_working": distilled["title_working"],
                "hook_1_to_3_sec": distilled["hook_1_to_3_sec"],
                "central_concept": distilled["central_concept"],
                "visual_metaphor": distilled["visual_metaphor"],
                "cta_angle": distilled["cta_angle"],
                "source_id": cand["source_id"],
                "source_url": cand["source_url"],
                "source_institution": cand["source_institution"],
                "concept_tokens": sorted(
                    normalize_tokens(f"{distilled['title_working']} {distilled['central_concept']}")
                ),
                "status": "approved_for_scripting",
                "created_at": now_iso,
            }
            break

        if not chosen_record or not chosen_source:
            print(f"  ! No candidate passed all checks for {pillar['id']}.")
            continue

        existing_topics.append(chosen_record)
        source_log["entries"].append(
            {
                "topic_slug": chosen_record["topic_slug"],
                "pillar_id": pillar["id"],
                "source_id": chosen_source["source_id"],
                "source_type": chosen_source["source_type"],
                "source_institution": chosen_source["source_institution"],
                "source_url": chosen_source["source_url"],
                "publication_date": chosen_source["publication_date"],
                "verified_at": now_iso,
            }
        )
        added_count += 1
        print(f"  + Added: {chosen_record['title_working']} [{chosen_source['source_id']}]")

    save_json(LEDGER_PATH, ledger)
    save_json(SOURCE_LOG_PATH, source_log)
    print(f"\nCompleted Phase 3 run. Added {added_count} verified topic(s) to ledger.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 3 Topic Researcher")
    parser.add_argument("--limit", type=int, default=4, help="Number of topics to discover")
    parser.add_argument(
        "--sources-only",
        action="store_true",
        help="Verify free scientific API harvesting and deduplication without calling Gemini API",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        help="Gemini model name (default: gemini-4-hydrogen)",
    )
    args = parser.parse_args()
    return run_phase3(limit=args.limit, sources_only=args.sources_only, model_name=args.model)


if __name__ == "__main__":
    sys.exit(main())
