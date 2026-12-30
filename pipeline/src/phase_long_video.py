#!/usr/bin/env python3
"""
MindToNebula — Sunday 16:9 Hybrid Long Video Engine (8.5–10 min, $0 Free Tier)
-------------------------------------------------------------------------------
End-to-end automated Sunday deep-dive producer & publisher for @MindToNebula:
1. Auto-selects the top winning unused Short from YouTube Analytics API v2
   (+ live YouTube Data API v3 stats for last 48h lag coverage), OR honors
   --manual-topic for one-off overrides.
2. Expands the topic using 3–5 real peer-reviewed PubMed / Crossref papers.
3. Writes a structured 5-chapter documentary script (~1,280–1,480 words).
4. Synthesizes chapter-by-chapter Neural TTS (`edge-tts`) with exact timestamps.
5. Builds a Hybrid 16:9 visual track (~60% Cloudflare FLUX.1-schnell AI art +
   ~40% landscape Pixabay/Pexels/NASA HD stock clips, with Pollinations and
   procedural dark-navy science motion safety nets).
6. Renders fast 1920x1080 24fps segments via native FFmpeg `zoompan` + chapter
   title cards + dark-ambient soundtrack normalized to `-14 LUFS`.
7. Generates a high-CTR 1280x720 custom thumbnail and uploads + schedules on
   @MindToNebula with verified chapters & citations (NO #Shorts tag).

Usage:
  python src/phase_long_video.py
  python src/phase_long_video.py --manual-topic "How Peaceful Gut Cells Turn Against the Brain"
  python src/phase_long_video.py --skip-upload --manual-topic "Gut Brain Axis"
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import edge_tts
import imageio_ffmpeg
import numpy as np
import requests
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont, ImageOps

from phase6_notifier import send_email_alert
from phase6_quota_monitor import evaluate_quota_and_protection
from phase6_youtube_publisher import get_youtube_credentials, verify_mindtonebula_channel

ROOT_DIR = Path(__file__).resolve().parent.parent
STYLE_PATH = ROOT_DIR / "config" / "long_video_style.json"
PUBLISHED_LEDGER_PATH = ROOT_DIR / "data" / "published_ledger.json"
LONG_LEDGER_PATH = ROOT_DIR / "data" / "long_videos_ledger.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"
OUTPUT_ROOT = ROOT_DIR / "output" / "long_videos"

USER_AGENT = "MindToNebulaLongVideo/1.0 (mailto:mindtonebulamedia@gmail.com)"
HTTP_TIMEOUT = 35

BLOCKED_MEDIA_TERMS = (
    "portrait", "ceremony", "award", "conference", "administrator", "director",
    "press", "meeting", "building", "headquarters", "logo", "signature", "flag",
    "coat of arms", "congress", "senate", "suit", "handshake", "speech",
    "lipstick", "makeup", "cosmetics", "beauty", "fashion", "wedding", "dance",
    "skull", "poison", "skeleton", "halloween", "cartoon", "diagram",
    "infographic", "chart", "graph", "text", "subscribe", "intro", "outro",
    "template", "mockup", "green screen", "watermark",
)


# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def slugify(text: str, max_len: int = 58) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].rstrip("-")) or f"sunday-deep-dive-{int(time.time())}"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def fmt_chapter_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    if hh > 0:
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


def fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def is_clean_title(text: str) -> bool:
    low = (text or "").lower()
    return not any(term in low for term in BLOCKED_MEDIA_TERMS)


def log_quota(step_name: str, model: str, response: Any = None, details: str = "") -> None:
    try:
        qlog = load_json(QUOTA_LOG_PATH, {"schema_version": "1.0", "brand": "MindToNebula", "events": []})
        usage = getattr(response, "usage_metadata", None) if response else None
        event: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase_long_video",
            "step": step_name,
            "model": model,
            "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
            "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
            "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
        }
        if details:
            event["details"] = details
        qlog.setdefault("events", []).append(event)
        save_json(QUOTA_LOG_PATH, qlog)
    except Exception:
        pass


def load_font(size: int, bold: bool = True, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    custom_fonts = ROOT_DIR / "assets" / "fonts"
    if custom_fonts.exists():
        for p in custom_fonts.glob("*.ttf"):
            candidates.append(str(p))
    if mono:
        candidates.extend([
            r"C:\Windows\Fonts\consolab.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ])
    elif bold:
        candidates.extend([
            r"C:\Windows\Fonts\impact.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ])
    else:
        candidates.extend([
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ])
    for path_str in candidates:
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def load_clean_sans(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def call_gemini_json(prompt: str, step_name: str, max_rounds: int = 3) -> Any | None:
    """Round-robin free-tier Gemini JSON call with 45s HTTP timeout & 503/504 resilience."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Sunday long video scripting.")
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45_000))
    primary = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
    env_fb = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    defaults = env_fb or ["gemini-helium", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    models_to_try = list(dict.fromkeys([primary, *defaults]))
    unavailable: set[str] = set()

    for round_idx, delay in enumerate((0, 15, 30)[:max_rounds], start=1):
        if delay:
            print(f"  ~ Gemini ({step_name}) busy; waiting {delay}s before round {round_idx}/{max_rounds}...", flush=True)
            time.sleep(delay)
        for model_name in models_to_try:
            if model_name in unavailable:
                continue
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                log_quota(step_name, model_name, resp)
                raw = (resp.text or "{}").strip()
                return json.loads(raw)
            except APIError as exc:
                code = getattr(exc, "code", None)
                if code == 404:
                    unavailable.add(model_name)
                    print(f"  ~ Model '{model_name}' unavailable (404); skipping.", flush=True)
                    continue
                if code in (429, 500, 503, 504):
                    print(f"  ~ Gemini busy ({model_name}, {code}); trying next model...", flush=True)
                    continue
                print(f"  ! Gemini error ({model_name}): {exc}", flush=True)
                return None
            except Exception as exc:
                print(f"  ~ Gemini network/parse retry ({model_name}): {exc}", flush=True)
                continue
    return None


def probe_duration_sec(ffmpeg_exe: str, media_path: Path) -> float:
    proc = subprocess.run([ffmpeg_exe, "-i", str(media_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


# ---------------------------------------------------------------------------
# Step 1: Auto Winning-Topic Selector (+ Manual Override)
# ---------------------------------------------------------------------------

def _query_analytics_videos(yt_analytics: Any, days: int) -> list[dict[str, Any]]:
    today_utc = datetime.now(timezone.utc).date()
    end_date = today_utc - timedelta(days=2)  # Analytics API ~48h lag
    start_date = end_date - timedelta(days=max(days - 1, 1))
    metrics = "views,engagedViews,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,likes,comments,shares"
    kwargs: dict[str, Any] = {
        "ids": "channel==MINE",
        "startDate": start_date.isoformat(),
        "endDate": end_date.isoformat(),
        "metrics": metrics,
        "dimensions": "video",
        "sort": "-views",
        "maxResults": 50,
    }
    try:
        resp = yt_analytics.reports().query(**kwargs).execute()
        log_quota("yt_analytics_winner", "youtube_analytics_v2")
    except HttpError:
        kwargs["metrics"] = metrics.replace("engagedViews,", "")
        resp = yt_analytics.reports().query(**kwargs).execute()
        log_quota("yt_analytics_winner_fallback", "youtube_analytics_v2")
    headers = [h["name"] for h in resp.get("columnHeaders", [])]
    return [dict(zip(headers, row)) for row in resp.get("rows", [])]


def select_winning_topic(manual_topic: str | None) -> dict[str, Any]:
    """Select the best unused winning Short from Analytics, or lock onto manual_topic."""
    pub_ledger = load_json(PUBLISHED_LEDGER_PATH, {"published": []})
    long_ledger = load_json(LONG_LEDGER_PATH, {"long_videos": []})
    used_short_ids = {str(x.get("source_short_id", "")) for x in long_ledger.get("long_videos", []) if x.get("source_short_id")}
    used_slugs = {str(x.get("topic_slug", "")) for x in long_ledger.get("long_videos", []) if x.get("topic_slug")}

    published = pub_ledger.get("published", [])
    pub_by_id = {str(p.get("youtube_video_id", "")): p for p in published if p.get("youtube_video_id")}

    if manual_topic and manual_topic.strip():
        chosen_title = manual_topic.strip()
        matched_short_id = ""
        matched_pillar = "human_body"
        low = chosen_title.lower()
        for p in published:
            pt = str(p.get("youtube_title") or p.get("title") or "").lower()
            if pt and (low in pt or pt in low or set(re.findall(r"[a-z]{4,}", low)) >= set(re.findall(r"[a-z]{4,}", pt)) - {"your", "that", "from", "with"}):
                matched_short_id = str(p.get("youtube_video_id", ""))
                matched_pillar = str(p.get("pillar_id", matched_pillar))
                break
        print(f"  + Manual topic override selected: {chosen_title} (linked Short ID: {matched_short_id or 'none'})", flush=True)
        return {
            "source_mode": "manual",
            "seed_topic": chosen_title,
            "source_short_id": matched_short_id,
            "pillar_id": matched_pillar,
            "stats_summary": f"Manual selection: {chosen_title}",
        }

    # Auto mode: pull real YouTube Analytics v2 + live Data API v3 stats
    try:
        creds = get_youtube_credentials()
        youtube = build("youtube", "v3", credentials=creds)
        yt_analytics = build("youtubeAnalytics", "v2", credentials=creds)
        verify_mindtonebula_channel(youtube)

        candidates: dict[str, dict[str, Any]] = {}
        for window_days in (7, 28):
            rows = _query_analytics_videos(yt_analytics, window_days)
            for r in rows:
                vid_id = str(r.get("video", "")).strip()
                if not vid_id or vid_id in used_short_ids:
                    continue
                views = int(r.get("views", 0) or 0)
                engaged = int(r.get("engagedViews", round(views * 0.4)) or 0)
                avg_pct = float(r.get("averageViewPercentage", 0) or 0)
                likes = int(r.get("likes", 0) or 0)
                comments = int(r.get("comments", 0) or 0)
                shares = int(r.get("shares", 0) or 0)
                score = views * 0.45 + engaged * 1.1 + avg_pct * 1.8 + likes * 6 + comments * 12 + shares * 15
                prev = candidates.get(vid_id)
                if not prev or score > prev["score"]:
                    candidates[vid_id] = {
                        "video_id": vid_id,
                        "views": views,
                        "engaged_views": engaged,
                        "avg_view_pct": avg_pct,
                        "likes": likes,
                        "comments": comments,
                        "shares": shares,
                        "score": score,
                        "window_days": window_days,
                    }
            # Prefer a clear winner from 7d window if views >= 15
            if any(c["views"] >= 15 for c in candidates.values()):
                break

        # Merge live Data API v3 stats for recent Shorts (covers 48h Analytics lag)
        recent_ids = [str(p.get("youtube_video_id")) for p in published[-12:] if p.get("youtube_video_id") and str(p.get("youtube_video_id")) not in used_short_ids]
        all_ids = list(dict.fromkeys(list(candidates.keys()) + recent_ids))[:50]
        live_meta: dict[str, dict[str, Any]] = {}
        if all_ids:
            resp = youtube.videos().list(part="snippet,statistics,contentDetails", id=",".join(all_ids)).execute()
            log_quota("youtube_videos_stats", "youtube_data_api_v3")
            for item in resp.get("items", []):
                vid_id = item["id"]
                snip = item.get("snippet", {})
                st = item.get("statistics", {})
                dur_iso = str((item.get("contentDetails") or {}).get("duration", ""))
                # Skip any existing long videos (> 3 minutes)
                if "M" in dur_iso and not re.search(r"PT[12]M", dur_iso):
                    continue
                live_views = int(st.get("viewCount", 0) or 0)
                live_likes = int(st.get("likeCount", 0) or 0)
                live_comments = int(st.get("commentCount", 0) or 0)
                title = str(snip.get("title", "")).replace("#Shorts", "").strip()
                live_meta[vid_id] = {"title": title, "views": live_views, "likes": live_likes, "comments": live_comments}
                if vid_id not in candidates and live_views >= 20:
                    candidates[vid_id] = {
                        "video_id": vid_id,
                        "views": live_views,
                        "engaged_views": int(live_views * 0.42),
                        "avg_view_pct": 50.0,
                        "likes": live_likes,
                        "comments": live_comments,
                        "shares": 0,
                        "score": live_views * 0.8 + live_likes * 6 + live_comments * 12,
                        "window_days": 2,
                    }
                elif vid_id in candidates and live_views > candidates[vid_id]["views"]:
                    delta_views = live_views - candidates[vid_id]["views"]
                    candidates[vid_id]["views"] = live_views
                    candidates[vid_id]["score"] += delta_views * 0.45

        if candidates:
            ranked = sorted(candidates.values(), key=lambda c: c["score"], reverse=True)
            best = ranked[0]
            vid_id = best["video_id"]
            title = (live_meta.get(vid_id) or {}).get("title") or str((pub_by_id.get(vid_id) or {}).get("youtube_title") or "How the Body Shapes the Brain")
            pillar = str((pub_by_id.get(vid_id) or {}).get("pillar_id") or "human_body")
            summary = (
                f"Auto winner ({best['window_days']}d): '{title}' | views={best['views']}, "
                f"engaged={best['engaged_views']}, avg_pct={best['avg_view_pct']:.1f}%, score={best['score']:.1f}"
            )
            print(f"  + {summary}", flush=True)
            return {
                "source_mode": "auto_analytics",
                "seed_topic": title,
                "source_short_id": vid_id,
                "pillar_id": pillar,
                "stats_summary": summary,
            }
    except Exception as exc:
        print(f"  ~ Auto Analytics selector fallback triggered: {exc}", flush=True)

    # Fallback: pick most recent unused published Short or evergreen brain-body topic
    for p in reversed(published):
        vid_id = str(p.get("youtube_video_id", ""))
        title = str(p.get("youtube_title") or p.get("title") or "").strip()
        if title and vid_id not in used_short_ids and slugify(title) not in used_slugs:
            return {
                "source_mode": "fallback_ledger",
                "seed_topic": title,
                "source_short_id": vid_id,
                "pillar_id": str(p.get("pillar_id", "human_body")),
                "stats_summary": f"Fallback latest unused Short: {title}",
            }

    return {
        "source_mode": "fallback_evergreen",
        "seed_topic": "How Peaceful Gut Cells Turn Against the Brain",
        "source_short_id": "",
        "pillar_id": "human_body",
        "stats_summary": "Evergreen high-performing Gut-Brain Axis topic",
    }


# ---------------------------------------------------------------------------
# Step 2: Multi-Source Verified Scientific Research (PubMed + Crossref)
# ---------------------------------------------------------------------------

def fetch_pubmed_papers(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    headers = {"User-Agent": USER_AGENT}
    try:
        r1 = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={
                "db": "pubmed",
                "term": f"({query}) AND hasabstract[text] AND English[lang]",
                "retmax": max_results,
                "sort": "relevance",
                "retmode": "json",
            },
            headers=headers,
            timeout=HTTP_TIMEOUT,
        )
        if not r1.ok:
            return []
        pmids = r1.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return []
        time.sleep(0.4)
        r2 = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
            headers=headers,
            timeout=HTTP_TIMEOUT,
        )
        if not r2.ok:
            return []
        root = ET.fromstring(r2.text)
        papers: list[dict[str, Any]] = []
        for art in root.findall(".//PubmedArticle"):
            pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
            title_el = art.find(".//Article/ArticleTitle")
            title = "".join(title_el.itertext()).strip().rstrip(".") if title_el is not None else ""
            journal = (art.findtext(".//Article/Journal/Title") or "Peer-Reviewed Journal").strip()
            year = (art.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or "").strip()
            ab_parts = ["".join(ab.itertext()).strip() for ab in art.findall(".//Article/Abstract/AbstractText")]
            abstract = " ".join(p for p in ab_parts if p).strip()
            if pmid and title and len(abstract) >= 120:
                papers.append({
                    "source_id": f"PMID:{pmid}",
                    "title": title,
                    "journal": journal,
                    "year": year,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "summary": abstract[:1100],
                })
        return papers
    except Exception:
        return []


def fetch_crossref_papers(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://api.crossref.org/works",
            params={
                "query": query,
                "filter": "from-pub-date:2018-01-01,type:journal-article",
                "rows": max_results,
                "select": "DOI,title,container-title,published",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=HTTP_TIMEOUT,
        )
        if not resp.ok:
            return []
        out: list[dict[str, Any]] = []
        for item in resp.json().get("message", {}).get("items", []):
            doi = str(item.get("DOI", "")).strip()
            title = ((item.get("title") or [""])[0]).strip()
            journal = ((item.get("container-title") or ["Science Journal"])[0]).strip()
            yr = str((((item.get("published") or {}).get("date-parts") or [[""]])[0])[0])
            if doi and title:
                out.append({
                    "source_id": f"DOI:{doi}",
                    "title": title,
                    "journal": journal,
                    "year": yr,
                    "url": f"https://doi.org/{doi}",
                    "summary": f"Peer-reviewed study published in {journal} ({yr}): {title}.",
                })
        return out
    except Exception:
        return []


def gather_research_sources(seed_topic: str) -> list[dict[str, Any]]:
    print("  - Planning multi-source PubMed research queries...", flush=True)
    q_prompt = (
        f"You are a science documentary researcher preparing an 8–10 minute YouTube video expanding this topic:\n"
        f"'{seed_topic}'\n\n"
        "Return JSON with key `queries`: array of 4 distinct, specific NIH PubMed search strings "
        "(2–5 words each, no boolean operators needed) covering: (1) core biological/physical mechanism, "
        "(2) cellular/molecular discovery, (3) wider health/brain/system impact, (4) recent breakthroughs."
    )
    q_data = call_gemini_json(q_prompt, "plan_research_queries") or {}
    queries = [str(q).strip() for q in q_data.get("queries", []) if str(q).strip()][:4]
    if not queries:
        queries = [seed_topic[:60], "gut brain axis immune cells", "vagus nerve neuroinflammation", "microbiome brain health"]

    seen_ids: set[str] = set()
    papers: list[dict[str, Any]] = []
    for q in queries:
        found = fetch_pubmed_papers(q, max_results=3)
        if not found:
            found = fetch_crossref_papers(q, max_results=2)
        for p in found:
            if p["source_id"] not in seen_ids:
                seen_ids.add(p["source_id"])
                papers.append(p)
            if len(papers) >= 6:
                break
        if len(papers) >= 6:
            break

    print(f"  + Gathered {len(papers)} verified scientific paper(s) for deep-dive script.", flush=True)
    return papers


# ---------------------------------------------------------------------------
# Step 3: 5-Chapter Documentary Script (~1,280–1,480 words -> 8.5–9.8 min)
# ---------------------------------------------------------------------------

def generate_long_script(topic_info: dict[str, Any], papers: list[dict[str, Any]], style: dict[str, Any]) -> dict[str, Any]:
    w_min = style["video"]["target_words_min"]
    w_max = style["video"]["target_words_max"]
    seed_topic = topic_info["seed_topic"]

    sources_text = json.dumps(papers[:5], ensure_ascii=False)
    base_prompt = (
        f"You are the Lead Documentary Writer for MindToNebula (@MindToNebula), a popular US/UK/CA/AU science YouTube channel.\n"
        f"Write a gripping, accurate, plain-English 8.5–9.5 minute YouTube documentary script expanding:\n"
        f"SEED TOPIC: {seed_topic}\n\n"
        f"VERIFIED SCIENTIFIC SOURCES (ONLY make scientific claims grounded in these papers + well-established textbook facts; NEVER invent numbers, fake scientist names, or fake studies):\n"
        f"{sources_text}\n\n"
        f"CRITICAL LENGTH & RETENTION RULES:\n"
        f"- Total spoken words across hook + 5 chapters + outro MUST be between {w_min} and {w_max} words (aim ~1,380 words).\n"
        f"- Tone: cinematic curiosity like Kurzgesagt / Veritasium / Vox — punchy sentences, analogies, zero academic fluff, zero robotic clichés ('In today's fast-paced world', 'Let's dive in').\n"
        f"- Hook (75–95 words): Immediate tension, surprising biological mystery, clear promise of what the viewer will discover.\n"
        f"- 5 Chapters (225–255 words EACH): Each chapter must smoothly end with a mini curiosity bridge into the next chapter.\n"
        f"- Outro CTA (65–85 words): Thoughtful wrap-up, ask a specific comment question, invite viewers to subscribe for Sunday Deep Dives.\n\n"
        "Return strict JSON with EXACT keys:\n"
        "{\n"
        '  "youtube_title": "Compelling honest title <= 82 chars (no ALL CAPS clickbait, no #Shorts)",\n'
        '  "hook_narration": "75-95 spoken words",\n'
        '  "chapters": [\n'
        '    {"chapter_title": "Short Punchy Title (3-6 words)", "narration": "225-255 spoken words"}\n'
        "  ],\n"
        '  "outro_narration": "65-85 spoken words",\n'
        '  "description_intro": "3 crisp engaging sentences summarizing the video",\n'
        '  "youtube_tags": ["12-15 lowercase SEO tags"],\n'
        '  "thumbnail_hook": "2-4 ULTRA-PUNCHY WORDS e.g. GUT ATTACKS BRAIN",\n'
        '  "thumbnail_prompt": "Dramatic widescreen 16:9 editorial science illustration prompt depicting the core conflict in deep navy #0A0F1E, glowing cyan #38BDF8 and fiery amber #F59E0B lighting, zero text, zero letters"\n'
        "}"
    )

    script = call_gemini_json(base_prompt, "generate_long_script")
    if not isinstance(script, dict) or not script.get("chapters"):
        raise RuntimeError("Failed to generate structured 5-chapter documentary script from Gemini.")

    def count_all_words(sc: dict[str, Any]) -> int:
        parts = [str(sc.get("hook_narration", "")), str(sc.get("outro_narration", ""))]
        for ch in sc.get("chapters", []):
            parts.append(str(ch.get("narration", "")))
        return word_count(" ".join(parts))

    total_w = count_all_words(script)
    print(f"  - Draft script: {len(script.get('chapters', []))} chapters, {total_w} spoken words (~{total_w / 150.0:.1f} min).", flush=True)

    # Expand once if too short to reliably clear YouTube's 8:00 threshold
    if total_w < 1180:
        print(f"  ~ Script slightly short ({total_w} words); running 1 enrichment pass to hit 8.5–9.5 min...", flush=True)
        expand_prompt = (
            f"Expand each chapter of this documentary script with richer vivid analogies and clearer explanations "
            f"grounded ONLY in these verified papers:\n{sources_text}\n\n"
            f"Current JSON:\n{json.dumps(script, ensure_ascii=False)}\n\n"
            f"Target total spoken words: {w_min + 80}–{w_max}. Keep the EXACT same JSON schema and factual accuracy."
        )
        revised = call_gemini_json(expand_prompt, "expand_long_script")
        if isinstance(revised, dict) and revised.get("chapters") and count_all_words(revised) > total_w:
            script = revised
            total_w = count_all_words(script)
            print(f"  + Expanded script: {total_w} spoken words (~{total_w / 150.0:.1f} min).", flush=True)

    script["topic_slug"] = slugify(str(script.get("youtube_title") or seed_topic))
    script["word_count"] = total_w
    script["papers"] = papers
    return script


# ---------------------------------------------------------------------------
# Step 4: Section-by-Section Neural TTS (Exact Chapter Timestamps!)
# ---------------------------------------------------------------------------

async def _tts_segment(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def synthesize_section_audio(text: str, out_mp3: Path, style: dict[str, Any]) -> None:
    tts_cfg = style["tts"]
    for voice in (tts_cfg["primary_voice"], tts_cfg["fallback_voice"]):
        for attempt in range(2):
            try:
                asyncio.run(_tts_segment(text, voice, tts_cfg["rate"], tts_cfg["pitch"], out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 4000:
                    return
            except Exception as exc:
                print(f"  ~ TTS retry ({voice}, attempt {attempt + 1}): {exc}", flush=True)
                time.sleep(2.0)
    raise RuntimeError(f"edge-tts failed for section -> {out_mp3.name}")


def build_audio_sections(script: dict[str, Any], work_dir: Path, ffmpeg_exe: str, style: dict[str, Any]) -> tuple[list[dict[str, Any]], Path, float]:
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    raw_sections: list[dict[str, Any]] = [
        {"idx": 0, "kind": "hook", "chapter_num": 0, "chapter_title": "", "text": str(script["hook_narration"]).strip()}
    ]
    for ci, ch in enumerate(script["chapters"], start=1):
        raw_sections.append({
            "idx": len(raw_sections),
            "kind": "chapter",
            "chapter_num": ci,
            "chapter_title": str(ch.get("chapter_title", f"Chapter {ci}")).strip(),
            "text": str(ch.get("narration", "")).strip(),
        })
    raw_sections.append({
        "idx": len(raw_sections),
        "kind": "outro",
        "chapter_num": 0,
        "chapter_title": "Key Takeaways",
        "text": str(script["outro_narration"]).strip(),
    })

    cursor = 0.0
    mp3_list: list[Path] = []
    for sec in raw_sections:
        mp3_path = audio_dir / f"sec_{sec['idx']:02d}.mp3"
        synthesize_section_audio(sec["text"], mp3_path, style)
        dur = probe_duration_sec(ffmpeg_exe, mp3_path)
        sec["mp3_path"] = str(mp3_path)
        sec["start_sec"] = round(cursor, 3)
        sec["duration_sec"] = round(dur, 3)
        sec["end_sec"] = round(cursor + dur, 3)
        cursor += dur
        mp3_list.append(mp3_path)
        label = sec["chapter_title"] or sec["kind"].upper()
        print(f"  - TTS [{fmt_chapter_ts(sec['start_sec'])}] {label} ({dur:.1f}s)", flush=True)

    # Concatenate all section MP3s into one master voice track
    concat_txt = audio_dir / "voice_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in mp3_list),
        encoding="utf-8",
    )
    master_voice = work_dir / "master_voice.mp3"
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "libmp3lame", "-b:a", "192k", str(master_voice)],
        check=True, capture_output=True,
    )
    total_dur = probe_duration_sec(ffmpeg_exe, master_voice) or cursor

    # Also emit clean SRT file (sentence-level approximation per section)
    srt_lines: list[str] = []
    cue_i = 1
    for sec in raw_sections:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sec["text"]) if s.strip()]
        total_w = max(sum(word_count(s) for s in sents), 1)
        t_cur = sec["start_sec"]
        for s in sents:
            share = max(word_count(s), 1) / total_w
            seg_d = max(sec["duration_sec"] * share, 0.8)
            srt_lines.append(f"{cue_i}\n{fmt_srt_ts(t_cur)} --> {fmt_srt_ts(min(t_cur + seg_d, sec['end_sec']))}\n{s}\n")
            t_cur += seg_d
            cue_i += 1
    (work_dir / "subtitles.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    return raw_sections, master_voice, total_dur


# ---------------------------------------------------------------------------
# Step 5: Hybrid 16:9 Scene Planning & Asset Fetching (60% FLUX.1 / 40% Stock)
# ---------------------------------------------------------------------------

def split_sections_into_scenes(sections: list[dict[str, Any]], target_sec: float = 12.0, ai_ratio: float = 0.6) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    for sec in sections:
        dur = sec["duration_sec"]
        n_sc = max(1, int(round(dur / target_sec)))
        if sec["kind"] == "hook" and dur >= 18.0:
            n_sc = max(n_sc, 3)  # Faster visual hooks in the first 30 seconds!
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sec["text"]) if s.strip()]
        if not sents:
            sents = [sec["text"]]
        words = sec["text"].split()
        chunk_w = max(1, math.ceil(len(words) / n_sc))
        seg_dur = dur / n_sc
        for k in range(n_sc):
            excerpt = " ".join(words[k * chunk_w : (k + 1) * chunk_w]).strip() or sents[min(k, len(sents) - 1)]
            # Deterministic ~60% AI / ~40% Stock cadence (Hook opens with dramatic AI or vivid stock)
            slot_idx = len(scenes)
            want_ai = (slot_idx % 5) in (0, 2, 4) if ai_ratio >= 0.55 else (slot_idx % 2 == 0)
            scenes.append({
                "scene_idx": slot_idx,
                "section_idx": sec["idx"],
                "chapter_num": sec["chapter_num"],
                "chapter_title": sec["chapter_title"] if (sec["kind"] == "chapter" and k == 0) else "",
                "is_chapter_start": (sec["kind"] == "chapter" and k == 0),
                "is_hook": (sec["kind"] == "hook"),
                "start_sec": round(sec["start_sec"] + k * seg_dur, 3),
                "duration_sec": round(seg_dur, 3),
                "spoken_excerpt": excerpt[:220],
                "prefer_ai": want_ai,
                "stock_query": "microscopic cells glowing blue",
                "ai_prompt": "",
            })
    return scenes


def plan_visual_prompts_batch(scenes: list[dict[str, Any]], topic_title: str) -> None:
    """Plan widescreen stock queries & FLUX.1 editorial science prompts in compact chunks."""
    chunk_size = 18
    for start in range(0, len(scenes), chunk_size):
        chunk = scenes[start : start + chunk_size]
        items = [{"scene_idx": sc["scene_idx"], "spoken": sc["spoken_excerpt"]} for sc in chunk]
        prompt = (
            f"You are the Art Director for a 16:9 widescreen science documentary: '{topic_title}'.\n"
            "For each scene below, return:\n"
            "- `stock_query`: 2–3 concrete literal words for Pixabay/Pexels/NASA landscape HD video search (e.g. 'human brain neurons', 'microscope cells blue', 'bloodstream red cells', 'person sleeping night'). NO abstract words.\n"
            "- `ai_prompt`: 1 vivid visual sentence describing a widescreen 16:9 science artwork (concrete biology/physics/space subject, cinematic lighting, NO text, NO letters, NO people portraits).\n"
            'Return JSON object with key `plans`: array of {"scene_idx": int, "stock_query": str, "ai_prompt": str}.\n\n'
            f"Scenes:\n{json.dumps(items, ensure_ascii=False)}"
        )
        data = call_gemini_json(prompt, f"plan_visuals_{start}")
        if isinstance(data, dict):
            by_idx = {int(p["scene_idx"]): p for p in data.get("plans", []) if isinstance(p, dict) and str(p.get("scene_idx", "")).isdigit()}
            for sc in chunk:
                p = by_idx.get(sc["scene_idx"])
                if p:
                    sc["stock_query"] = str(p.get("stock_query") or sc["stock_query"]).strip()[:60]
                    sc["ai_prompt"] = str(p.get("ai_prompt") or "").strip()[:320]
        # Fallback if Gemini skipped any prompt
        for sc in chunk:
            if not sc["ai_prompt"]:
                sc["ai_prompt"] = f"Editorial cinematic science visualization illustrating: {sc['spoken_excerpt'][:140]}"


def search_landscape_stock_video(query: str, used_uids: set[str], cache_dir: Path) -> tuple[Path | None, str | None, str | None]:
    """Search landscape 16:9 HD clips across Pixabay -> Pexels -> NASA."""
    # 1. Pixabay
    px_key = os.getenv("PIXABAY_API_KEY", "").strip()
    if px_key:
        try:
            r = requests.get(
                "https://pixabay.com/api/videos/",
                params={"key": px_key, "q": query, "per_page": 12, "safesearch": "true", "video_type": "all"},
                headers={"User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT,
            )
            if r.ok:
                q_words = [w for w in re.findall(r"[a-z]+", query.lower()) if len(w) >= 3]
                best_hits = []
                for hit in r.json().get("hits", []):
                    uid = f"pixabay:{hit['id']}"
                    if uid in used_uids:
                        continue
                    tags = str(hit.get("tags", "")).lower()
                    if not is_clean_title(tags):
                        continue
                    overlap = sum(1 for w in q_words if w[:4] in tags)
                    if q_words and overlap == 0:
                        continue
                    vids = hit.get("videos", {})
                    cand = vids.get("large") or vids.get("medium") or {}
                    w_v, h_v, url = int(cand.get("width") or 0), int(cand.get("height") or 0), cand.get("url")
                    if not url or w_v < 960 or w_v < h_v:
                        continue
                    best_hits.append((overlap, w_v, uid, url, f"pixabay_{hit['id']}.mp4", f"Pixabay #{hit['id']}"))
                best_hits.sort(reverse=True)
                for _, _, uid, url, fname, attr in best_hits[:2]:
                    dest = cache_dir / fname
                    if not dest.exists():
                        dl = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=40)
                        if not dl.ok or len(dl.content) < 50_000:
                            continue
                        dest.write_bytes(dl.content)
                    return dest, uid, attr
        except Exception:
            pass

    # 2. Pexels
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    if pexels_key:
        try:
            r = requests.get(
                "https://api.pexels.com/videos/search",
                params={"query": query, "per_page": 10, "orientation": "landscape"},
                headers={"Authorization": pexels_key, "User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT,
            )
            if r.ok:
                for vid in r.json().get("videos", []):
                    uid = f"pexels:{vid['id']}"
                    if uid in used_uids:
                        continue
                    slug_txt = str(vid.get("url", ""))
                    if not is_clean_title(slug_txt):
                        continue
                    files = [f for f in vid.get("video_files", []) if f.get("file_type") == "video/mp4" and (f.get("width") or 0) >= (f.get("height") or 0) and (f.get("width") or 0) >= 960]
                    files.sort(key=lambda f: abs((f.get("width") or 0) - 1280))
                    if not files:
                        continue
                    dest = cache_dir / f"pexels_{vid['id']}.mp4"
                    if not dest.exists():
                        dl = requests.get(files[0]["link"], headers={"User-Agent": USER_AGENT}, timeout=40)
                        if not dl.ok or len(dl.content) < 50_000:
                            continue
                        dest.write_bytes(dl.content)
                    return dest, uid, f"Pexels #{vid['id']}"
        except Exception:
            pass

    # 3. NASA Image/Video (free public domain, ideal for space/physics queries)
    try:
        r = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": query, "media_type": "video", "page_size": 5},
            headers={"User-Agent": USER_AGENT},
            timeout=HTTP_TIMEOUT,
        )
        if r.ok:
            for item in r.json().get("collection", {}).get("items", []):
                data0 = (item.get("data") or [{}])[0]
                title = str(data0.get("title") or "")
                nid = str(data0.get("nasa_id") or "")
                uid = f"nasa:{nid}"
                if not nid or uid in used_uids or not is_clean_title(title):
                    continue
                m_url = item.get("href")
                if not m_url:
                    continue
                mr = requests.get(m_url, headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT)
                if not mr.ok:
                    continue
                mp4_url = next((u for u in mr.json() if u.endswith("~medium.mp4") or u.endswith("~small.mp4")), None)
                if not mp4_url:
                    continue
                dest = cache_dir / f"nasa_{hashlib.md5(nid.encode()).hexdigest()[:10]}.mp4"
                if not dest.exists():
                    dl = requests.get(mp4_url, headers={"User-Agent": USER_AGENT}, timeout=40)
                    if not dl.ok or len(dl.content) < 50_000:
                        continue
                    dest.write_bytes(dl.content)
                return dest, uid, f"NASA: {title[:30]}"
    except Exception:
        pass

    return None, None, None


def generate_ai_widescreen_image(
    prompt: str,
    tag_key: str,
    cache_dir: Path,
    cf_state: dict[str, Any],
) -> tuple[Path | None, str | None, str | None]:
    """Generate 16:9 stylized science artwork via Cloudflare FLUX.1-schnell ($0 free) -> Pollinations backup."""
    full_prompt = (
        f"{prompt.strip()} | cinematic widescreen 16:9 composition, MindToNebula dark deep-navy #0A0F1E background, "
        f"bioluminescent cyan #38BDF8 and warm amber #F59E0B rim lighting, photorealistic editorial science visualization, "
        f"ultra detailed, crisp focus, NO text, NO words, NO letters, NO watermark"
    )
    digest = hashlib.sha256(f"{tag_key}:{full_prompt}".encode("utf-8")).hexdigest()[:12]
    out_file = cache_dir / f"ai16x9_{digest}.jpg"
    if out_file.exists() and out_file.stat().st_size > 20_000:
        return out_file, f"ai:{digest}", "AI FLUX.1 (Cached)"

    # 1. Primary: Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell)
    # NOTE: CF flux-1-schnell accepts ONLY `prompt` and `steps` (no width/height params).
    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_account and cf_token and not cf_state.get("exhausted"):
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        headers = {"Authorization": f"Bearer {cf_token}", "Content-Type": "application/json", "User-Agent": USER_AGENT}
        try:
            resp = requests.post(cf_url, headers=headers, json={"prompt": full_prompt[:1400], "steps": 4}, timeout=45)
            if resp.ok:
                b64_img = ((resp.json().get("result") or {}).get("image") or "").strip()
                if b64_img:
                    img = Image.open(io.BytesIO(base64.b64decode(b64_img))).convert("RGB")
                    if img.width >= 512 and img.height >= 512:
                        img.save(out_file, quality=92)
                        cf_state["count"] = cf_state.get("count", 0) + 1
                        log_quota("ai_image_cf_long", "@cf/black-forest-labs/flux-1-schnell")
                        return out_file, f"ai_cf:{digest}", "Cloudflare FLUX.1"
            else:
                cf_state["fails"] = cf_state.get("fails", 0) + 1
                if resp.status_code in (401, 402, 429) or cf_state["fails"] >= 4:
                    cf_state["exhausted"] = True
                    print(f"  ~ Cloudflare FLUX.1 quota/error ({resp.status_code}); switching remaining AI slots to Pollinations/Stock.", flush=True)
        except Exception as exc:
            cf_state["fails"] = cf_state.get("fails", 0) + 1
            if cf_state["fails"] >= 4:
                cf_state["exhausted"] = True
            print(f"  ~ Cloudflare FLUX.1 transient error: {exc}", flush=True)

    # 2. Backup: Pollinations.ai (zero-key 1280x720 fallback)
    try:
        poll_url = f"https://image.pollinations.ai/prompt/{quote(full_prompt[:450])}?width=1280&height=720&nologo=true&seed={int(digest[:6], 16)}"
        resp = requests.get(poll_url, headers={"User-Agent": USER_AGENT}, timeout=45)
        if resp.ok and len(resp.content) > 25_000:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img.save(out_file, quality=92)
            return out_file, f"ai_poll:{digest}", "Pollinations AI"
    except Exception:
        pass

    return None, None, None


def create_procedural_science_frame(out_jpg: Path, seed_idx: int, style: dict[str, Any]) -> Path:
    """Crisp dark-navy editorial science backdrop (last-resort safety net so rendering never breaks)."""
    w, h = 1920, 1080
    pal = style["palette"]
    bg = hex_to_rgb(pal["bg_navy"])
    cyan = hex_to_rgb(pal["accent_cyan"])
    amber = hex_to_rgb(pal["accent_amber"])
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(1000 + seed_idx * 37)
    for gx in range(0, w, 120):
        draw.line([(gx, 0), (gx, h)], fill=(18, 28, 50), width=1)
    for gy in range(0, h, 120):
        draw.line([(0, gy), (w, gy)], fill=(18, 28, 50), width=1)
    for _ in range(90):
        sx, sy, sr = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20)), int(rng.integers(2, 6))
        c = cyan if rng.random() > 0.35 else amber
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=c)
    cx, cy = w // 2, h // 2
    for r in (160, 290, 430):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(38, 72, 110) if r != 290 else cyan, width=3)
    img.save(out_jpg, quality=92)
    return out_jpg


def populate_hybrid_scene_assets(scenes: list[dict[str, Any]], slug: str, cache_dir: Path, style: dict[str, Any]) -> dict[str, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    used_uids: set[str] = set()
    cf_state: dict[str, Any] = {"count": 0, "fails": 0, "exhausted": False}
    counts = {"ai": 0, "stock": 0, "procedural": 0}

    for sc in scenes:
        sidx = sc["scene_idx"]
        chosen_path: Path | None = None
        chosen_kind = "image"
        chosen_uid = ""
        chosen_attr = ""

        if sc["prefer_ai"]:
            p, uid, attr = generate_ai_widescreen_image(sc["ai_prompt"], f"{slug}:{sidx}", cache_dir, cf_state)
            if p:
                chosen_path, chosen_kind, chosen_uid, chosen_attr = p, "image", uid or "", attr or "AI"
                counts["ai"] += 1
            else:
                vp, vuid, vattr = search_landscape_stock_video(sc["stock_query"], used_uids, cache_dir)
                if vp:
                    chosen_path, chosen_kind, chosen_uid, chosen_attr = vp, "video", vuid or "", vattr or "Stock"
                    counts["stock"] += 1
        else:
            vp, vuid, vattr = search_landscape_stock_video(sc["stock_query"], used_uids, cache_dir)
            if vp:
                chosen_path, chosen_kind, chosen_uid, chosen_attr = vp, "video", vuid or "", vattr or "Stock"
                counts["stock"] += 1
            else:
                p, uid, attr = generate_ai_widescreen_image(sc["ai_prompt"], f"{slug}:{sidx}", cache_dir, cf_state)
                if p:
                    chosen_path, chosen_kind, chosen_uid, chosen_attr = p, "image", uid or "", attr or "AI"
                    counts["ai"] += 1

        if not chosen_path:
            proc_p = create_procedural_science_frame(cache_dir / f"proc_{sidx:02d}.jpg", sidx, style)
            chosen_path, chosen_kind, chosen_uid, chosen_attr = proc_p, "image", f"proc:{sidx}", "MindToNebula Visual"
            counts["procedural"] += 1

        if chosen_uid:
            used_uids.add(chosen_uid)
        sc["media_path"] = str(chosen_path)
        sc["media_kind"] = chosen_kind
        sc["media_attr"] = chosen_attr
        print(f"  + Scene {sidx + 1:02d}/{len(scenes)} [{chosen_kind.upper()}] {chosen_attr} ({sc['duration_sec']:.1f}s)", flush=True)

    return counts


# ---------------------------------------------------------------------------
# Step 6: Fast Native FFmpeg 16:9 Segment Rendering + Chapter Overlays + Audio
# ---------------------------------------------------------------------------

def build_overlay_png(sc: dict[str, Any], out_png: Path, style: dict[str, Any]) -> Path:
    """Create a sleek 1920x1080 transparent overlay with vignette, brand tag, & optional Chapter Banner."""
    w, h = style["video"]["width"], style["video"]["height"]
    pal = style["palette"]
    cyan = hex_to_rgb(pal["accent_cyan"])
    amber = hex_to_rgb(pal["accent_amber"])
    ivory = hex_to_rgb(pal["text_ivory"])
    mist = hex_to_rgb(pal["text_mist"])

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle bottom-left MindToNebula watermark (classy, unobtrusive)
    font_brand = load_clean_sans(26)
    draw.text((48, h - 64), "MINDTONEBULA", font=font_brand, fill=(*ivory, 145))

    # Crisp Chapter Intro Banner on the first scene of each chapter
    if sc.get("is_chapter_start") and sc.get("chapter_title"):
        box_x, box_y = 64, 68
        f_num = load_font(26, mono=True)
        f_title = load_clean_sans(52)
        num_txt = f"CHAPTER 0{sc['chapter_num']}"
        title_txt = str(sc["chapter_title"]).strip()
        nb = draw.textbbox((0, 0), num_txt, font=f_num)
        tb = draw.textbbox((0, 0), title_txt, font=f_title)
        box_w = min(max(tb[2] - tb[0], nb[2] - nb[0]) + 84, w - 160)
        box_h = 136
        draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=16, fill=(10, 15, 30, 210), outline=(*cyan, 175), width=3)
        draw.rectangle([box_x, box_y + 18, box_x + 8, box_y + box_h - 18], fill=(*amber, 255))
        draw.text((box_x + 34, box_y + 22), num_txt, font=f_num, fill=(*cyan, 255))
        draw.text((box_x + 34, box_y + 56), title_txt, font=f_title, fill=(*ivory, 255))

    overlay.save(out_png)
    return out_png


def render_scene_segment(sc: dict[str, Any], out_mp4: Path, overlays_dir: Path, ffmpeg_exe: str, style: dict[str, Any]) -> Path:
    w, h, fps = style["video"]["width"], style["video"]["height"], style["video"]["fps"]
    dur = max(float(sc["duration_sec"]), 1.5)
    frames = max(int(math.ceil(dur * fps)), fps)
    overlay_png = build_overlay_png(sc, overlays_dir / f"ov_{sc['scene_idx']:02d}.png", style)
    media_path = Path(sc["media_path"])

    if sc["media_kind"] == "video":
        # Loop clip if shorter than scene, scale/crop to full-bleed 16:9, apply overlay + fade-in
        vf_base = (
            f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"fps={fps},eq=brightness=-0.04:contrast=1.05,fade=t=in:st=0:d=0.35[bg];"
            f"[bg][1:v]overlay=0:0:format=auto,format=yuv420p[out]"
        )
        cmd = [
            ffmpeg_exe, "-y", "-stream_loop", "-1", "-i", str(media_path),
            "-i", str(overlay_png),
            "-filter_complex", vf_base, "-map", "[out]",
            "-t", f"{dur:.3f}", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-an",
            str(out_mp4),
        ]
    else:
        # Pre-fit oversized widescreen source so Ken Burns zoompan has crisp detail
        fitted_path = overlays_dir / f"fit_{sc['scene_idx']:02d}.jpg"
        with Image.open(media_path).convert("RGB") as im:
            ImageOps.fit(im, (2240, 1260), method=Image.Resampling.LANCZOS).save(fitted_path, quality=92)
        preset = sc["scene_idx"] % 4
        if preset == 0:
            zp = f"zoompan=z='min(zoom+0.0007,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        elif preset == 1:
            zp = f"zoompan=z='if(eq(on,1),1.15,max(1.0,zoom-0.0007))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        elif preset == 2:
            zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*on/{max(frames, 1)}':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        else:
            zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*(1-on/{max(frames, 1)})':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"

        fc = f"[0:v]{zp},fade=t=in:st=0:d=0.40[bg];[bg][1:v]overlay=0:0:format=auto,format=yuv420p[out]"
        cmd = [
            ffmpeg_exe, "-y", "-i", str(fitted_path), "-i", str(overlay_png),
            "-filter_complex", fc, "-map", "[out]",
            "-t", f"{dur:.3f}", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-an",
            str(out_mp4),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg segment {sc['scene_idx']} failed: {proc.stderr[-500:]}")
    return out_mp4


def generate_ambient_wav(out_wav: Path, duration_sec: float) -> Path:
    """Royalty-free deep atmospheric scientific drone bed (synthesized mathematically, 0 copyright risk)."""
    sr = 22050
    total_samples = int(math.ceil(duration_sec * sr))
    t = np.linspace(0, duration_sec, total_samples, endpoint=False, dtype=np.float32)
    # Warm low D-minor pad chords gently breathing over time
    pad = (
        0.38 * np.sin(2 * np.pi * 73.42 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.08 * t))
        + 0.25 * np.sin(2 * np.pi * 110.00 * t) * (0.75 + 0.25 * np.cos(2 * np.pi * 0.05 * t))
        + 0.16 * np.sin(2 * np.pi * 146.83 * t) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.11 * t + 1.2))
        + 0.10 * np.sin(2 * np.pi * 174.61 * t) * (0.55 + 0.45 * np.sin(2 * np.pi * 0.04 * t + 2.4))
    )
    fade_len = min(sr * 3, total_samples // 10)
    env = np.ones(total_samples, dtype=np.float32)
    env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
    pcm = np.clip(pad * env * 0.18, -0.95, 0.95)
    pcm_i16 = (pcm * 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    return out_wav


def assemble_final_video(
    scenes: list[dict[str, Any]],
    master_voice: Path,
    total_dur: float,
    work_dir: Path,
    final_mp4: Path,
    ffmpeg_exe: str,
    style: dict[str, Any],
) -> None:
    seg_dir = work_dir / "segments"
    ov_dir = work_dir / "overlays"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ov_dir.mkdir(parents=True, exist_ok=True)

    seg_files: list[Path] = []
    for sc in scenes:
        sp = render_scene_segment(sc, seg_dir / f"seg_{sc['scene_idx']:02d}.mp4", ov_dir, ffmpeg_exe, style)
        seg_files.append(sp)
        if (sc["scene_idx"] + 1) % 8 == 0 or (sc["scene_idx"] + 1) == len(scenes):
            print(f"  - Rendered {sc['scene_idx'] + 1}/{len(scenes)} 1080p scene segments...", flush=True)

    concat_list = seg_dir / "segments.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_files), encoding="utf-8")
    silent_mp4 = work_dir / "silent_concat.mp4"
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(silent_mp4)],
        check=True, capture_output=True,
    )

    amb_wav = generate_ambient_wav(work_dir / "ambient_bed.wav", total_dur + 2.0)
    target_lufs = style["audio_mix"]["target_lufs"]
    amb_gain = style["audio_mix"]["ambient_gain"]
    filter_complex = (
        f"[1:a]aresample=44100,apad=whole_dur={total_dur:.2f}[v];"
        f"[2:a]aresample=44100,volume={amb_gain * 4.5:.2f}[bg];"
        f"[v][bg]amix=inputs=2:duration=first:dropout_transition=2,"
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]"
    )
    proc = subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", str(silent_mp4), "-i", str(master_voice), "-i", str(amb_wav),
            "-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{total_dur:.2f}", "-movflags", "+faststart", str(final_mp4),
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Final audio mux failed: {proc.stderr[-600:]}")


# ---------------------------------------------------------------------------
# Step 7: Auto High-CTR 1280x720 Thumbnail Generator
# ---------------------------------------------------------------------------

def generate_thumbnail(script: dict[str, Any], work_dir: Path, style: dict[str, Any]) -> Path:
    tw, th = style["thumbnail"]["width"], style["thumbnail"]["height"]
    pal = style["palette"]
    amber = hex_to_rgb(pal["accent_amber"])
    ivory = hex_to_rgb(pal["text_ivory"])
    cyan = hex_to_rgb(pal["accent_cyan"])

    thumb_prompt = str(script.get("thumbnail_prompt") or f"Dramatic glowing scientific concept art for {script['youtube_title']}").strip()
    cache_dir = work_dir / "media_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bg_path, _, _ = generate_ai_widescreen_image(thumb_prompt, f"thumb:{script['topic_slug']}", cache_dir, {"count": 0, "fails": 0, "exhausted": False})
    if bg_path and bg_path.exists():
        base = ImageOps.fit(Image.open(bg_path).convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS)
    else:
        base = ImageOps.fit(Image.open(create_procedural_science_frame(cache_dir / "thumb_proc.jpg", 99, style)).convert("RGB"), (tw, th))

    # Left-side dark gradient scrim so bold hook text pops immediately on mobile & desktop
    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    arr = np.zeros((th, tw, 4), dtype=np.uint8)
    alpha_row = np.clip(np.linspace(230, 15, tw), 15, 230).astype(np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 6, 10, 22
    arr[:, :, 3] = alpha_row[None, :]
    scrim = Image.fromarray(arr, mode="RGBA")
    canvas = Image.alpha_composite(base.convert("RGBA"), scrim)
    draw = ImageDraw.Draw(canvas)

    hook_words = str(script.get("thumbnail_hook") or "HIDDEN SCIENCE").upper().split()[:4]
    if len(hook_words) <= 2:
        lines = [" ".join(hook_words)]
    else:
        mid = math.ceil(len(hook_words) / 2)
        lines = [" ".join(hook_words[:mid]), " ".join(hook_words[mid:])]

    f_hook = load_font(124, bold=True)
    f_badge = load_clean_sans(28)
    y_cur = 185 if len(lines) == 2 else 255
    for li, line in enumerate(lines):
        color = amber if li == len(lines) - 1 else ivory
        draw.text((64, y_cur), line, font=f_hook, fill=(*color, 255), stroke_width=10, stroke_fill=(5, 8, 18, 255))
        y_cur += 138

    draw.rectangle([64, 138, 210, 148], fill=(*cyan, 255))
    draw.text((64, 620), "MINDTONEBULA  •  DEEP DIVE", font=f_badge, fill=(*ivory, 215))

    out_jpg = work_dir / "thumbnail.jpg"
    final_rgb = canvas.convert("RGB")
    for q in (92, 84, 76):
        final_rgb.save(out_jpg, format="JPEG", quality=q, optimize=True)
        if out_jpg.stat().st_size <= style["thumbnail"]["max_bytes"]:
            break
    print(f"  + Thumbnail ready: {out_jpg.name} ({out_jpg.stat().st_size // 1024} KB, {tw}x{th})", flush=True)
    return out_jpg


# ---------------------------------------------------------------------------
# Step 8: Build Description + Upload & Schedule on @MindToNebula
# ---------------------------------------------------------------------------

def build_youtube_description(script: dict[str, Any], sections: list[dict[str, Any]]) -> str:
    intro = str(script.get("description_intro") or "").strip()
    chapter_lines = ["00:00 Introduction"]
    for sec in sections:
        if sec["kind"] == "chapter":
            chapter_lines.append(f"{fmt_chapter_ts(sec['start_sec'])} {sec['chapter_title']}")
        elif sec["kind"] == "outro":
            chapter_lines.append(f"{fmt_chapter_ts(sec['start_sec'])} Key Takeaways")

    source_lines = []
    for p in script.get("papers", [])[:5]:
        yr = f" ({p['year']})" if p.get("year") else ""
        source_lines.append(f"• {p['title']} — {p['journal']}{yr}: {p['url']}")

    desc = (
        f"{intro}\n\n"
        f"CHAPTERS:\n" + "\n".join(chapter_lines) + "\n\n"
        f"VERIFIED SCIENTIFIC SOURCES:\n" + "\n".join(source_lines) + "\n\n"
        f"Subscribe to @MindToNebula for daily science Shorts and Sunday Deep Dives.\n"
        f"#Science #Documentary #MindToNebula #Neuroscience #HumanBody"
    )
    return desc[:4900]


def pick_sunday_publish_slot(style: dict[str, Any]) -> str:
    """Schedule for today's 17:00 UTC slot if >= 35 min away, else next upcoming 17:00 UTC Sunday."""
    hh = int(style["schedule"]["sunday_publish_utc_hour"])
    mm = int(style["schedule"]["sunday_publish_utc_minute"])
    now = datetime.now(timezone.utc)
    min_ok = now + timedelta(minutes=35)
    cand = datetime(now.year, now.month, now.day, hh, mm, 0, tzinfo=timezone.utc)
    if cand >= min_ok:
        return cand.strftime("%Y-%m-%dT%H:%M:%SZ")
    for days_ahead in range(1, 8):
        d = (now + timedelta(days=days_ahead)).date()
        if d.weekday() == 6:  # Sunday
            c = datetime(d.year, d.month, d.day, hh, mm, 0, tzinfo=timezone.utc)
            return c.strftime("%Y-%m-%dT%H:%M:%SZ")
    return (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")


def upload_long_video(
    script: dict[str, Any],
    description: str,
    final_mp4: Path,
    thumb_jpg: Path,
    publish_mode: str,
    style: dict[str, Any],
) -> tuple[str, str | None]:
    quota_report = evaluate_quota_and_protection()
    if quota_report["stop_pipeline"]:
        raise RuntimeError("HARD STOP: 100% Free-Tier quota limit reached. Aborting upload.")

    creds = get_youtube_credentials()
    youtube = build("youtube", "v3", credentials=creds)
    ch = verify_mindtonebula_channel(youtube)
    print(f"  - Verified target channel: {ch['title']} ({ch['handle']}, ID={ch['id']})", flush=True)

    title = str(script["youtube_title"]).strip()
    if len(title) > 100:
        title = title[:97].rsplit(" ", 1)[0] + "..."
    tags = list(dict.fromkeys([str(t).strip() for t in script.get("youtube_tags", []) if str(t).strip()] + ["MindToNebula", "Science Documentary"]))[:20]

    publish_at_utc = pick_sunday_publish_slot(style) if publish_mode == "schedule" else None
    status_block: dict[str, Any] = {
        "privacyStatus": "private" if publish_at_utc else publish_mode,
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": False,
    }
    if publish_at_utc:
        status_block["publishAt"] = publish_at_utc

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "28",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en-US",
        },
        "status": status_block,
    }

    media = MediaFileUpload(str(final_mp4), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    video_id = str(resp["id"])
    log_quota("youtube_long_video_insert", "youtube_data_api_v3", details=f"{script['topic_slug']} -> {video_id}")

    # Upload custom 1280x720 thumbnail (supported by youtube.upload scope)
    try:
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(str(thumb_jpg), mimetype="image/jpeg", resumable=False),
        ).execute()
        log_quota("youtube_thumbnail_set", "youtube_data_api_v3", details=video_id)
        print(f"  + Custom thumbnail applied to {video_id}!", flush=True)
    except Exception as exc:
        print(f"  ~ Thumbnail upload warning (can upload manually in Studio): {exc}", flush=True)

    return video_id, publish_at_utc


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def run_sunday_long(manual_topic: str | None, skip_upload: bool, publish_mode: str) -> int:
    load_dotenv(ROOT_DIR / ".env")
    style = load_json(STYLE_PATH, {})
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    print("=== MindToNebula Sunday 16:9 Hybrid Long Video Pipeline ===", flush=True)
    topic_info = select_winning_topic(manual_topic)
    papers = gather_research_sources(topic_info["seed_topic"])
    script = generate_long_script(topic_info, papers, style)

    slug = script["topic_slug"]
    work_dir = OUTPUT_ROOT / slug
    work_dir.mkdir(parents=True, exist_ok=True)
    save_json(work_dir / "script.json", script)

    sections, master_voice, total_dur = build_audio_sections(script, work_dir, ffmpeg_exe, style)
    print(f"  + Master narration ready: {total_dur:.1f}s ({total_dur / 60.0:.2f} min)", flush=True)

    scenes = split_sections_into_scenes(
        sections,
        target_sec=float(style["video"]["target_scene_duration_sec"]),
        ai_ratio=float(style["video"]["ai_scene_ratio"]),
    )
    plan_visual_prompts_batch(scenes, script["youtube_title"])
    asset_counts = populate_hybrid_scene_assets(scenes, slug, work_dir / "media_cache", style)
    print(f"  + Hybrid assets ready ({len(scenes)} scenes): AI={asset_counts['ai']}, Stock={asset_counts['stock']}, Procedural={asset_counts['procedural']}", flush=True)

    final_mp4 = work_dir / f"{slug}.mp4"
    print(f"  - Rendering 1920x1080 24fps documentary video -> {final_mp4.name} ...", flush=True)
    assemble_final_video(scenes, master_voice, total_dur, work_dir, final_mp4, ffmpeg_exe, style)

    final_dur = probe_duration_sec(ffmpeg_exe, final_mp4)
    file_bytes = final_mp4.stat().st_size if final_mp4.exists() else 0
    if file_bytes < style["qa_requirements"]["min_file_bytes"]:
        raise RuntimeError(f"QA FAILED: Final MP4 too small ({file_bytes} bytes).")
    print(f"  + VIDEO QA PASSED: {final_mp4.name} ({final_dur / 60.0:.2f} min, {file_bytes / (1024*1024):.1f} MB)", flush=True)

    thumb_jpg = generate_thumbnail(script, work_dir, style)
    description = build_youtube_description(script, sections)

    video_id = ""
    publish_at_utc: str | None = None
    if not skip_upload:
        video_id, publish_at_utc = upload_long_video(script, description, final_mp4, thumb_jpg, publish_mode, style)
        print(f"  + UPLOADED LONG VIDEO: https://www.youtube.com/watch?v={video_id} (publishAt={publish_at_utc or publish_mode})", flush=True)
    else:
        print(f"  - Upload skipped (--skip-upload). Local MP4: {final_mp4}", flush=True)

    # Record in long_videos_ledger.json so future Sundays never duplicate the same Short
    long_ledger = load_json(LONG_LEDGER_PATH, {"schema_version": "1.0", "brand": "MindToNebula", "long_videos": []})
    entry = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "topic_slug": slug,
        "youtube_title": script["youtube_title"],
        "youtube_video_id": video_id,
        "youtube_url": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
        "publish_at_utc": publish_at_utc or publish_mode,
        "source_mode": topic_info["source_mode"],
        "source_short_id": topic_info["source_short_id"],
        "seed_topic": topic_info["seed_topic"],
        "stats_summary": topic_info["stats_summary"],
        "duration_sec": round(final_dur, 1),
        "word_count": script["word_count"],
        "hybrid_assets": asset_counts,
        "sources": [p["source_id"] for p in papers],
    }
    long_ledger.setdefault("long_videos", []).append(entry)
    save_json(LONG_LEDGER_PATH, long_ledger)

    # Email notification (best-effort)
    try:
        related_tip = (
            f"https://studio.youtube.com/video/{topic_info['source_short_id']}/edit"
            if topic_info.get("source_short_id") else "YouTube Studio -> top Short -> Related Video"
        )
        subject = f"[MindToNebula] Sunday Long Video Ready: {script['youtube_title'][:55]}"
        plain_body = (
            f"Sunday Hybrid Long Video Completed\n"
            f"Title: {script['youtube_title']}\n"
            f"Duration: {final_dur / 60.0:.2f} min ({script['word_count']} words)\n"
            f"Topic Selection: {topic_info['stats_summary']}\n"
            f"Visuals: AI={asset_counts['ai']}, Stock={asset_counts['stock']}, Procedural={asset_counts['procedural']}\n"
            f"Video URL: {entry['youtube_url'] or 'Upload skipped'}\n"
            f"Publish Slot (UTC): {entry['publish_at_utc']}\n"
            f"Growth Tip: Link winning Short's Related Video -> {related_tip}\n"
        )
        html_body = (
            f"<h2>Sunday Hybrid Long Video Completed</h2>"
            f"<p><b>Title:</b> {script['youtube_title']}</p>"
            f"<p><b>Duration:</b> {final_dur / 60.0:.2f} min ({script['word_count']} words)</p>"
            f"<p><b>Topic Selection:</b> {topic_info['stats_summary']}</p>"
            f"<p><b>Visuals:</b> AI={asset_counts['ai']}, Stock={asset_counts['stock']}, Procedural={asset_counts['procedural']}</p>"
            f"<p><b>Video URL:</b> {entry['youtube_url'] or 'Upload skipped'}</p>"
            f"<p><b>Publish Slot (UTC):</b> {entry['publish_at_utc']}</p>"
            f"<p><b>Growth Tip:</b> Link your winning Short's <i>Related Video</i> to this long video: {related_tip}</p>"
        )
        send_email_alert(subject, plain_body, html_body=html_body)
    except Exception as exc:
        print(f"  ~ Notification skipped: {exc}", flush=True)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Sunday 16:9 Hybrid Long Video Engine")
    parser.add_argument("--manual-topic", type=str, default=None, help="Optional topic override (blank = auto winning Short)")
    parser.add_argument("--skip-upload", action="store_true", help="Render locally without uploading to YouTube")
    parser.add_argument("--publish-mode", type=str, default="schedule", choices=("schedule", "public", "unlisted", "private"))
    args = parser.parse_args()
    return run_sunday_long(args.manual_topic, args.skip_upload, args.publish_mode)


if __name__ == "__main__":
    sys.exit(main())
