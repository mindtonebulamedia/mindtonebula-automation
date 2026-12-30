#!/usr/bin/env python3
"""
MindToNebula — Phase 5: Full-Bleed 9:16 Multi-Scene Shorts Video Production & QA Engine
----------------------------------------------------------------------------------------
Produces full-screen 1080x1920 vertical Shorts (10-15 rapid visual scene cuts, ~3.5-4.5s each):
- Natural American English Neural TTS + exact WordBoundary timing via `edge-tts`
- Multi-source FREE visual pipeline (full-bleed 1080x1920 edge-to-edge):
  1. Pexels Video API (portrait HD MP4 clips, if PEXELS_API_KEY set)
  2. Pixabay Video API (HD MP4 clips, if PIXABAY_API_KEY set)
  3. NASA Image & Video Library MP4 clips & space imagery (no API key needed)
  4. Wikimedia Commons science imagery (strictly filtered against portraits/ceremonies)
  5. Full-bleed 1080x1920 procedural MindToNebula kinetic science scenes (always available)
- Viral Shorts style bold outlined captions (no bulky boxes, `#F59E0B` active word highlight)
- Copyright-free ambient soundtrack + scene-cut micro-SFX + `-14 LUFS` loudness normalization
- Mandatory CTA End-Card & QA Checklist (rejects video if resolution, audio, duration, or CTA fails)

Usage:
  python3 src/phase5_video_producer.py --limit 1
  python3 src/phase5_video_producer.py --limit 1 --slug why-the-webb-telescope-beat-its-own-predictions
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
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import edge_tts
import imageio_ffmpeg
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
STYLE_PATH = ROOT_DIR / "config" / "video_style.json"
QUEUE_PATH = ROOT_DIR / "data" / "scripts_queue.json"
VIDEOS_READY_PATH = ROOT_DIR / "data" / "videos_ready.json"
USED_MEDIA_LEDGER_PATH = ROOT_DIR / "data" / "used_media_ledger.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"
OUTPUT_DIR = ROOT_DIR / "output" / "videos"
MEDIA_CACHE_DIR = ROOT_DIR / "output" / "media_cache"

USER_AGENT = "MindToNebulaVideoProducer/2.1 (mailto:mindtonebulamedia@gmail.com)"
HTTP_TIMEOUT = 30

BLOCKED_MEDIA_TERMS = (
    "portrait", "ceremony", "award", "conference", "administrator", "director",
    "press", "meeting", "building", "headquarters", "logo", "signature", "flag",
    "coat of arms", "congress", "senate", "suit", "handshake", "speech",
    "lipstick", "makeup", "cosmetics", "beauty", "fashion", "wedding", "dance",
    "skull", "poison", "skeleton", "halloween", "plate", "fork", "knife",
    "cartoon", "diagram", "infographic", "chart", "graph", "arrow", "text",
    "subscribe", "intro", "outro", "template", "mockup", "green screen",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _record_gemini_quota(step_name: str, model_name: str, response: Any) -> None:
    try:
        qlog = load_json(QUOTA_LOG_PATH) if QUOTA_LOG_PATH.exists() else {"schema_version": "1.0", "brand": "MindToNebula", "events": []}
        usage = getattr(response, "usage_metadata", None)
        qlog.setdefault("events", []).append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase5_video_producer",
            "step": step_name,
            "model": model_name,
            "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
            "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
            "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
        })
        save_json(QUOTA_LOG_PATH, qlog)
    except Exception:
        pass


def _call_gemini_json_with_fallback(prompt: str, step_name: str) -> Any | None:
    """Round-robin 4-model free-tier Gemini JSON call resilient to 503 high-demand spikes."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
        from google.genai.errors import APIError
    except Exception:
        return None

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=45_000),
    )
    primary = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    env_fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    defaults = env_fallbacks or ["gemini-helium", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    models_to_try = list(dict.fromkeys([primary, *defaults]))
    unavailable: set[str] = set()

    for round_idx, round_delay in enumerate((0, 15, 30), start=1):
        if round_delay:
            print(f"  ~ Phase 5 Gemini ({step_name}) busy; retrying round {round_idx}/3 in {round_delay}s...")
            time.sleep(round_delay)
        for active_model in models_to_try:
            if active_model in unavailable:
                continue
            try:
                resp = client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                _record_gemini_quota(step_name, active_model, resp)
                return json.loads((resp.text or "{}").strip())
            except APIError as exc:
                status = getattr(exc, "code", None)
                if status == 404:
                    unavailable.add(active_model)
                    print(f"  ~ Model '{active_model}' unavailable (404); skipping.")
                    continue
                if status in (429, 500, 503, 504):
                    print(f"  ~ Phase 5 Gemini busy ({active_model}, {status}); trying next model...")
                    continue
                print(f"  ! Phase 5 Gemini error ({active_model}): {exc}")
                return None
            except Exception as exc:
                print(f"  ~ Phase 5 Gemini parse/network retry ({active_model}): {exc}")
                continue
    return None


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    custom_fonts = ROOT_DIR / "assets" / "fonts"
    if custom_fonts.exists():
        for p in custom_fonts.glob("*.ttf"):
            candidates.append(str(p))

    if mono:
        candidates.extend([
            r"C:\Windows\Fonts\consolab.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ])
    else:
        candidates.extend([
            r"C:\Windows\Fonts\impact.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ])

    for path_str in candidates:
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def load_clean_sans_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


# ---------------------------------------------------------------------------
# Step A: Free Neural TTS + WordBoundary Timing Extraction
# ---------------------------------------------------------------------------

async def _synthesize_edge_tts(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_mp3: Path,
) -> list[dict[str, Any]]:
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    word_events: list[dict[str, Any]] = []
    with out_mp3.open("wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                start_sec = float(chunk["offset"]) / 10_000_000.0
                dur_sec = float(chunk["duration"]) / 10_000_000.0
                word_events.append(
                    {
                        "text": chunk.get("text", "").strip(),
                        "start": start_sec,
                        "end": start_sec + max(dur_sec, 0.08),
                    }
                )
    return word_events


def generate_narration_and_timings(
    script: dict[str, Any],
    style: dict[str, Any],
    work_dir: Path,
) -> tuple[Path, list[dict[str, Any]], float]:
    tts_cfg = style["tts"]
    voices = [
        os.getenv("TTS_VOICE", tts_cfg["primary_voice"]),
        tts_cfg["fallback_voice"],
    ]
    narration_text = script["full_narration"].strip()
    tts_narration_text = re.sub(r"\bMindToNebula\b", "Mind To Nebula", narration_text)
    out_mp3 = work_dir / "voiceover.mp3"

    last_err: Exception | None = None
    word_events: list[dict[str, Any]] = []
    for voice in voices:
        for attempt in range(1, 3):
            try:
                word_events = asyncio.run(
                    _synthesize_edge_tts(
                        text=tts_narration_text,
                        voice=voice,
                        rate=tts_cfg["rate"],
                        pitch=tts_cfg["pitch"],
                        out_mp3=out_mp3,
                    )
                )
                if out_mp3.exists() and out_mp3.stat().st_size > 10_000 and word_events:
                    break
            except Exception as exc:
                last_err = exc
                print(f"  ~ TTS retry ({voice}, attempt {attempt}/2): {exc}")
                time.sleep(3)
        if out_mp3.exists() and out_mp3.stat().st_size > 10_000 and word_events:
            break

    if not out_mp3.exists() or out_mp3.stat().st_size < 10_000 or not word_events:
        raise RuntimeError(f"Failed to synthesize TTS narration: {last_err}")

    cta_for_match = re.sub(r"\bMindToNebula\b", "Mind To Nebula", script["cta_narration"])
    cta_words = re.findall(r"[a-z0-9']+", cta_for_match.lower())
    spoken_tokens = [re.sub(r"[^a-z0-9']", "", w["text"].lower()) for w in word_events]
    cta_start_sec = max(word_events[-1]["end"] - 4.5, 0.0)

    if len(cta_words) >= 3:
        anchor = cta_words[:3]
        for idx in range(max(0, len(spoken_tokens) - len(cta_words) - 8), len(spoken_tokens) - 2):
            if spoken_tokens[idx : idx + 3] == anchor:
                cta_start_sec = word_events[idx]["start"]
                break

    return out_mp3, word_events, cta_start_sec


def probe_audio_duration(ffmpeg_exe: str, media_path: Path) -> float:
    proc = subprocess.run([ffmpeg_exe, "-i", str(media_path)], capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not probe duration for {media_path}")
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


# ---------------------------------------------------------------------------
# Step B: Smart Multi-Scene Visual Query Planner (11-14 rapid scenes!)
# ---------------------------------------------------------------------------

def build_aligned_scene_beats(
    word_events: list[dict[str, Any]],
    cta_start_sec: float,
    target_len: float = 5.0,
) -> list[dict[str, Any]]:
    """Group WordBoundary tokens into ~5s spoken beats so every scene matches the narration."""
    pre_cta_words = [w for w in word_events if w["start"] < max(cta_start_sec - 0.05, 0.5)]
    if not pre_cta_words:
        pre_cta_words = list(word_events)

    beats: list[dict[str, Any]] = []
    cur_words: list[dict[str, Any]] = []
    beat_start = 0.0

    for idx, tok in enumerate(pre_cta_words):
        cur_words.append(tok)
        elapsed = tok["end"] - beat_start
        remaining_time = cta_start_sec - tok["end"]
        ends_clause = bool(re.search(r"[.!?,;:]$", tok["text"]))
        is_last = idx == len(pre_cta_words) - 1

        should_cut = False
        is_opening_hook = len(beats) == 0
        if not is_last and remaining_time >= 2.8:
            if is_opening_hook:
                if elapsed >= 3.1 or (elapsed >= 2.2 and ends_clause):
                    should_cut = True
            elif elapsed >= target_len + 0.5:
                should_cut = True
            elif elapsed >= max(3.4, target_len - 1.2) and ends_clause:
                should_cut = True
            elif elapsed >= max(3.4, target_len - 1.2) and ends_clause:
                should_cut = True

        if should_cut or is_last:
            next_start = cta_start_sec if is_last else (tok["end"] + pre_cta_words[idx + 1]["start"]) * 0.5
            beats.append(
                {
                    "scene_idx": len(beats),
                    "start_sec": beat_start,
                    "end_sec": max(next_start, beat_start + 0.5),
                    "spoken_excerpt": " ".join(w["text"] for w in cur_words).strip(),
                    "is_cta": False,
                }
            )
            cur_words = []
            beat_start = next_start

    # Ensure CTA boundary is seamless
    if beats:
        beats[-1]["end_sec"] = cta_start_sec
    return beats


def plan_scene_timeline_and_queries(
    script: dict[str, Any],
    word_events: list[dict[str, Any]],
    total_duration_sec: float,
    cta_start_sec: float,
    style: dict[str, Any],
) -> list[dict[str, Any]]:
    """Split pre-CTA narration into spoken-aligned beats and plan semantic stock queries per beat."""
    target_len = float(style["video"].get("target_scene_duration_sec", 4.0))
    beats = build_aligned_scene_beats(word_events, cta_start_sec, target_len=target_len)
    if not beats:
        pre_cta_dur = max(cta_start_sec, 12.0)
        num_scenes = max(9, min(14, int(round(pre_cta_dur / target_len))))
        scene_len = pre_cta_dur / num_scenes
        beats = [
            {
                "scene_idx": i,
                "start_sec": i * scene_len,
                "end_sec": (i + 1) * scene_len,
                "spoken_excerpt": script["youtube_title"],
                "is_cta": False,
            }
            for i in range(num_scenes)
        ]

    pillar = script.get("pillar_id", "brain_psychology")
    default_pools = {
        "brain_psychology": [
            "brain neurons firing", "synapse glow", "neural network", "eye pupil closeup",
            "brain scan mri", "electric pulse", "night sleep brain", "cognitive light",
            "memory particles", "microscope cells", "abstract light waves", "nerve fibers",
        ],
        "human_body": [
            "bacteria microscope", "human brain", "microbiome cells", "red blood cells",
            "nervous system", "medical laboratory", "heartbeat pulse", "dna helix",
            "microscope science", "immune cells", "cellular network", "gut microbes",
        ],
        "space_universe": [
            "deep space nebula", "space telescope", "spiral galaxy", "night sky stars",
            "asteroid space", "planet earth orbit", "infrared cosmos", "supernova explosion",
            "observatory telescope", "cosmic dust", "distant galaxies", "solar flare",
        ],
        "strange_science": [
            "bioluminescent ocean", "quantum laser", "crystal microscope", "aurora borealis",
            "liquid physics", "deep sea jellyfish", "magnetic field", "chemistry laboratory",
            "starry universe", "microscopic crystal", "prism light", "physics experiment",
        ],
    }
    fallback_queries = default_pools.get(pillar, default_pools["space_universe"])
    planned_by_idx: dict[int, dict[str, str]] = {}

    if os.getenv("GEMINI_API_KEY"):
        beat_summary = [{"scene_idx": b["scene_idx"], "spoken": b["spoken_excerpt"]} for b in beats]
        prompt = (
            f"You are the Visual Director for a science YouTube Short (9:16 vertical, ~5 sec per scene).\n"
            f"Pillar: {pillar} | Title: {script['youtube_title']}\n"
            f"Beats JSON: {json.dumps(beat_summary, ensure_ascii=False)}\n\n"
            f"STRICT RULES:\n"
            f"1. Each beat MUST get:\n"
            f"   - `primary_query`: 2-3 concrete stock-video keywords matching the EXACT `spoken` line.\n"
            f"   - `alt_query`: 2 backup stock keywords.\n"
            f"   - `ai_image_prompt`: a vivid 15-24 word visual prompt literally depicting that EXACT `spoken` line as a "
            f"stylized scientific 3D editorial illustration on a dark navy (#0A0F1E) atmosphere with subtle cyan (#38BDF8) "
            f"and warm amber (#F59E0B) rim lighting. NO text, NO labels, NO letters, NO watermarks, NO logos, NO cartoons, NO photorealistic faces.\n"
            f"2. NEVER reuse the exact same query or visual across beats — vary every 5-second scene cleanly.\n"
            f"3. NEVER include 'woman', 'man', 'person', 'holding', 'animation', 'cartoon', 'diagram', 'infographic', 'text', 'logo', 'suit', 'food', 'plate' in stock queries.\n"
            f"4. Stay strictly inside the `{pillar}` scientific domain (never put galaxies in human body/brain beats).\n"
            + 'Return JSON array: [{"scene_idx": 0, "primary_query": "...", "alt_query": "...", "ai_image_prompt": "..."}, ...].'
        )
        parsed = _call_gemini_json_with_fallback(prompt, "plan_scene_queries")
        banned_q = ("woman", "man", "person", "animation", "cartoon", "diagram", "infographic", "holding", "food", "plate")
        if isinstance(parsed, list):
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                sidx = row.get("scene_idx")
                pq = str(row.get("primary_query", "")).strip()
                aq = str(row.get("alt_query", "")).strip()
                aip = str(row.get("ai_image_prompt", "")).strip()
                if isinstance(sidx, int) and pq and not any(b in pq.lower() for b in banned_q):
                    if any(b in aq.lower() for b in banned_q):
                        aq = ""
                    planned_by_idx[sidx] = {"primary": pq, "alt": aq, "ai_prompt": aip}

    for i, beat in enumerate(beats):
        plan = planned_by_idx.get(i, {})
        fb = fallback_queries[i % len(fallback_queries)]
        beat["query"] = plan.get("primary") or fb
        beat["alt_query"] = plan.get("alt") or fallback_queries[(i + 3) % len(fallback_queries)]
        default_ai = (
            f"Stylized vertical 9:16 scientific 3D editorial illustration depicting {beat['spoken_excerpt'][:140]}, "
            f"dark deep-navy background #0A0F1E, glowing cyan #38BDF8 and warm amber #F59E0B volumetric lighting, "
            f"cinematic depth of field, ultra clean, zero text, no labels, no watermark, no logos"
        )
        beat["ai_image_prompt"] = plan.get("ai_prompt") or default_ai

    cta_queries = {
        "brain_psychology": ("neural network glowing", "brain synapse"),
        "human_body": ("microscopic cells glowing", "dna helix"),
        "space_universe": ("deep space nebula stars", "spiral galaxy"),
        "strange_science": ("aurora borealis stars", "bioluminescent ocean"),
    }
    cq1, cq2 = cta_queries.get(pillar, ("deep space nebula stars", "spiral galaxy"))
    beats.append(
        {
            "scene_idx": len(beats),
            "start_sec": cta_start_sec,
            "end_sec": total_duration_sec,
            "spoken_excerpt": script.get("cta_narration", "Follow MindToNebula"),
            "query": cq1,
            "alt_query": cq2,
            "ai_image_prompt": (
                f"Minimal vertical 9:16 cinematic cosmic science backdrop inspired by {cq1}, "
                f"dark deep-navy #0A0F1E atmosphere, soft cyan #38BDF8 and warm amber #F59E0B particles, "
                f"zero text, no letters, no watermark"
            ),
            "is_cta": True,
        }
    )
    return beats


# ---------------------------------------------------------------------------
# Step C: Multi-Source Candidate Search + Semantic Match Judge + Zero-Duplicate Dedup
# ---------------------------------------------------------------------------

def _is_clean_title(text: str) -> bool:
    low = text.lower()
    return not any(bad in low for bad in BLOCKED_MEDIA_TERMS)


def search_pexels_candidates(
    query: str,
    blocked_uids: set[str],
) -> list[dict[str, Any]]:
    api_key = os.getenv("PEXELS_API_KEY", "").strip()
    if not api_key:
        return []
    resp = requests.get(
        "https://api.pexels.com/videos/search",
        params={"query": query, "orientation": "portrait", "per_page": 8, "size": "medium"},
        headers={"Authorization": api_key, "User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    if not resp.ok:
        return []
    out: list[dict[str, Any]] = []
    for vid in resp.json().get("videos", []):
        uid = f"pexels:{vid['id']}"
        if uid in blocked_uids:
            continue
        desc = f"{vid.get('url', '')} {query}".lower()
        if not _is_clean_title(desc):
            continue
        files = sorted(vid.get("video_files", []), key=lambda f: abs((f.get("height") or 0) - 1280))
        chosen = next((f for f in files if f.get("file_type") == "video/mp4" and (f.get("width") or 0) >= 540), None)
        if not chosen:
            continue
        slug_words = vid.get("url", "").rstrip("/").split("/")[-1].replace("-", " ")
        out.append(
            {
                "media_uid": uid,
                "kind": "video",
                "source": "pexels",
                "desc": slug_words or query,
                "url": chosen["link"],
                "cache_name": f"pexels_{vid['id']}.mp4",
                "attr": f"Pexels Video (#{vid['id']})",
            }
        )
    return out


def search_pixabay_candidates(
    query: str,
    blocked_uids: set[str],
) -> list[dict[str, Any]]:
    api_key = os.getenv("PIXABAY_API_KEY", "").strip()
    if not api_key:
        return []
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": api_key, "q": query, "per_page": 15, "safesearch": "true", "video_type": "all"},
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    if not resp.ok:
        return []
    q_words = [w for w in re.findall(r"[a-z]+", query.lower()) if len(w) >= 3]
    scored: list[tuple[int, dict[str, Any]]] = []
    for hit in resp.json().get("hits", []):
        uid = f"pixabay:{hit['id']}"
        if uid in blocked_uids:
            continue
        tags_raw = str(hit.get("tags", "")).lower()
        if not _is_clean_title(tags_raw):
            continue
        overlap = 0
        for w in q_words:
            stem = w[:4] if len(w) >= 5 else w.rstrip("s")
            if w in tags_raw or (len(stem) >= 3 and stem in tags_raw):
                overlap += 1
        if q_words and overlap == 0:
            continue
        vids = hit.get("videos", {})
        medium = vids.get("medium") or vids.get("small") or {}
        url = medium.get("url")
        max_dim = max(medium.get("width") or 0, medium.get("height") or 0)
        if not url or max_dim < 640:
            continue
        scored.append(
            (
                overlap,
                {
                    "media_uid": uid,
                    "kind": "video",
                    "source": "pixabay",
                    "desc": tags_raw,
                    "url": url,
                    "cache_name": f"pixabay_{hit['id']}.mp4",
                    "attr": f"Pixabay Video (#{hit['id']})",
                },
            )
        )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:6]]


def search_nasa_candidates(
    query: str,
    blocked_uids: set[str],
) -> list[dict[str, Any]]:
    """Search public-domain NASA MP4 videos & HD space images without downloading until selected."""
    out: list[dict[str, Any]] = []
    for media_type in ("video", "image"):
        resp = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": query, "media_type": media_type, "page_size": 8},
            headers={"User-Agent": USER_AGENT},
            timeout=HTTP_TIMEOUT,
        )
        if not resp.ok:
            continue
        for item in resp.json().get("collection", {}).get("items", []):
            data0 = (item.get("data") or [{}])[0]
            nasa_id = str(data0.get("nasa_id") or "")
            title = str(data0.get("title") or "NASA Public Domain")
            desc_text = f"{title} {data0.get('description', '')[:120]}"
            if not _is_clean_title(title):
                continue
            uid = f"nasa:{nasa_id or hashlib.md5(title.encode()).hexdigest()[:10]}"
            if uid in blocked_uids:
                continue
            if media_type == "video":
                manifest_url = item.get("href")
                if not manifest_url:
                    continue
                out.append(
                    {
                        "media_uid": uid,
                        "kind": "video",
                        "source": "nasa_video",
                        "desc": desc_text[:140],
                        "manifest_url": manifest_url,
                        "cache_name": f"nasa_{hashlib.md5(uid.encode()).hexdigest()[:10]}.mp4",
                        "attr": f"NASA Video: {title[:36]}",
                    }
                )
            else:
                links = item.get("links") or []
                img_url = next((l.get("href") for l in links if l.get("render") == "image"), None)
                if not img_url:
                    continue
                out.append(
                    {
                        "media_uid": uid,
                        "kind": "image",
                        "source": "nasa_image",
                        "desc": desc_text[:140],
                        "url": img_url,
                        "cache_name": f"nasa_{hashlib.md5(img_url.encode()).hexdigest()[:10]}.jpg",
                        "attr": f"NASA Image: {title[:36]}",
                    }
                )
            if len(out) >= 5:
                return out
    return out


def search_wikimedia_candidates(
    query: str,
    blocked_uids: set[str],
) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": 8,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size",
            "iiurlwidth": 1200,
            "format": "json",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    if not resp.ok:
        return []
    pages = (resp.json().get("query") or {}).get("pages") or {}
    out: list[dict[str, Any]] = []
    for page in pages.values():
        page_title = page.get("title", "")
        if not _is_clean_title(page_title):
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        meta = info.get("extmetadata") or {}
        lic = ((meta.get("LicenseShortName") or {}).get("value") or "").lower()
        if not any(tag in lic for tag in ("cc0", "public domain", "cc by", "cc-by")):
            continue
        img_url = info.get("thumburl") or info.get("url")
        if not img_url or img_url.lower().endswith((".tif", ".tiff", ".pdf")):
            continue
        uid = f"wiki:{hashlib.md5(img_url.encode()).hexdigest()[:10]}"
        if uid in blocked_uids:
            continue
        out.append(
            {
                "media_uid": uid,
                "kind": "image",
                "source": "wikimedia",
                "desc": page_title.replace("File:", "").rsplit(".", 1)[0],
                "url": img_url,
                "cache_name": f"wiki_{hashlib.md5(img_url.encode()).hexdigest()[:10]}.jpg",
                "attr": f"Wikimedia ({lic.upper()})",
            }
        )
        if len(out) >= 4:
            break
    return out


def rerank_scene_candidates_with_gemini(
    scenes: list[dict[str, Any]],
    candidates_by_scene: dict[int, list[dict[str, Any]]],
    pillar_id: str,
) -> dict[int, int]:
    """Single batched Gemini judge verifying strict semantic script-to-clip match (returns -1 to trigger AI visual fallback)."""
    payload = []
    for sc in scenes:
        sidx = sc["scene_idx"]
        cands = candidates_by_scene.get(sidx, [])
        if not cands:
            continue
        payload.append(
            {
                "scene_idx": sidx,
                "spoken": sc.get("spoken_excerpt", sc["query"]),
                "candidates": [
                    {"cand_idx": ci, "media_uid": c["media_uid"], "tags_or_title": c["desc"]}
                    for ci, c in enumerate(cands)
                ],
            }
        )
    if not payload:
        return {}

    prompt = (
        f"You are the strict Visual Director for a science YouTube Short (pillar: {pillar_id}).\n"
        f"For each scene below, pick the ONE `cand_idx` whose `tags_or_title` CLEARLY matches the exact `spoken` line.\n"
        f"CRITICAL RULES:\n"
        f"1. STRICT MATCHING: We have a custom AI science image generator ready for any rejected scene — so if all stock candidates are only loosely related, generic, off-topic, bizarre (skull/poison, makeup, unrelated animals, people in suits, cartoons, text overlays), RETURN -1.\n"
        f"2. ZERO DUPLICATES: NEVER select the same `media_uid` twice across different scenes.\n"
        + '3. Return JSON object mapping string scene_idx to integer cand_idx (or -1), e.g. {"0": 1, "1": -1, "2": 0}.\n\n'
        + f"Scenes:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    parsed = _call_gemini_json_with_fallback(prompt, "rerank_scene_clips")
    if isinstance(parsed, dict):
        return {int(k): int(v) for k, v in parsed.items() if str(k).isdigit() and isinstance(v, (int, float))}
    return {}

def download_candidate_asset(cand: dict[str, Any], cache_dir: Path) -> Path | None:
    cache_file = cache_dir / cand["cache_name"]
    if cache_file.exists() and cache_file.stat().st_size > 20_000:
        return cache_file

    url = cand.get("url")
    if cand["source"] == "nasa_video" and not url:
        m_resp = requests.get(cand["manifest_url"], headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT)
        if not m_resp.ok:
            return None
        assets = m_resp.json()
        url = next((a for a in assets if a.endswith("~medium.mp4") or a.endswith("~small.mp4")), None)
        if not url:
            return None

    if not url:
        return None
    dl = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    if not dl.ok or len(dl.content) < 25_000:
        return None

    if cand["kind"] == "image":
        try:
            img = Image.open(io.BytesIO(dl.content)).convert("RGB")
            if img.width < 500 or img.height < 400:
                return None
            img.save(cache_file, quality=92)
        except Exception:
            return None
    else:
        cache_file.write_bytes(dl.content)
    return cache_file


def generate_ai_scene_image(
    prompt: str,
    scene_idx: int,
    slug: str,
    cache_dir: Path,
) -> tuple[Path | None, str | None, str | None]:
    """Generate a vertical 9:16 stylized science image ($0 free tier: Cloudflare FLUX.1 -> Pollinations backup)."""
    clean_prompt = (
        f"{prompt.strip()} | vertical 9:16 composition, MindToNebula dark deep-navy #0A0F1E palette, "
        f"cyan #38BDF8 and amber #F59E0B lighting, crisp editorial science artwork, no text, no letters, no watermark"
    )
    digest = hashlib.sha256(f"{slug}:{scene_idx}:{clean_prompt}".encode("utf-8")).hexdigest()[:12]
    out_file = cache_dir / f"ai_{digest}.jpg"
    if out_file.exists() and out_file.stat().st_size > 25_000:
        return out_file, f"ai:{digest}", "AI Science Visual (Cached)"

    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_account and cf_token:
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        headers = {
            "Authorization": f"Bearer {cf_token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        payload = {"prompt": clean_prompt[:1200], "steps": 4}
        try:
            resp = requests.post(cf_url, headers=headers, json=payload, timeout=45)
            if resp.ok:
                data = resp.json()
                b64_img = ((data.get("result") or {}).get("image") or "").strip()
                if b64_img:
                    raw_bytes = base64.b64decode(b64_img)
                    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    if img.width >= 512 and img.height >= 512:
                        img.save(out_file, quality=92)
                        _record_gemini_quota("ai_image_cloudflare_flux", "@cf/black-forest-labs/flux-1-schnell", None)
                        return out_file, f"ai_cf:{digest}", "AI Science Visual (FLUX.1)"
            else:
                print(f"  ~ Cloudflare FLUX warning (HTTP {resp.status_code}); trying Pollinations backup...")
        except Exception as exc:
            print(f"  ~ Cloudflare FLUX error ({exc}); trying Pollinations backup...")

    seed = int(digest[:6], 16)
    poll_url = (
        f"https://image.pollinations.ai/prompt/{quote(clean_prompt[:550])}"
        f"?width=768&height=1344&nologo=true&seed={seed}"
    )
    for attempt in range(2):
        try:
            resp = requests.get(poll_url, headers={"User-Agent": USER_AGENT}, timeout=55)
            if resp.ok and len(resp.content) > 25_000:
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                if img.width >= 500 and img.height >= 700:
                    img.save(out_file, quality=92)
                    return out_file, f"ai_poll:{digest}", "AI Science Visual (Pollinations)"
            if attempt == 0:
                time.sleep(4)
        except Exception as exc:
            if attempt == 0:
                time.sleep(4)
            else:
                print(f"  ~ Pollinations backup warning: {exc}")

    return None, None, None


def resolve_scene_media(
    scenes: list[dict[str, Any]],
    pillar_id: str,
    slug: str,
    skip_stock: bool,
    blocked_uids_other_videos: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    MEDIA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if skip_stock:
        for sc in scenes:
            sc["media_kind"] = "procedural"
            sc["media_path"] = None
            sc["media_uid"] = None
        return scenes, ["Original Procedural Motion"]

    # 1. Gather up to 5 clean unique candidates per scene (no downloading yet)
    candidates_by_scene: dict[int, list[dict[str, Any]]] = {}
    for sc in scenes:
        sidx = sc["scene_idx"]
        search_terms = [sc["query"]]
        if sc.get("alt_query"):
            search_terms.append(sc["alt_query"])
        words_q = sc["query"].split()
        if len(words_q) > 2:
            search_terms.append(" ".join(words_q[:2]))

        pool: list[dict[str, Any]] = []
        seen_local_uids: set[str] = set()
        for term in search_terms:
            try:
                batch = search_pexels_candidates(term, blocked_uids_other_videos)
                if not batch:
                    batch = search_pixabay_candidates(term, blocked_uids_other_videos)
                if (pillar_id == "space_universe" or sc["is_cta"]) and len(batch) < 3:
                    batch.extend(search_nasa_candidates(term, blocked_uids_other_videos))
                if len(batch) < 3 and sc["is_cta"] is False:
                    batch.extend(search_wikimedia_candidates(term, blocked_uids_other_videos))
            except Exception as exc:
                print(f"  ! Media search warning ({term}): {exc}")
                batch = []
            for c in batch:
                if c["media_uid"] not in seen_local_uids:
                    seen_local_uids.add(c["media_uid"])
                    pool.append(c)
            if len(pool) >= 5:
                break
        candidates_by_scene[sidx] = pool[:5]

    non_empty_pools = sum(1 for p in candidates_by_scene.values() if p)
    print(f"  - Candidate pool ready: {non_empty_pools}/{len(scenes)} scenes found unique stock candidates")

    # 2. Semantic script-to-clip match judge across all scenes (1 Gemini call)
    picks = rerank_scene_candidates_with_gemini(scenes, candidates_by_scene, pillar_id)

    # 3. Assign strictly unique winners & download ONLY winning clips
    used_uids_this_short: set[str] = set(blocked_uids_other_videos)
    attributions: list[str] = []

    for sc in scenes:
        sidx = sc["scene_idx"]
        pool = candidates_by_scene.get(sidx, [])
        chosen_cand: dict[str, Any] | None = None

        picked_idx = picks.get(sidx)
        if picked_idx is not None:
            if picked_idx == -1:
                pool = []  # Gemini explicitly rejected all off-topic candidates
            elif 0 <= picked_idx < len(pool):
                cand = pool[picked_idx]
                if cand["media_uid"] not in used_uids_this_short:
                    chosen_cand = cand

        if chosen_cand is None and pool:
            for cand in pool:
                if cand["media_uid"] not in used_uids_this_short:
                    chosen_cand = cand
                    break

        downloaded: Path | None = None
        if chosen_cand is not None:
            try:
                downloaded = download_candidate_asset(chosen_cand, MEDIA_CACHE_DIR)
            except Exception:
                downloaded = None

        if chosen_cand is not None and downloaded is not None:
            used_uids_this_short.add(chosen_cand["media_uid"])
            sc["media_kind"] = chosen_cand["kind"]
            sc["media_path"] = downloaded
            sc["media_uid"] = chosen_cand["media_uid"]
            sc["media_desc"] = chosen_cand["desc"]
            sc["is_ai_generated"] = False
            attributions.append(chosen_cand["attr"])
            print(
                f"  + Scene {sidx + 1}: [{chosen_cand['kind'].upper()}] {chosen_cand['attr']} "
                f"| spoken=\"{sc.get('spoken_excerpt', '')[:42]}...\""
            )
            continue

        ai_prompt = sc.get("ai_image_prompt") or sc.get("spoken_excerpt") or sc["query"]
        ai_path, ai_uid, ai_attr = generate_ai_scene_image(ai_prompt, sidx, slug, MEDIA_CACHE_DIR)
        if ai_path is not None and ai_uid is not None and ai_attr is not None:
            used_uids_this_short.add(ai_uid)
            sc["media_kind"] = "image"
            sc["media_path"] = ai_path
            sc["media_uid"] = ai_uid
            sc["media_desc"] = ai_prompt[:120]
            sc["is_ai_generated"] = True
            attributions.append(ai_attr)
            print(
                f"  * Scene {sidx + 1}: [AI IMAGE + MOTION] {ai_attr} "
                f"| spoken=\"{sc.get('spoken_excerpt', '')[:42]}...\""
            )
            continue

        sc["media_kind"] = "procedural"
        sc["media_path"] = None
        sc["media_uid"] = None
        sc["is_ai_generated"] = False
        attributions.append("Original Procedural Motion")
        print(
            f"  ~ Scene {sidx + 1}: [PROCEDURAL] matched domain motion "
            f"| spoken=\"{sc.get('spoken_excerpt', '')[:42]}...\""
        )

    return scenes, sorted(set(attributions))


def decode_video_clip_frames(
    ffmpeg_exe: str,
    mp4_path: Path,
    width: int,
    height: int,
    fps: int,
    max_frames: int,
) -> list[bytes]:
    """Decode & center-crop an MP4 clip into full-bleed 1080x1920 RGB raw frame buffers."""
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps}"
    cmd = [
        ffmpeg_exe,
        "-i", str(mp4_path),
        "-vf", vf,
        "-frames:v", str(max_frames),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    frame_bytes = width * height * 3
    raw = proc.stdout
    count = len(raw) // frame_bytes
    return [raw[i * frame_bytes : (i + 1) * frame_bytes] for i in range(count)]


# ---------------------------------------------------------------------------
# Step D: Procedural Audio Bed + Micro-SFX Synthesis ($0, Copyright-Free)
# ---------------------------------------------------------------------------

def synthesize_ambient_and_sfx_wav(
    duration_sec: float,
    scene_starts: list[float],
    cta_start_sec: float,
    out_wav: Path,
    sample_rate: int = 44100,
) -> None:
    n_samples = int(math.ceil(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)

    pad = (
        0.40 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 164.81 * t)
        + 0.18 * np.sin(2.0 * np.pi * 246.94 * t)
        + 0.12 * np.sin(2.0 * np.pi * 277.18 * t)
    )
    lfo = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.18 * t)
    env = np.ones_like(t)
    fade_len = min(int(1.2 * sample_rate), n_samples // 4)
    env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
    track = pad * lfo * env * 0.18

    # Subtle scene-cut transition pulse every ~8s (every 2nd scene cut)
    for st_sec in scene_starts[2::2]:
        start_idx = int(st_sec * sample_rate)
        sfx_len = int(0.24 * sample_rate)
        if 0 <= start_idx and start_idx + sfx_len < n_samples:
            st = np.linspace(0.0, 0.24, sfx_len, endpoint=False, dtype=np.float32)
            freq = np.linspace(280.0, 520.0, sfx_len, dtype=np.float32)
            pulse = np.sin(2.0 * np.pi * freq * st) * np.exp(-11.0 * st) * 0.22
            track[start_idx : start_idx + sfx_len] += pulse

    cta_idx = int(cta_start_sec * sample_rate)
    chime_len = int(0.8 * sample_rate)
    if 0 <= cta_idx and cta_idx + chime_len < n_samples:
        ct = np.linspace(0.0, 0.8, chime_len, endpoint=False, dtype=np.float32)
        chime = (0.6 * np.sin(2.0 * np.pi * 523.25 * ct) + 0.4 * np.sin(2.0 * np.pi * 659.25 * ct)) * np.exp(-4.5 * ct) * 0.35
        track[cta_idx : cta_idx + chime_len] += chime

    track = np.clip(track, -0.95, 0.95)
    pcm16 = (track * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


# ---------------------------------------------------------------------------
# Step E: Full-Bleed 1080x1920 Frame Renderer + Viral Outlined Captions
# ---------------------------------------------------------------------------

def build_caption_windows(
    word_events: list[dict[str, Any]],
    font: ImageFont.ImageFont,
    max_width_px: int = 820,
    max_words: int = 3,
) -> list[dict[str, Any]]:
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    windows: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for tok in word_events:
        trial = current + [tok]
        trial_text = " ".join(w["text"] for w in trial).upper()
        bbox = dummy.textbbox((0, 0), trial_text, font=font)
        if current and (len(trial) > max_words or (bbox[2] - bbox[0]) > max_width_px):
            windows.append({"start": current[0]["start"], "end": current[-1]["end"] + 0.12, "words": current})
            current = [tok]
        else:
            current = trial
    if current:
        windows.append({"start": current[0]["start"], "end": current[-1]["end"] + 0.16, "words": current})
    return windows


def wrap_text_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for w in words:
        trial = f"{current} {w}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


def draw_fullbleed_procedural_frame(
    base_bg: Image.Image,
    pillar_id: str,
    scene_idx: int,
    t_sec: float,
    w: int,
    h: int,
    cyan: tuple[int, int, int],
    amber: tuple[int, int, int],
    slate: tuple[int, int, int],
) -> Image.Image:
    frame = base_bg.copy()
    draw = ImageDraw.Draw(frame)
    cx, cy = w // 2, int(h * 0.44)
    variant = scene_idx % 4

    # Full-bleed subtle coordinate grid
    for gx in range(90, w, 180):
        draw.line([(gx, 0), (gx, h)], fill=(18, 28, 48), width=1)
    for gy in range(90, h, 180):
        draw.line([(0, gy), (w, gy)], fill=(18, 28, 48), width=1)

    if pillar_id in ("brain_psychology", "human_body") and variant != 3:
        if variant == 0:
            pts1, pts2 = [], []
            for x in range(0, w + 16, 16):
                ph = (x / 120.0) - t_sec * 3.0
                pts1.append((x, cy - 80 + int(math.sin(ph) * 140 * math.cos(ph * 0.35 + t_sec))))
                pts2.append((x, cy + 90 + int(math.cos(ph * 1.2 + 0.7) * 110)))
            draw.line(pts1, fill=cyan, width=6)
            draw.line(pts2, fill=amber, width=5)
            for ni in range(7):
                ang = t_sec * 0.6 + ni * (2 * math.pi / 7.0)
                nx = cx + int(math.cos(ang) * 340)
                ny = cy + int(math.sin(ang * 1.3) * 320)
                draw.line([(cx, cy), (nx, ny)], fill=(38, 66, 98), width=2)
                draw.ellipse([nx - 16, ny - 16, nx + 16, ny + 16], fill=cyan if ni % 2 == 0 else amber)
            draw.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=slate, outline=cyan, width=5)
        elif variant == 1:
            top_y, bot_y = int(h * 0.28), int(h * 0.60)
            for ox in (-170, 0, 170):
                draw.line([(cx + ox, top_y), (cx - ox, bot_y)], fill=(36, 62, 94), width=4)
                prog = (t_sec * 1.0 + (ox + 170) / 510.0) % 1.0
                px = int((cx + ox) * (1 - prog) + (cx - ox) * prog)
                py = int(top_y * (1 - prog) + bot_y * prog)
                draw.ellipse([px - 14, py - 14, px + 14, py + 14], fill=cyan if ox >= 0 else amber)
            draw.ellipse([cx - 90, top_y - 90, cx + 90, top_y + 90], fill=slate, outline=cyan, width=6)
            draw.ellipse([cx - 90, bot_y - 90, cx + 90, bot_y + 90], fill=slate, outline=amber, width=6)
        else:
            bar_w, gap = 110, 70
            sx = cx - (4 * bar_w + 3 * gap) // 2
            for bi in range(4):
                bx1 = sx + bi * (bar_w + gap)
                bh = int(200 + 260 * abs(math.sin(t_sec * 2.2 + bi * 1.1)))
                draw.rounded_rectangle([bx1, cy + 220 - bh, bx1 + bar_w, cy + 220], radius=18, fill=cyan if bi % 2 == 0 else amber)
    else:
        for ri, rad in enumerate((170, 290, 420)):
            draw.ellipse([cx - rad, cy - int(rad * 0.78), cx + rad, cy + int(rad * 0.78)], outline=(36, 66, 102) if ri != 1 else cyan, width=3)
            ang = t_sec * (0.85 - ri * 0.2) + ri * 2.1
            px = cx + int(math.cos(ang) * rad)
            py = cy + int(math.sin(ang) * rad * 0.78)
            draw.ellipse([px - 14, py - 14, px + 14, py + 14], fill=amber if ri == 0 else cyan)
        hex_pts = [(cx + math.cos(math.radians(60 * k) + t_sec * 0.3) * 84, cy + math.sin(math.radians(60 * k) + t_sec * 0.3) * 84) for k in range(6)]
        draw.polygon(hex_pts, fill=slate, outline=amber, width=5)

    return frame


def render_fullbleed_short_to_ffmpeg(
    script: dict[str, Any],
    style: dict[str, Any],
    scenes: list[dict[str, Any]],
    word_events: list[dict[str, Any]],
    cta_start_sec: float,
    total_duration_sec: float,
    ffmpeg_exe: str,
    silent_video_path: Path,
) -> None:
    w, h, fps = style["video"]["width"], style["video"]["height"], style["video"]["fps"]
    pal = style["palette"]
    bg_rgb = hex_to_rgb(pal["bg_navy"])
    slate_rgb = hex_to_rgb(pal["surface_slate"])
    cyan_rgb = hex_to_rgb(pal["accent_cyan"])
    amber_rgb = hex_to_rgb(pal["accent_amber"])
    ivory_rgb = hex_to_rgb(pal["text_ivory"])
    mist_rgb = hex_to_rgb(pal["text_mist"])

    font_brand = load_clean_sans_font(26)
    font_source = load_font(20, mono=True)
    font_caption = load_font(74)
    font_cta_head = load_clean_sans_font(56)
    font_cta_body = load_clean_sans_font(38)

    # Preload full-bleed 1080x1920 image covers & decode video clip frames per scene
    scene_buffers: dict[int, Any] = {}
    for sc in scenes:
        s_idx = sc["scene_idx"]
        dur = sc["end_sec"] - sc["start_sec"]
        needed_frames = max(int(math.ceil(dur * fps)) + 4, 30)
        if sc["media_kind"] == "video" and sc["media_path"]:
            frames = decode_video_clip_frames(ffmpeg_exe, sc["media_path"], w, h, fps, needed_frames)
            if frames:
                scene_buffers[s_idx] = ("video", frames)
            else:
                sc["media_kind"] = "procedural"
        elif sc["media_kind"] == "image" and sc["media_path"]:
            img = Image.open(sc["media_path"]).convert("RGB")
            # Pre-fit slightly oversized (1220x2168) for smooth full-bleed Ken Burns zoom
            fitted = ImageOps.fit(img, (1260, 2240), method=Image.Resampling.LANCZOS)
            scene_buffers[s_idx] = ("image", fitted)

    # Subtle full-bleed vignette gradient overlay (darkens bottom third slightly so white/amber captions pop!)
    grad_arr = np.zeros((h, w, 4), dtype=np.uint8)
    alpha_col = np.zeros(h, dtype=np.uint8)
    alpha_col[:220] = np.linspace(150, 35, 220, dtype=np.uint8)
    alpha_col[220:1080] = 35
    alpha_col[1080:] = np.linspace(35, 195, h - 1080, dtype=np.uint8)
    grad_arr[:, :, 0] = bg_rgb[0]
    grad_arr[:, :, 1] = bg_rgb[1]
    grad_arr[:, :, 2] = bg_rgb[2]
    grad_arr[:, :, 3] = alpha_col[:, None]
    vignette_overlay = Image.fromarray(grad_arr, mode="RGBA")

    rng = np.random.default_rng(abs(hash(script["topic_slug"])) % (2**32))
    base_bg = Image.new("RGB", (w, h), bg_rgb)
    bg_draw = ImageDraw.Draw(base_bg)
    for _ in range(110):
        sx, sy, sr = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)), int(rng.integers(1, 3))
        b = int(rng.integers(40, 125))
        bg_draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(b, b + 20, b + 50))

    caption_windows = build_caption_windows(word_events, font=font_caption, max_width_px=820, max_words=3)
    raw_inst = script.get("source_institution", "Peer-Reviewed Research").strip()
    if len(raw_inst) > 36:
        raw_inst = raw_inst[:33].rsplit(" ", 1)[0] + "..."
    source_label = f"Source: {raw_inst}"

    cmd = [
        ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(silent_video_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = int(math.ceil(total_duration_sec * fps))

    try:
        for frame_idx in range(total_frames):
            t_sec = frame_idx / fps
            active_scene = scenes[-1]
            for sc in scenes:
                if sc["start_sec"] <= t_sec < sc["end_sec"]:
                    active_scene = sc
                    break

            s_idx = active_scene["scene_idx"]
            scene_local_t = max(0.0, t_sec - active_scene["start_sec"])
            scene_dur = max(active_scene["end_sec"] - active_scene["start_sec"], 0.1)
            is_cta = active_scene["is_cta"]

            buf = scene_buffers.get(s_idx)
            if buf and buf[0] == "video":
                vid_frames = buf[1]
                vf_idx = int(scene_local_t * fps) % len(vid_frames)
                frame = Image.frombytes("RGB", (w, h), vid_frames[vf_idx])
            elif buf and buf[0] == "image":
                src_img = buf[1]
                # Full-bleed smooth Ken Burns zoom/pan across 1080x1920
                prog = min(max(scene_local_t / scene_dur, 0.0), 1.0)
                ease = prog * prog * (3.0 - 2.0 * prog)
                preset = s_idx % 4
                base_scale = src_img.width / w
                if preset == 0:
                    zoom, pan_x, pan_y = 1.0 + 0.13 * ease, 0.0, -0.02 * ease
                elif preset == 1:
                    zoom, pan_x, pan_y = 1.13 - 0.13 * ease, 0.0, 0.02 * (1.0 - ease)
                elif preset == 2:
                    zoom, pan_x, pan_y = 1.08, -0.04 + 0.08 * ease, 0.0
                else:
                    zoom, pan_x, pan_y = 1.02 + 0.09 * ease, 0.035 - 0.07 * ease, -0.015 + 0.03 * ease

                cw = min(src_img.width, max(1, int((w / zoom) * base_scale)))
                ch = min(src_img.height, max(1, int((h / zoom) * base_scale)))
                ox = max(0, min(int((src_img.width - cw) * 0.5 + pan_x * src_img.width), src_img.width - cw))
                oy = max(0, min(int((src_img.height - ch) * 0.5 + pan_y * src_img.height), src_img.height - ch))
                frame = src_img.crop((ox, oy, ox + cw, oy + ch)).resize((w, h), Image.Resampling.BILINEAR)
            else:
                frame = draw_fullbleed_procedural_frame(
                    base_bg, script.get("pillar_id", "brain_psychology"), s_idx, t_sec, w, h, cyan_rgb, amber_rgb, slate_rgb
                )
            if s_idx > 0 and scene_local_t < 0.22:
                frame = Image.blend(base_bg, frame, max(0.0, min(scene_local_t / 0.22, 1.0)))

            # Apply cinematic dark vignette so top badge & lower captions stay crisp over any footage
            frame = Image.alpha_composite(frame.convert("RGBA"), vignette_overlay).convert("RGB")
            draw = ImageDraw.Draw(frame)

            # Subtle 6px progress bar along top edge
            prog_w = int((t_sec / max(total_duration_sec, 0.1)) * w)
            draw.rectangle([0, 0, w, 6], fill=(20, 28, 48))
            draw.rectangle([0, 0, prog_w, 6], fill=amber_rgb if is_cta else cyan_rgb)

            # Minimal top-left watermark & top-right source credit (keeps 90% of vertical screen pure visual!)
            draw.rounded_rectangle([42, 92, 278, 140], radius=10, fill=(10, 15, 30), outline=cyan_rgb, width=2)
            draw.text((62, 102), "MindToNebula", font=font_brand, fill=ivory_rgb)

            sb = draw.textbbox((0, 0), source_label, font=font_source)
            sw = min(sb[2] - sb[0] + 28, 610)
            draw.rounded_rectangle([w - 42 - sw, 96, w - 42, 138], radius=8, fill=(10, 15, 30))
            draw.text((w - 42 - sw + 14, 106), source_label, font=font_source, fill=mist_rgb)

            # Dedicated Mandatory CTA End-Card Overlay (final 3-6 seconds)
            if is_cta:
                overlay = Image.new("RGBA", (w, h), (10, 15, 30, 145))
                frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
                draw = ImageDraw.Draw(frame)

                cta_head = "REAL SCIENCE · DAILY SHORTS"
                hb = draw.textbbox((0, 0), cta_head, font=font_source)
                draw.text(((w - (hb[2] - hb[0])) // 2, 620), cta_head, font=font_source, fill=cyan_rgb, stroke_width=3, stroke_fill=(0, 0, 0))

                cta_handle = "@MindToNebula"
                mb = draw.textbbox((0, 0), cta_handle, font=font_cta_head)
                draw.text(((w - (mb[2] - mb[0])) // 2, 668), cta_handle, font=font_cta_head, fill=amber_rgb, stroke_width=4, stroke_fill=(0, 0, 0))

                cta_lines = wrap_text_lines(draw, script["cta_narration"], font_cta_body, 860)[:3]
                cy_t = 765
                for line in cta_lines:
                    lb = draw.textbbox((0, 0), line, font=font_cta_body)
                    draw.text(((w - (lb[2] - lb[0])) // 2, cy_t), line, font=font_cta_body, fill=ivory_rgb, stroke_width=3, stroke_fill=(0, 0, 0))
                    cy_t += 50

                pulse_w = int(440 + 24 * math.sin(scene_local_t * math.pi * 2.5))
                px1 = (w - pulse_w) // 2
                draw.rounded_rectangle([px1, 950, px1 + pulse_w, 1004], radius=22, fill=amber_rgb)
                sub_txt = "FOLLOW FOR MORE DISCOVERIES"
                sub_b = draw.textbbox((0, 0), sub_txt, font=font_source)
                draw.text(((w - (sub_b[2] - sub_b[0])) // 2, 966), sub_txt, font=font_source, fill=bg_rgb)

            # Viral Shorts Bold Outlined Captions (NO bulky box, crisp stroke, active word in #F59E0B)
            active_win = next((win for win in caption_windows if win["start"] <= t_sec <= win["end"]), None)
            if active_win:
                words = active_win["words"]
                line_upper = " ".join(tok["text"].upper() for tok in words)
                line_bbox = draw.textbbox((0, 0), line_upper, font=font_caption)
                total_w = line_bbox[2] - line_bbox[0]
                cap_y = 1325
                cur_x = (w - total_w) // 2
                for tok in words:
                    is_active = tok["start"] <= t_sec <= tok["end"]
                    color = amber_rgb if is_active else ivory_rgb
                    word_str = tok["text"].upper() + " "
                    draw.text(
                        (cur_x, cap_y),
                        word_str,
                        font=font_caption,
                        fill=color,
                        stroke_width=7,
                        stroke_fill=(6, 10, 20),
                    )
                    wb = draw.textbbox((0, 0), word_str, font=font_caption)
                    cur_x += wb[2] - wb[0]

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg frame encoding failed (code {ret}): {stderr_out[-500:]}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()


def mux_and_normalize_audio(
    ffmpeg_exe: str,
    silent_video: Path,
    voice_mp3: Path,
    ambient_wav: Path,
    total_duration_sec: float,
    final_mp4: Path,
    style: dict[str, Any],
) -> None:
    amb_gain = style["audio_mix"]["ambient_gain"]
    target_lufs = style["audio_mix"]["target_lufs"]
    filter_complex = (
        f"[1:a]aresample=44100,apad=whole_dur={total_duration_sec:.2f}[v];"
        f"[2:a]aresample=44100,volume={amb_gain * 5.0:.2f}[bg];"
        f"[v][bg]amix=inputs=2:duration=first:dropout_transition=2,"
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]"
    )
    cmd = [
        ffmpeg_exe, "-y", "-i", str(silent_video), "-i", str(voice_mp3), "-i", str(ambient_wav),
        "-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-t", f"{total_duration_sec:.2f}", "-movflags", "+faststart", str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Audio mux/loudnorm failed: {proc.stderr[-600:]}")


# ---------------------------------------------------------------------------
# Step F: Final Video Quality-Control Checklist (Rejects missing CTA!)
# ---------------------------------------------------------------------------

def verify_final_video_qa(
    ffmpeg_exe: str,
    final_mp4: Path,
    script: dict[str, Any],
    scenes: list[dict[str, Any]],
    blocked_uids_other_videos: set[str],
    cta_start_sec: float,
    style: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    qa_cfg = style["qa_requirements"]
    vid_cfg = style["video"]
    failures: list[str] = []

    if not final_mp4.exists():
        return False, ["Output MP4 file missing."], {}

    file_size = final_mp4.stat().st_size
    if file_size < qa_cfg["min_file_bytes"]:
        failures.append(f"MP4 too small ({file_size} bytes).")

    probe = subprocess.run([ffmpeg_exe, "-i", str(final_mp4)], capture_output=True, text=True)
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr)
    res_match = re.search(r"(\d{3,4})x(\d{3,4})", probe.stderr)
    has_audio = "Audio:" in probe.stderr

    duration_sec = (
        int(dur_match.group(1)) * 3600 + int(dur_match.group(2)) * 60 + float(dur_match.group(3))
        if dur_match else 0.0
    )
    width, height = (int(res_match.group(1)), int(res_match.group(2))) if res_match else (0, 0)
    if (width, height) != (vid_cfg["width"], vid_cfg["height"]):
        failures.append(f"Resolution {width}x{height} != {vid_cfg['width']}x{vid_cfg['height']}.")
    if not (vid_cfg["min_duration_sec"] <= duration_sec <= vid_cfg["max_duration_sec"]):
        failures.append(f"Duration {duration_sec:.1f}s outside [{vid_cfg['min_duration_sec']}, {vid_cfg['max_duration_sec']}]s.")
    if not has_audio:
        failures.append("Final MP4 has no audio track.")

    vol_proc = subprocess.run(
        [ffmpeg_exe, "-i", str(final_mp4), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    vol_match = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", vol_proc.stderr)
    mean_vol = float(vol_match.group(1)) if vol_match else -99.0
    if mean_vol < qa_cfg["min_mean_volume_db"]:
        failures.append(f"Audio track too quiet or silent ({mean_vol} dB).")

    cta_duration = round(duration_sec - cta_start_sec, 2)
    if not script.get("cta_narration") or not script.get("cta_visual_cue"):
        failures.append("Mandatory CTA missing from script.")
    if cta_duration < qa_cfg["min_cta_duration_sec"]:
        failures.append(f"Mandatory CTA duration {cta_duration}s < {qa_cfg['min_cta_duration_sec']}s.")

    used_uids = [sc.get("media_uid") for sc in scenes if sc.get("media_uid")]
    if len(used_uids) != len(set(used_uids)):
        failures.append("Duplicate stock clip detected inside the same Short.")
    overlap_other = [u for u in used_uids if u in blocked_uids_other_videos]
    if overlap_other:
        failures.append(f"Clip(s) already used in earlier Shorts: {overlap_other}.")

    metrics = {
        "file_bytes": file_size,
        "duration_sec": round(duration_sec, 2),
        "resolution": f"{width}x{height}",
        "scene_count": len(scenes),
        "unique_stock_clips": len(set(used_uids)),
        "ai_generated_scenes": sum(1 for sc in scenes if sc.get("is_ai_generated")),
        "mean_volume_db": mean_vol,
        "cta_start_sec": round(cta_start_sec, 2),
        "cta_duration_sec": cta_duration,
        "cta_verified": cta_duration >= qa_cfg["min_cta_duration_sec"],
    }
    return len(failures) == 0, failures, metrics


def load_used_media_ledger() -> dict[str, Any]:
    if USED_MEDIA_LEDGER_PATH.exists():
        return load_json(USED_MEDIA_LEDGER_PATH)
    return {"schema_version": "1.0", "brand": "MindToNebula", "used_clips": {}}


def run_phase5(limit: int, target_slug: str | None, skip_stock: bool, force: bool) -> int:
    load_dotenv(ROOT_DIR / ".env")
    style = load_json(STYLE_PATH)
    queue = load_json(QUEUE_PATH)
    videos_ready = load_json(VIDEOS_READY_PATH)
    media_ledger = load_used_media_ledger()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    existing_ready_slugs = {v["topic_slug"] for v in videos_ready["videos"]}

    if force and target_slug:
        candidates = [s for s in queue["scripts"] if s.get("topic_slug") == target_slug]
    elif force:
        candidates = list(queue["scripts"])
    else:
        candidates = [
            s for s in queue["scripts"]
            if s.get("status") == "ready_for_video_production" and s.get("topic_slug") not in existing_ready_slugs
        ]
        if target_slug:
            candidates = [s for s in candidates if s.get("topic_slug") == target_slug]

    if not candidates:
        print("No scripts queued to render. Use --force --limit 1 to re-render an existing Short.")
        return 0

    selected = candidates[:limit]
    produced_count = 0

    for idx, script in enumerate(selected, start=1):
        slug = script["topic_slug"]
        print(f"\n[{idx}/{len(selected)}] Producing Full-Bleed 9:16 Short: {script['youtube_title']} ({slug})")
        final_mp4 = OUTPUT_DIR / f"{slug}.mp4"

        used_clips_map = media_ledger.setdefault("used_clips", {})
        blocked_uids_other_videos = {
            uid for uid, meta in used_clips_map.items() if meta.get("topic_slug") != slug
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            voice_mp3, word_events, cta_start_sec = generate_narration_and_timings(script, style, tmp_dir)
            voice_dur = probe_audio_duration(ffmpeg_exe, voice_mp3)
            total_dur = max(voice_dur + 0.6, style["video"]["min_duration_sec"] + 0.3)
            if voice_dur > style["video"]["max_duration_sec"]:
                total_dur = voice_dur + 0.3

            scenes = plan_scene_timeline_and_queries(script, word_events, total_dur, cta_start_sec, style)
            print(f"  - TTS ready: {voice_dur:.1f}s -> {len(scenes)} spoken-aligned scenes (CTA @ {cta_start_sec:.1f}s)")
            scenes, attributions = resolve_scene_media(
                scenes,
                script.get("pillar_id", ""),
                slug=slug,
                skip_stock=skip_stock,
                blocked_uids_other_videos=blocked_uids_other_videos,
            )

            ambient_wav = tmp_dir / "ambient_sfx.wav"
            synthesize_ambient_and_sfx_wav(total_dur, [s["start_sec"] for s in scenes], cta_start_sec, ambient_wav)

            silent_mp4 = tmp_dir / "silent.mp4"
            print("  - Rendering full-bleed 1080x1920 30fps scenes + outlined captions...")
            render_fullbleed_short_to_ffmpeg(
                script=script,
                style=style,
                scenes=scenes,
                word_events=word_events,
                cta_start_sec=cta_start_sec,
                total_duration_sec=total_dur,
                ffmpeg_exe=ffmpeg_exe,
                silent_video_path=silent_mp4,
            )

            print("  - Mixing ambient soundtrack + SFX & normalizing (-14 LUFS)...")
            mux_and_normalize_audio(
                ffmpeg_exe=ffmpeg_exe,
                silent_video=silent_mp4,
                voice_mp3=voice_mp3,
                ambient_wav=ambient_wav,
                total_duration_sec=total_dur,
                final_mp4=final_mp4,
                style=style,
            )

        qa_ok, qa_failures, qa_metrics = verify_final_video_qa(
            ffmpeg_exe=ffmpeg_exe,
            final_mp4=final_mp4,
            script=script,
            scenes=scenes,
            blocked_uids_other_videos=blocked_uids_other_videos,
            cta_start_sec=cta_start_sec,
            style=style,
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        if qa_ok:
            script["status"] = "video_ready"
            # Replace prior clip ledger entries for this slug and persist new unique UIDs
            for stale_uid in [u for u, m in used_clips_map.items() if m.get("topic_slug") == slug]:
                del used_clips_map[stale_uid]
            for sc in scenes:
                if sc.get("media_uid"):
                    used_clips_map[sc["media_uid"]] = {
                        "topic_slug": slug,
                        "desc": sc.get("media_desc", ""),
                        "used_at": now_iso,
                    }

            videos_ready["videos"] = [v for v in videos_ready["videos"] if v["topic_slug"] != slug]
            videos_ready["videos"].append(
                {
                    "topic_slug": slug,
                    "pillar_id": script["pillar_id"],
                    "source_id": script["source_id"],
                    "source_url": script["source_url"],
                    "video_path": final_mp4.relative_to(ROOT_DIR).as_posix(),
                    "youtube_title": script["youtube_title"],
                    "youtube_description": script["youtube_description"],
                    "youtube_tags": script["youtube_tags"],
                    "requires_altered_ai_disclosure": script.get("requires_altered_ai_disclosure", False),
                    "media_attributions": attributions,
                    "used_media_uids": [sc["media_uid"] for sc in scenes if sc.get("media_uid")],
                    "video_qa_metrics": qa_metrics,
                    "status": "ready_for_upload",
                    "produced_at": now_iso,
                }
            )
            produced_count += 1
            print(
                f"  + VIDEO QA PASSED: {final_mp4.name} "
                f"({qa_metrics['duration_sec']}s, {qa_metrics['resolution']}, {qa_metrics['scene_count']} unique scenes, CTA={qa_metrics['cta_duration_sec']}s)"
            )
        else:
            script["status"] = "video_qa_failed"
            script["video_qa_failures"] = qa_failures
            print(f"  x VIDEO QA REJECTED: {'; '.join(qa_failures)}")

        save_json(QUEUE_PATH, queue)
        save_json(VIDEOS_READY_PATH, videos_ready)
        save_json(USED_MEDIA_LEDGER_PATH, media_ledger)

    print(f"\nCompleted Phase 5 run. Produced {produced_count}/{len(selected)} QA-passed Short(s).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 5 Full-Bleed Shorts Producer")
    parser.add_argument("--limit", type=int, default=1, help="Number of queued scripts to render")
    parser.add_argument("--slug", type=str, default=None, help="Optional specific topic_slug to render")
    parser.add_argument("--force", action="store_true", help="Re-render even if already marked video_ready")
    parser.add_argument(
        "--skip-stock",
        action="store_true",
        help="Use purely procedural motion graphics without fetching stock video or images",
    )
    args = parser.parse_args()
    return run_phase5(limit=args.limit, target_slug=args.slug, skip_stock=args.skip_stock, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
