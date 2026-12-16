#!/usr/bin/env python3
"""
MindToNebula — Phase 6: Automated YouTube Shorts Publisher
----------------------------------------------------------
Publishes QA-verified 9:16 Shorts from videos_ready.json to @MindToNebula via
YouTube Data API v3, enforcing:
- Strict MindToNebula channel lock (aborts if token belongs to any other channel)
- Hard 100% Free-Tier Quota Guard check before upload
- Mandatory CTA QA check
- selfDeclaredMadeForKids=False & containsSyntheticMedia disclosure
- Prime US/UK/CA/AU UTC scheduling slots (17:30 UTC & 23:30 UTC) or explicit privacy

Usage:
  python3 src/phase6_youtube_publisher.py --limit 1 --privacy private
  python3 src/phase6_youtube_publisher.py --limit 2 --schedule
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from phase6_quota_monitor import evaluate_quota_and_protection

ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEOS_READY_PATH = ROOT_DIR / "data" / "videos_ready.json"
PUBLISHED_LEDGER_PATH = ROOT_DIR / "data" / "published_ledger.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

DAILY_SLOTS_UTC = [(17, 30), (23, 30)]


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def log_youtube_quota(step_name: str, details: str = "") -> None:
    qlog = load_json(
        QUOTA_LOG_PATH,
        {"schema_version": "1.0", "brand": "MindToNebula", "events": []},
    )
    qlog.setdefault("events", []).append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase6_youtube_publisher",
            "step": step_name,
            "model": "youtube_data_api_v3",
            "details": details,
        }
    )
    save_json(QUOTA_LOG_PATH, qlog)


def get_youtube_credentials() -> Credentials:
    client_id = os.getenv("YOUTUBE_CLIENT_ID", "").strip()
    client_secret = os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip()

    if client_id and client_secret and refresh_token:
        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=client_id,
            client_secret=client_secret,
            scopes=SCOPES,
        )
        creds.refresh(Request())
        return creds

    token_rel = os.getenv("YOUTUBE_TOKEN_PATH", "secrets/youtube_token.json")
    token_path = (ROOT_DIR / token_rel).resolve()
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    raise RuntimeError(
        "YouTube OAuth credentials not found. Run `python src/youtube_auth_helper.py` locally "
        "or set YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, and YOUTUBE_REFRESH_TOKEN."
    )


def verify_mindtonebula_channel(youtube: Any) -> dict[str, str]:
    expected_handle = os.getenv("YOUTUBE_EXPECTED_CHANNEL_HANDLE", "@MindToNebula").strip().lower()
    resp = youtube.channels().list(part="snippet", mine=True).execute()
    log_youtube_quota("youtube_channels_list", "Verify MindToNebula channel identity")
    items = resp.get("items", [])
    if not items:
        raise RuntimeError("No YouTube channel returned for authenticated credentials.")

    ch = items[0]
    title = str(ch["snippet"].get("title", ""))
    custom_url = str(ch["snippet"].get("customUrl", "")).lower()
    if expected_handle and expected_handle not in custom_url and "mindtonebula" not in title.lower():
        raise RuntimeError(
            f"CHANNEL SAFETY LOCK TRIGGERED: Authenticated channel '{title}' ({custom_url}) "
            f"does not match '{expected_handle}'. Aborting upload."
        )
    return {"id": ch["id"], "title": title, "handle": ch["snippet"].get("customUrl", "")}


def pick_next_schedule_slots(existing_scheduled: set[str], count: int) -> list[str]:
    """Select upcoming 17:30 UTC / 23:30 UTC slots (>= 35 min in future) avoiding collisions."""
    now = datetime.now(timezone.utc)
    min_allowed = now + timedelta(minutes=35)
    slots: list[str] = []
    day_offset = 0
    while len(slots) < count and day_offset < 14:
        base_day = (now + timedelta(days=day_offset)).date()
        for hh, mm in DAILY_SLOTS_UTC:
            cand = datetime(base_day.year, base_day.month, base_day.day, hh, mm, 0, tzinfo=timezone.utc)
            iso_str = cand.strftime("%Y-%m-%dT%H:%M:%SZ")
            if cand >= min_allowed and iso_str not in existing_scheduled:
                slots.append(iso_str)
                existing_scheduled.add(iso_str)
                if len(slots) >= count:
                    break
        day_offset += 1
    return slots


def resolve_video_path(video_entry: dict[str, Any]) -> Path:
    rel = str(video_entry.get("video_path", "")).strip().replace("\\", "/")
    if rel:
        video_entry["video_path"] = rel
    return (ROOT_DIR / rel).resolve()


def upload_short(
    youtube: Any,
    video_entry: dict[str, Any],
    privacy: str,
    publish_at_utc: str | None,
) -> dict[str, Any]:
    mp4_path = resolve_video_path(video_entry)
    if not mp4_path.exists():
        raise FileNotFoundError(f"Video MP4 not found at {mp4_path}")

    qa = video_entry.get("video_qa_metrics", {})
    if not qa.get("cta_verified"):
        raise RuntimeError(f"CTA QA verification missing/failed for {video_entry['topic_slug']}")

    title = str(video_entry["youtube_title"]).strip()
    if len(title) > 100:
        title = title[:97].rsplit(" ", 1)[0] + "..."

    desc = str(video_entry["youtube_description"]).strip()
    if "#Shorts" not in desc:
        desc += "\n\n#Shorts"
    if video_entry.get("media_attributions"):
        attrs = ", ".join(video_entry["media_attributions"][:5])
        desc += f"\nVisual credits: {attrs}"

    tags = list(dict.fromkeys([str(t) for t in video_entry.get("youtube_tags", [])] + ["Shorts", "MindToNebula"]))[:20]

    status_block: dict[str, Any] = {
        "privacyStatus": "private" if publish_at_utc else privacy,
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": bool(video_entry.get("requires_altered_ai_disclosure", False)),
    }
    if publish_at_utc:
        status_block["publishAt"] = publish_at_utc

    body = {
        "snippet": {
            "title": title,
            "description": desc[:4900],
            "tags": tags,
            "categoryId": "28",  # Science & Technology
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en-US",
        },
        "status": status_block,
    }

    media = MediaFileUpload(str(mp4_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    log_youtube_quota("youtube_videos_insert", f"Uploaded {video_entry['topic_slug']} -> {response['id']}")
    return response


def run_phase6_publish(limit: int, privacy: str, use_schedule: bool, target_slug: str | None) -> int:
    load_dotenv(ROOT_DIR / ".env")
    quota_report = evaluate_quota_and_protection()
    if quota_report["stop_pipeline"]:
        print("x HARD STOP (100% Free-Tier limit reached). Aborting YouTube upload.")
        return 2

    videos_ready = load_json(VIDEOS_READY_PATH, {"videos": []})
    pub_ledger = load_json(PUBLISHED_LEDGER_PATH, {"schema_version": "1.0", "brand": "MindToNebula", "published": []})

    uploadable: list[dict[str, Any]] = []
    stale_marked = False
    for v in videos_ready.get("videos", []):
        if v.get("status") != "ready_for_upload":
            continue
        if target_slug and v.get("topic_slug") != target_slug:
            continue
        mp4_path = resolve_video_path(v)
        if not mp4_path.exists():
            v["status"] = "missing_local_mp4"
            v["missing_note"] = f"MP4 not found on current machine ({mp4_path.name}); skipped so newer renders can upload."
            stale_marked = True
            print(f"  ~ Skipping {v.get('topic_slug')}: MP4 not found locally ({mp4_path}); marked 'missing_local_mp4'.")
            continue
        uploadable.append(v)

    if stale_marked:
        save_json(VIDEOS_READY_PATH, videos_ready)

    if not uploadable:
        print("No uploadable Shorts with an existing local MP4 found in videos_ready.json.")
        return 1 if (target_slug or stale_marked) else 0

    selected = uploadable[:limit]
    creds = get_youtube_credentials()
    youtube = build("youtube", "v3", credentials=creds)
    channel = verify_mindtonebula_channel(youtube)
    print(f"Verified target channel: {channel['title']} ({channel['handle']}, ID={channel['id']})")

    existing_slots = {
        str(p.get("scheduled_publish_at_utc"))
        for p in pub_ledger.get("published", [])
        if p.get("scheduled_publish_at_utc")
    }
    slots = pick_next_schedule_slots(existing_slots, len(selected)) if use_schedule else [None] * len(selected)

    uploaded_count = 0
    for idx, (vid, slot_iso) in enumerate(zip(selected, slots), start=1):
        slug = vid["topic_slug"]
        print(f"\n[{idx}/{len(selected)}] Uploading Short: {vid['youtube_title']} (schedule={slot_iso or privacy})")
        try:
            res = upload_short(youtube, vid, privacy=privacy, publish_at_utc=slot_iso)
        except HttpError as exc:
            print(f"  x YouTube API error for {slug}: {exc}")
            continue

        yt_id = res["id"]
        yt_url = f"https://www.youtube.com/shorts/{yt_id}"
        now_iso = datetime.now(timezone.utc).isoformat()
        vid["status"] = "scheduled" if slot_iso else f"uploaded_{privacy}"
        vid["youtube_video_id"] = yt_id
        vid["youtube_url"] = yt_url
        vid["scheduled_publish_at_utc"] = slot_iso
        vid["uploaded_at_utc"] = now_iso

        pub_ledger.setdefault("published", []).append(
            {
                "topic_slug": slug,
                "pillar_id": vid["pillar_id"],
                "source_id": vid["source_id"],
                "source_url": vid["source_url"],
                "youtube_video_id": yt_id,
                "youtube_url": yt_url,
                "youtube_title": vid["youtube_title"],
                "privacy_status": res.get("status", {}).get("privacyStatus", privacy),
                "scheduled_publish_at_utc": slot_iso,
                "contains_synthetic_media": bool(vid.get("requires_altered_ai_disclosure", False)),
                "uploaded_at_utc": now_iso,
            }
        )
        uploaded_count += 1
        print(f"  + UPLOADED: {yt_url} (privacy={res.get('status', {}).get('privacyStatus')}, publishAt={slot_iso})")

        save_json(VIDEOS_READY_PATH, videos_ready)
        save_json(PUBLISHED_LEDGER_PATH, pub_ledger)

    print(f"\nCompleted Phase 6 upload run: {uploaded_count}/{len(selected)} Short(s) uploaded.")
    return 0 if uploaded_count == len(selected) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 6 YouTube Shorts Publisher")
    parser.add_argument("--limit", type=int, default=1, help="Max queued Shorts to upload")
    parser.add_argument("--slug", type=str, default=None, help="Optional single topic_slug to upload")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private", help="Privacy when --schedule is off")
    parser.add_argument("--schedule", action="store_true", help="Schedule at next 17:30 / 23:30 UTC prime feed slot")
    args = parser.parse_args()
    return run_phase6_publish(limit=args.limit, privacy=args.privacy, use_schedule=args.schedule, target_slug=args.slug)


if __name__ == "__main__":
    sys.exit(main())
