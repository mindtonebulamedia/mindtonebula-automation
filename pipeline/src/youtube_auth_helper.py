#!/usr/bin/env python3
"""
MindToNebula — Phase 6: One-Time Isolated YouTube OAuth 2.0 Helper
------------------------------------------------------------------
Run locally ONCE on Windows/Mac/Linux using the OAuth Desktop client JSON
from MindToNebula's isolated Google Cloud project (mindtonebulamedia@gmail.com).
Select ONLY the MindToNebula (@MindToNebula) Brand Account channel during login.

Outputs:
- Saves secrets/youtube_token.json (gitignored) for local publishing & analytics
- Prints YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN for GitHub Secrets

Usage:
  python3 src/youtube_auth_helper.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

ROOT_DIR = Path(__file__).resolve().parent.parent
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    secrets_rel = os.getenv("YOUTUBE_CLIENT_SECRETS_PATH", "secrets/youtube_client_secret.json")
    token_rel = os.getenv("YOUTUBE_TOKEN_PATH", "secrets/youtube_token.json")
    expected_handle = os.getenv("YOUTUBE_EXPECTED_CHANNEL_HANDLE", "@MindToNebula").strip().lower()

    secrets_path = (ROOT_DIR / secrets_rel).resolve()
    token_path = (ROOT_DIR / token_rel).resolve()

    if not secrets_path.exists():
        print(f"ERROR: OAuth client JSON not found at: {secrets_path}")
        print("Place your downloaded Google Cloud OAuth Desktop JSON at pipeline/secrets/youtube_client_secret.json and retry.")
        return 1

    flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    youtube = build("youtube", "v3", credentials=creds)
    resp = youtube.channels().list(part="snippet,statistics", mine=True).execute()
    items = resp.get("items", [])
    if not items:
        print("ERROR: No YouTube channel found on the authenticated Google account.")
        return 1

    ch = items[0]
    snip = ch.get("snippet", {})
    title = snip.get("title", "")
    custom_url = str(snip.get("customUrl", "")).lower()
    ch_id = ch.get("id", "")

    print("\nAuthenticated YouTube Channel:")
    print(f"  - Title      : {title}")
    print(f"  - Handle     : {snip.get('customUrl', '(none)')}")
    print(f"  - Channel ID : {ch_id}")

    if expected_handle and expected_handle not in custom_url and "mindtonebula" not in title.lower():
        print(
            f"\nSAFETY STOP: Authenticated channel '{title}' ({custom_url}) does NOT match "
            f"expected '{expected_handle}'. Refusing to save token to prevent cross-channel uploads!"
        )
        return 1

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    print(f"\n+ Saved local OAuth token cleanly (gitignored): {token_path}")

    token_data = json.loads(creds.to_json())
    print("\n=== Copy These 3 Values Into GitHub Repository Secrets ===")
    print(f"YOUTUBE_CLIENT_ID     = {token_data.get('client_id', '')}")
    print(f"YOUTUBE_CLIENT_SECRET = {token_data.get('client_secret', '')}")
    print(f"YOUTUBE_REFRESH_TOKEN = {token_data.get('refresh_token', '')}")
    print("==========================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
