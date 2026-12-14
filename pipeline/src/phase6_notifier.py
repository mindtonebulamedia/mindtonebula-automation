#!/usr/bin/env python3
"""
MindToNebula — Phase 6: Free Gmail SMTP Alert & Daily Production Report System
-------------------------------------------------------------------------------
Sends deduplicated threshold alerts, 60-day GitHub inactivity warnings, daily
production/upload summaries, and test verification emails to mindtonebulamedia@gmail.com.

Usage:
  python3 src/phase6_notifier.py --test
  python3 src/phase6_notifier.py --daily-summary
  python3 src/phase6_notifier.py --test --dry-run
"""

from __future__ import annotations

import argparse
import html
import json
import os
import smtplib
import sys
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ALERT_HISTORY_PATH = ROOT_DIR / "data" / "alert_history.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"
VIDEOS_READY_PATH = ROOT_DIR / "data" / "videos_ready.json"
PUBLISHED_LEDGER_PATH = ROOT_DIR / "data" / "published_ledger.json"
QUOTA_REPORT_PATH = ROOT_DIR / "data" / "quota_report_latest.json"


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def record_email_quota_event() -> None:
    qlog = load_json(
        QUOTA_LOG_PATH,
        {"schema_version": "1.0", "brand": "MindToNebula", "events": []},
    )
    qlog.setdefault("events", []).append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase6_notifier",
            "step": "gmail_smtp_send",
            "model": "gmail_smtp_free",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
    )
    save_json(QUOTA_LOG_PATH, qlog)


def already_sent_today(alert_key: str) -> bool:
    history = load_json(
        ALERT_HISTORY_PATH,
        {"schema_version": "1.0", "brand": "MindToNebula", "sent_alerts": []},
    )
    today_utc = datetime.now(timezone.utc).date().isoformat()
    for entry in history.get("sent_alerts", []):
        if entry.get("alert_key") == alert_key and str(entry.get("sent_at_utc", "")).startswith(today_utc):
            return True
    return False


def mark_alert_sent(alert_key: str, severity: str, subject: str) -> None:
    history = load_json(
        ALERT_HISTORY_PATH,
        {"schema_version": "1.0", "brand": "MindToNebula", "sent_alerts": []},
    )
    history.setdefault("sent_alerts", []).append(
        {
            "alert_key": alert_key,
            "severity": severity,
            "subject": subject,
            "sent_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    history["sent_alerts"] = history["sent_alerts"][-200:]
    save_json(ALERT_HISTORY_PATH, history)


def send_email_alert(
    subject: str,
    plain_body: str,
    html_body: str | None = None,
    alert_key: str | None = None,
    severity: str = "INFO",
    dry_run: bool = False,
) -> bool:
    """Send an email via Gmail SMTP SSL (free 500/day limit) with daily alert deduplication."""
    load_dotenv(ROOT_DIR / ".env")
    if alert_key and already_sent_today(alert_key):
        print(f"  - Alert skipped (already sent today): {alert_key}")
        return False

    to_email = os.getenv("ALERT_EMAIL_TO", "mindtonebulamedia@gmail.com").strip()
    smtp_user = os.getenv("SMTP_USER", to_email).strip()
    smtp_pass = os.getenv("SMTP_APP_PASSWORD", "").strip()

    if dry_run or not smtp_pass:
        mode = "DRY-RUN" if dry_run else "SMTP_APP_PASSWORD NOT SET"
        print(f"\n[{mode}] Email Preview -> To: {to_email}")
        print(f"Subject: {subject}")
        print(plain_body)
        return False

    msg = EmailMessage()
    msg["From"] = f"MindToNebula Ops <{smtp_user}>"
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(plain_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=25) as server:
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)

    record_email_quota_event()
    if alert_key:
        mark_alert_sent(alert_key, severity, subject)
    print(f"  + Email sent to {to_email}: {subject}")
    return True


def build_daily_summary_content() -> tuple[str, str, str]:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ready_data = load_json(VIDEOS_READY_PATH, {"videos": []})
    pub_data = load_json(PUBLISHED_LEDGER_PATH, {"published": []})
    quota_rep = load_json(QUOTA_REPORT_PATH, {})

    today_prefix = datetime.now(timezone.utc).date().isoformat()
    today_pubs = [p for p in pub_data.get("published", []) if str(p.get("uploaded_at_utc", "")).startswith(today_prefix)]
    queued_ready = [v for v in ready_data.get("videos", []) if v.get("status") == "ready_for_upload"]

    overall_status = quota_rep.get("overall_status", "UNKNOWN (run quota monitor first)")
    active_alerts = quota_rep.get("active_alerts", [])

    lines = [
        f"MindToNebula Daily Production & Quota Summary ({now_str})",
        "=" * 62,
        f"Uploads Today: {len(today_pubs)}",
        f"Shorts Waiting in Queue (ready_for_upload): {len(queued_ready)}",
        f"Free-Tier & GitHub Health Status: {overall_status}",
        "",
        "Today's Uploaded/Scheduled Shorts:",
    ]
    if today_pubs:
        for p in today_pubs:
            lines.append(
                f"  - {p.get('youtube_title')} | status={p.get('privacy_status')} "
                f"| publishAt={p.get('scheduled_publish_at_utc', 'immediate')} | {p.get('youtube_url')}"
            )
    else:
        lines.append("  - None uploaded yet today.")

    lines.append("")
    lines.append("Active Warnings / Alerts:")
    if active_alerts:
        for al in active_alerts:
            lines.append(f"  - [{al.get('severity')}] {al.get('message')}")
    else:
        lines.append("  - None. All monitored free-tier resources are healthy.")

    plain_body = "\n".join(lines)
    html_rows = "".join(
        f"<li><b>{html.escape(str(p.get('youtube_title')))}</b> "
        f"({html.escape(str(p.get('privacy_status')))}) — "
        f"<a href='{html.escape(str(p.get('youtube_url')))}'>{html.escape(str(p.get('youtube_url')))}</a></li>"
        for p in today_pubs
    ) or "<li>None uploaded yet today.</li>"
    alert_rows = "".join(
        f"<li><b>[{html.escape(str(al.get('severity')))}]</b> {html.escape(str(al.get('message')))}</li>"
        for al in active_alerts
    ) or "<li>None. All monitored free-tier resources are healthy.</li>"

    html_body = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:640px;margin:0 auto;color:#0f172a;">
      <h2 style="color:#0a0f1e;border-bottom:2px solid #38bdf8;padding-bottom:8px;">
        MindToNebula Daily Ops Report
      </h2>
      <p><b>Timestamp:</b> {html.escape(now_str)}<br>
         <b>Uploads Today:</b> {len(today_pubs)}<br>
         <b>Queued Ready to Upload:</b> {len(queued_ready)}<br>
         <b>Free-Tier Status:</b> {html.escape(str(overall_status))}</p>
      <h3>Today's Shorts</h3>
      <ul>{html_rows}</ul>
      <h3>Alerts</h3>
      <ul>{alert_rows}</ul>
      <p style="font-size:12px;color:#64748b;">Reminder: Gemini free-tier console quota requires manual check in Google AI Studio -> Usage &amp; Billing.</p>
    </div>
    """
    subject = f"[MindToNebula] Daily Report ({len(today_pubs)} uploaded, status: {overall_status})"
    return subject, plain_body, html_body


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 6 Gmail SMTP Notifier")
    parser.add_argument("--test", action="store_true", help="Send test verification email to ALERT_EMAIL_TO")
    parser.add_argument("--daily-summary", action="store_true", help="Send daily production & quota summary email")
    parser.add_argument("--dry-run", action="store_true", help="Print email preview without connecting to SMTP")
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    if args.test:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        subj = "[MindToNebula] Test Email Verification (Phase 6 Alert System)"
        body = (
            f"Hello MindToNebula Team,\n\n"
            f"This is a verified test alert from your Phase 6 Free-Tier Automation & Quota Watchdog ({now_str}).\n"
            f"Future threshold alerts (70% Warning / 85% Urgent / 95% Critical / 100% Stop), "
            f"60-day GitHub inactivity warnings (30/45/55 days), daily summaries, and Sunday analytics reports "
            f"will be delivered to this inbox.\n"
        )
        ok = send_email_alert(subj, body, dry_run=args.dry_run)
        if not ok and not args.dry_run and not os.getenv("SMTP_APP_PASSWORD"):
            print("\nAction required: Set SMTP_APP_PASSWORD in pipeline/.env (Google App Password) and re-run --test.")
            return 1
        return 0

    if args.daily_summary:
        subj, plain, html_b = build_daily_summary_content()
        send_email_alert(subj, plain, html_body=html_b, dry_run=args.dry_run)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
