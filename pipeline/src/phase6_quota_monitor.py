#!/usr/bin/env python3
"""
MindToNebula — Phase 6: Central Free-Tier, Quota Intelligence & 60-Day GitHub Protection
---------------------------------------------------------------------------------------
Tracks real local API usage, checks GitHub repository visibility, free-tier minutes
(private repos), 60-day scheduled-workflow inactivity risk, and triggers graduated
email alerts at 70% / 85% / 95% / 100% quota and 30 / 45 / 55 days inactivity.

Never auto-enables billing. Never fabricates unexposed cloud quotas.

Usage:
  python3 src/phase6_quota_monitor.py
  python3 src/phase6_quota_monitor.py --enforce-guard
  python3 src/phase6_quota_monitor.py --send-alerts
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from phase6_notifier import send_email_alert

ROOT_DIR = Path(__file__).resolve().parent.parent
LIMITS_PATH = ROOT_DIR / "config" / "quota_limits.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"
PUBLISHED_LEDGER_PATH = ROOT_DIR / "data" / "published_ledger.json"
REPORT_PATH = ROOT_DIR / "data" / "quota_report_latest.json"

USER_AGENT = "MindToNebulaQuotaWatchdog/1.0 (mailto:mindtonebulamedia@gmail.com)"


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def detect_github_repo() -> str:
    env_repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if env_repo and "/" in env_repo:
        return env_repo
    try:
        out = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"],
            cwd=str(ROOT_DIR.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if "github.com" in out:
            cleaned = out.rstrip("/").removesuffix(".git")
            parts = cleaned.replace(":", "/").split("github.com/")[-1].split("/")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
    except Exception:
        pass
    return ""


def inspect_github_health(repo: str, limits: dict[str, Any]) -> dict[str, Any]:
    """Check GitHub repo visibility, commit recency, disabled workflows, and 60-day risk."""
    if not repo:
        return {
            "status": "NOT_CONFIGURED_LOCAL_ONLY",
            "repo": None,
            "visibility": os.getenv("REPO_VISIBILITY", "unknown"),
            "days_since_last_commit": None,
            "disabled_workflows": [],
            "monthly_runs_count": None,
            "note": "Set GITHUB_REPOSITORY (owner/repo) or push to GitHub to enable live REST API checks.",
        }

    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    info: dict[str, Any] = {
        "status": "OK",
        "repo": repo,
        "visibility": os.getenv("REPO_VISIBILITY", "unknown"),
        "days_since_last_commit": None,
        "disabled_workflows": [],
        "monthly_runs_count": 0,
        "estimated_monthly_minutes": 0.0,
    }

    try:
        r_repo = requests.get(f"https://api.github.com/repos/{repo}", headers=headers, timeout=15)
        if r_repo.ok:
            rj = r_repo.json()
            info["visibility"] = "private" if rj.get("private") else "public"
        elif r_repo.status_code in (401, 403, 404):
            info["status"] = f"GITHUB_API_HTTP_{r_repo.status_code}"
            info["note"] = "Private repo requires GITHUB_TOKEN with repo/actions read access."
            return info

        r_commits = requests.get(f"https://api.github.com/repos/{repo}/commits?per_page=1", headers=headers, timeout=15)
        if r_commits.ok and r_commits.json():
            c_date_str = r_commits.json()[0]["commit"]["committer"]["date"]
            c_dt = datetime.fromisoformat(c_date_str.replace("Z", "+00:00"))
            days_idle = round((datetime.now(timezone.utc) - c_dt).total_seconds() / 86400.0, 1)
            info["days_since_last_commit"] = days_idle
            info["last_commit_utc"] = c_date_str

        r_wf = requests.get(f"https://api.github.com/repos/{repo}/actions/workflows", headers=headers, timeout=15)
        if r_wf.ok:
            for wf in r_wf.json().get("workflows", []):
                if wf.get("state") in ("disabled_inactivity", "disabled_manually"):
                    info["disabled_workflows"].append({"name": wf.get("name"), "state": wf.get("state")})

        month_prefix = datetime.now(timezone.utc).strftime("%Y-%m")
        r_runs = requests.get(f"https://api.github.com/repos/{repo}/actions/runs?per_page=100", headers=headers, timeout=15)
        if r_runs.ok:
            runs = [
                run for run in r_runs.json().get("workflow_runs", [])
                if str(run.get("created_at", "")).startswith(month_prefix)
            ]
            info["monthly_runs_count"] = len(runs)
            per_min = limits["services"]["github_actions_private_repo"]["estimated_minutes_per_short"]
            info["estimated_monthly_minutes"] = round(len(runs) * per_min, 1)
    except Exception as exc:
        info["status"] = "GITHUB_CHECK_ERROR"
        info["note"] = str(exc)

    return info


def classify_percent(pct: float, thresholds: dict[str, int]) -> str:
    if pct >= thresholds["hard_stop"]:
        return "STOP_100"
    if pct >= thresholds["critical"]:
        return "CRITICAL_95"
    if pct >= thresholds["urgent"]:
        return "URGENT_85"
    if pct >= thresholds["warning"]:
        return "WARNING_70"
    return "OK"


def evaluate_quota_and_protection() -> dict[str, Any]:
    load_dotenv(ROOT_DIR / ".env")
    limits = load_json(LIMITS_PATH, {})
    qlog = load_json(QUOTA_LOG_PATH, {"events": []})
    pub_ledger = load_json(PUBLISHED_LEDGER_PATH, {"published": []})

    now = datetime.now(timezone.utc)
    today_prefix = now.date().isoformat()
    month_prefix = now.strftime("%Y-%m")
    thresholds = limits["alert_thresholds_percent"]

    events = qlog.get("events", [])
    gemini_today = [
        e for e in events
        if str(e.get("timestamp_utc", "")).startswith(today_prefix)
        and "gemini" in str(e.get("model", "")).lower()
    ]
    gemini_month = [
        e for e in events
        if str(e.get("timestamp_utc", "")).startswith(month_prefix)
        and "gemini" in str(e.get("model", "")).lower()
    ]
    yt_upload_today = [
        e for e in events
        if str(e.get("timestamp_utc", "")).startswith(today_prefix)
        and e.get("step") == "youtube_videos_insert"
    ]
    yt_general_today = [
        e for e in events
        if str(e.get("timestamp_utc", "")).startswith(today_prefix)
        and str(e.get("phase", "")).startswith("phase6_youtube")
    ]
    smtp_today = [
        e for e in events
        if str(e.get("timestamp_utc", "")).startswith(today_prefix)
        and e.get("step") == "gmail_smtp_send"
    ]

    uploads_today_count = max(
        len(yt_upload_today),
        len([p for p in pub_ledger.get("published", []) if str(p.get("uploaded_at_utc", "")).startswith(today_prefix)]),
    )

    yt_up_limit = limits["services"]["youtube_data_api_uploads"]["daily_limit"]
    yt_up_pct = round((uploads_today_count / max(yt_up_limit, 1)) * 100.0, 2)

    yt_gen_units = len(yt_general_today) * 3
    yt_gen_limit = limits["services"]["youtube_data_api_general"]["daily_limit"]
    yt_gen_pct = round((yt_gen_units / max(yt_gen_limit, 1)) * 100.0, 2)

    gem_ref_limit = limits["services"]["gemini_api_free_tier"]["daily_reference_limit"]
    gem_pct = round((len(gemini_today) / max(gem_ref_limit, 1)) * 100.0, 2)

    smtp_limit = limits["services"]["gmail_smtp_alerts"]["daily_limit"]
    smtp_pct = round((len(smtp_today) / max(smtp_limit, 1)) * 100.0, 2)

    repo = detect_github_repo()
    gh_health = inspect_github_health(repo, limits)

    gh_pct = 0.0
    if gh_health.get("visibility") == "private" and gh_health.get("estimated_monthly_minutes") is not None:
        gh_limit = limits["services"]["github_actions_private_repo"]["monthly_limit"]
        gh_pct = round((gh_health["estimated_monthly_minutes"] / max(gh_limit, 1)) * 100.0, 2)

    alerts: list[dict[str, str]] = []
    stop_pipeline = False

    checks = [
        ("youtube_uploads", "YouTube Daily Upload Calls", uploads_today_count, yt_up_limit, yt_up_pct),
        ("youtube_general", "YouTube General API Units (est)", yt_gen_units, yt_gen_limit, yt_gen_pct),
        ("gemini_local_ref", "Gemini Local Tracked Requests Today (MANUAL CHECK IN AI STUDIO REQUIRED)", len(gemini_today), gem_ref_limit, gem_pct),
        ("gmail_smtp", "Gmail SMTP Emails Today", len(smtp_today), smtp_limit, smtp_pct),
    ]
    if gh_health.get("visibility") == "private":
        checks.append((
            "github_minutes",
            "GitHub Actions Private Repo Minutes/Mo (est)",
            gh_health.get("estimated_monthly_minutes", 0),
            limits["services"]["github_actions_private_repo"]["monthly_limit"],
            gh_pct,
        ))

    for key, label, used, cap, pct in checks:
        sev = classify_percent(pct, thresholds)
        if sev != "OK":
            alerts.append({
                "alert_key": f"{key}_{sev}",
                "severity": sev,
                "message": f"{label}: {used}/{cap} ({pct}%).",
            })
        if sev == "STOP_100":
            stop_pipeline = True

    # GitHub 60-day inactivity protection check (especially vital for public repos!)
    days_idle = gh_health.get("days_since_last_commit")
    if days_idle is not None:
        for d in sorted(limits["github_inactivity_protection"]["alert_days"], reverse=True):
            if days_idle >= d:
                sev = "CRITICAL_55D" if d >= 55 else ("URGENT_45D" if d >= 45 else "WARNING_30D")
                alerts.append({
                    "alert_key": f"github_inactivity_{d}d",
                    "severity": sev,
                    "message": (
                        f"GitHub 60-Day Protection: {days_idle} days since last commit in {repo}. "
                        f"GitHub disables scheduled workflows on public repos after 60 days of inactivity!"
                    ),
                })
                break

    for wf in gh_health.get("disabled_workflows", []):
        alerts.append({
            "alert_key": f"github_wf_disabled_{wf['name']}",
            "severity": "CRITICAL_DISABLED",
            "message": f"GitHub workflow '{wf['name']}' is disabled ({wf['state']}). Re-enable in GitHub Actions tab!",
        })

    overall_status = "STOP_100" if stop_pipeline else (alerts[0]["severity"] if alerts else "HEALTHY_0_DOLLAR")

    report = {
        "generated_at_utc": now.isoformat(),
        "brand": "MindToNebula",
        "billing_policy": "STRICT_FREE_TIER_ONLY_NO_AUTO_BILLING",
        "overall_status": overall_status,
        "stop_pipeline": stop_pipeline,
        "tracked_usage": {
            "gemini_requests_today_local": len(gemini_today),
            "gemini_requests_month_local": len(gemini_month),
            "gemini_live_upstream_status": "MANUAL CHECK REQUIRED in https://aistudio.google.com/usage",
            "youtube_uploads_today": uploads_today_count,
            "youtube_uploads_daily_limit": yt_up_limit,
            "youtube_general_units_today_est": yt_gen_units,
            "youtube_general_daily_limit": yt_gen_limit,
            "gmail_emails_today": len(smtp_today),
            "gmail_daily_limit": smtp_limit,
        },
        "projected_monthly_60_shorts": {
            "youtube_upload_calls": 60,
            "gemini_requests_est": 360,
            "github_actions_minutes_est": 210.0,
            "verdict": "Well within $0 free-tier limits when running 2 Shorts/day.",
        },
        "github_health": gh_health,
        "active_alerts": alerts,
    }
    save_json(REPORT_PATH, report)
    return report


def dispatch_alerts(report: dict[str, Any], dry_run: bool = False) -> None:
    for al in report.get("active_alerts", []):
        subj = f"[MindToNebula ALERT - {al['severity']}] {al['message'][:60]}"
        body = (
            f"MindToNebula Free-Tier & Workflow Watchdog Alert\n"
            f"Severity: {al['severity']}\n"
            f"Details: {al['message']}\n\n"
            f"Policy: Never enable paid auto-billing. Verify live Gemini free-tier usage manually at "
            f"https://aistudio.google.com/usage.\n"
        )
        send_email_alert(
            subject=subj,
            plain_body=body,
            alert_key=al["alert_key"],
            severity=al["severity"],
            dry_run=dry_run,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 6 Quota & 60-Day Watchdog")
    parser.add_argument("--send-alerts", action="store_true", help="Send deduplicated email alerts for warnings")
    parser.add_argument("--enforce-guard", action="store_true", help="Exit non-zero (code 2) if 100% stop threshold hit")
    parser.add_argument("--dry-run", action="store_true", help="Preview alert emails without SMTP")
    args = parser.parse_args()

    report = evaluate_quota_and_protection()
    print(f"\n=== MindToNebula Free-Tier & 60-Day Watchdog ({report['overall_status']}) ===")
    tu = report["tracked_usage"]
    gh = report["github_health"]
    print(f"  - YouTube Uploads Today : {tu['youtube_uploads_today']} / {tu['youtube_uploads_daily_limit']}")
    print(f"  - YouTube General Units : ~{tu['youtube_general_units_today_est']} / {tu['youtube_general_daily_limit']}")
    print(f"  - Gemini Requests Today : {tu['gemini_requests_today_local']} local (Month: {tu['gemini_requests_month_local']}) -> {tu['gemini_live_upstream_status']}")
    print(f"  - Gmail Alerts Today    : {tu['gmail_emails_today']} / {tu['gmail_daily_limit']}")
    print(f"  - GitHub Repo Health    : repo={gh.get('repo')} | visibility={gh.get('visibility')} | days_since_commit={gh.get('days_since_last_commit')}")

    if report["active_alerts"]:
        print("  ! Active Alerts:")
        for al in report["active_alerts"]:
            print(f"    * [{al['severity']}] {al['message']}")
    else:
        print("  + All tracked free-tier budgets & GitHub workflows healthy.")

    if args.send_alerts and report["active_alerts"]:
        dispatch_alerts(report, dry_run=args.dry_run)

    if args.enforce_guard and report["stop_pipeline"]:
        print("  x HARD STOP (100% threshold reached): Halting pipeline to protect $0 free-tier policy.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
