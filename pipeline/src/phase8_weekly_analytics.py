#!/usr/bin/env python3
"""
MindToNebula — Phase 8: Weekly YouTube Analytics Intelligence & Sunday Report Engine
------------------------------------------------------------------------------------
Queries real YouTube Analytics API v2 + YouTube Data API v3 data for @MindToNebula,
compares Week-over-Week (WoW), computes US/UK/CA/AU share, maps videos to the
4 science content pillars, exports CSV + JSON + Markdown reports (Google Sheets
ready), generates grounded AI topic recommendations, and emails the Sunday report
to mindtonebulamedia@gmail.com.

Usage:
  python3 src/phase8_weekly_analytics.py
  python3 src/phase8_weekly_analytics.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from phase6_notifier import send_email_alert
from phase6_youtube_publisher import get_youtube_credentials, verify_mindtonebula_channel

ROOT_DIR = Path(__file__).resolve().parent.parent
PILLARS_PATH = ROOT_DIR / "config" / "pillars.json"
PUBLISHED_LEDGER_PATH = ROOT_DIR / "data" / "published_ledger.json"
QUOTA_LOG_PATH = ROOT_DIR / "data" / "quota_usage_local.json"
QUOTA_REPORT_PATH = ROOT_DIR / "data" / "quota_report_latest.json"
REPORTS_DIR = ROOT_DIR / "data" / "reports"

TARGET_COUNTRIES = {"US": "United States", "GB": "United Kingdom", "CA": "Canada", "AU": "Australia"}


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def log_quota_call(phase: str, step: str, model: str, response: Any = None) -> None:
    qlog = load_json(QUOTA_LOG_PATH, {"schema_version": "1.0", "brand": "MindToNebula", "events": []})
    usage = getattr(response, "usage_metadata", None) if response else None
    qlog.setdefault("events", []).append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "step": step,
            "model": model,
            "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
            "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
            "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
        }
    )
    save_json(QUOTA_LOG_PATH, qlog)


def query_analytics_safe(
    yt_analytics: Any,
    start_date: str,
    end_date: str,
    metrics: str,
    dimensions: str | None = None,
    sort: str | None = None,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Query YouTube Analytics API v2, falling back cleanly if engagedViews is unsupported on empty channels."""
    kwargs: dict[str, Any] = {
        "ids": "channel==MINE",
        "startDate": start_date,
        "endDate": end_date,
        "metrics": metrics,
    }
    if dimensions:
        kwargs["dimensions"] = dimensions
    if sort:
        kwargs["sort"] = sort
    if max_results:
        kwargs["maxResults"] = max_results

    try:
        resp = yt_analytics.reports().query(**kwargs).execute()
        log_quota_call("phase8_weekly_analytics", f"yt_analytics_{dimensions or 'overview'}", "youtube_analytics_v2")
        return resp
    except HttpError:
        if "engagedViews" in metrics:
            kwargs["metrics"] = metrics.replace(",engagedViews", "").replace("engagedViews,", "")
            resp = yt_analytics.reports().query(**kwargs).execute()
            log_quota_call("phase8_weekly_analytics", f"yt_analytics_fallback_{dimensions or 'overview'}", "youtube_analytics_v2")
            return resp
        raise


def rows_to_dicts(resp: dict[str, Any]) -> list[dict[str, Any]]:
    headers = [h["name"] for h in resp.get("columnHeaders", [])]
    return [dict(zip(headers, row)) for row in resp.get("rows", [])]


def fetch_video_titles(youtube: Any, video_ids: list[str]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i : i + 50]
        if not chunk:
            continue
        res = youtube.videos().list(part="snippet", id=",".join(chunk)).execute()
        log_quota_call("phase8_weekly_analytics", "youtube_videos_list", "youtube_data_api_v3")
        for item in res.get("items", []):
            titles[item["id"]] = item.get("snippet", {}).get("title", item["id"])
    return titles


def compute_wow_delta(cur: float, prev: float) -> str:
    if prev == 0:
        return "N/A (no prior week data)" if cur == 0 else "+100%+ (new baseline)"
    pct = ((cur - prev) / prev) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def generate_ai_recommendations(
    overview_cur: dict[str, Any],
    pillar_summary: list[dict[str, Any]],
    geo_summary: dict[str, Any],
    top_videos: list[dict[str, Any]],
    pillars_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Generate grounded weekly optimization notes & 14 topic angles from real analytics only."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "summary": "GEMINI_API_KEY not configured; using deterministic pillar distribution.",
            "recommendations": [
                "Maintain 2 Shorts/day cadence across all 4 science pillars.",
                "Review Studio 'Viewed vs Swiped Away' for hooks with lowest 3-second retention.",
            ],
            "next_week_14_topics": [],
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        snapshot = {
            "overview_7d": overview_cur,
            "pillar_performance": pillar_summary,
            "target_geography_us_uk_ca_au": geo_summary,
            "top_videos": top_videos[:5],
            "pillar_targets": [
                {"id": p["id"], "name": p["name"], "target_share_percent": round(float(p.get("target_share", 0)) * 100)}
                for p in pillars_cfg.get("pillars", [])
            ],
        }
        prompt = (
            "You are the Analytics Strategist for MindToNebula (@MindToNebula), a science education YouTube Shorts channel.\n"
            "Analyze ONLY the real analytics data below (never invent numbers or claim metrics not present).\n"
            f"Analytics Snapshot JSON:\n{json.dumps(snapshot, ensure_ascii=False)}\n\n"
            "Return JSON with exact keys:\n"
            '- "summary": string (2-3 crisp sentences diagnosing real weekly performance; if views are 0/early-stage, say so honestly)\n'
            '- "recommendations": array of 4 specific, actionable Shorts hook/pacing/pillar improvements\n'
            '- "next_week_14_topics": array of 14 objects [{"pillar_id": "...", "working_title": "...", "hook_angle": "..."}] '
            "balanced roughly 35% brain_psychology, 30% human_body, 20% space_universe, 15% strange_science."
        )
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        log_quota_call("phase8_weekly_analytics", "weekly_ai_strategy", model_name, resp)
        parsed = json.loads((resp.text or "{}").strip())
        if isinstance(parsed, dict) and parsed.get("recommendations"):
            return parsed
    except Exception as exc:
        print(f"  ~ Gemini weekly strategy fallback: {exc}")

    return {
        "summary": "Real analytics retrieved cleanly; continue consistent daily Shorts output to build 7-day sample depth.",
        "recommendations": [
            "Audit opening 1-3 second visual & verbal pattern interrupts on lowest-retention Shorts.",
            "Keep 35/30/20/15 pillar mix and link top Shorts to a biweekly long-form compilation via Related Video.",
        ],
        "next_week_14_topics": [],
    }


def run_weekly_analytics(dry_run: bool = False) -> int:
    load_dotenv(ROOT_DIR / ".env")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    creds = get_youtube_credentials()
    youtube = build("youtube", "v3", credentials=creds)
    yt_analytics = build("youtubeAnalytics", "v2", credentials=creds)

    channel = verify_mindtonebula_channel(youtube)
    ch_stats_resp = youtube.channels().list(part="statistics", mine=True).execute()
    log_quota_call("phase8_weekly_analytics", "youtube_channel_stats", "youtube_data_api_v3")
    ch_stats = (ch_stats_resp.get("items") or [{}])[0].get("statistics", {})

    # YouTube Analytics API has a ~48h lag; use 7-day window ending 2 days ago
    today_utc = datetime.now(timezone.utc).date()
    cur_end = today_utc - timedelta(days=2)
    cur_start = cur_end - timedelta(days=6)
    prev_end = cur_start - timedelta(days=1)
    prev_start = prev_end - timedelta(days=6)

    base_metrics = "views,engagedViews,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,subscribersLost,likes,comments,shares"

    ov_cur_rows = rows_to_dicts(query_analytics_safe(yt_analytics, cur_start.isoformat(), cur_end.isoformat(), base_metrics))
    ov_prev_rows = rows_to_dicts(query_analytics_safe(yt_analytics, prev_start.isoformat(), prev_end.isoformat(), base_metrics))

    def norm_ov(rows: list[dict[str, Any]]) -> dict[str, Any]:
        r = rows[0] if rows else {}
        views = int(r.get("views", 0) or 0)
        engaged = r.get("engagedViews")
        engaged_rate = round((float(engaged) / views) * 100.0, 1) if (engaged is not None and views > 0) else None
        return {
            "views": views,
            "engaged_views": int(engaged) if engaged is not None else None,
            "engaged_view_rate_pct": engaged_rate,
            "swiped_away_exact_pct": "STUDIO_UI_CHECK_REQUIRED (not exposed by YouTube Analytics REST API)",
            "watch_time_minutes": round(float(r.get("estimatedMinutesWatched", 0) or 0), 1),
            "avg_view_duration_sec": round(float(r.get("averageViewDuration", 0) or 0), 1),
            "avg_view_percentage": round(float(r.get("averageViewPercentage", 0) or 0), 1),
            "subscribers_gained": int(r.get("subscribersGained", 0) or 0),
            "subscribers_lost": int(r.get("subscribersLost", 0) or 0),
            "net_subscribers": int(r.get("subscribersGained", 0) or 0) - int(r.get("subscribersLost", 0) or 0),
            "likes": int(r.get("likes", 0) or 0),
            "comments": int(r.get("comments", 0) or 0),
            "shares": int(r.get("shares", 0) or 0),
        }

    ov_cur = norm_ov(ov_cur_rows)
    ov_prev = norm_ov(ov_prev_rows)

    wow = {
        "views_delta": compute_wow_delta(ov_cur["views"], ov_prev["views"]),
        "watch_minutes_delta": compute_wow_delta(ov_cur["watch_time_minutes"], ov_prev["watch_time_minutes"]),
        "avg_view_pct_delta": compute_wow_delta(ov_cur["avg_view_percentage"], ov_prev["avg_view_percentage"]),
        "net_subs_delta": f"{ov_cur['net_subscribers'] - ov_prev['net_subscribers']:+d}",
    }

    # Per-video performance joined with content pillars
    vid_rows = rows_to_dicts(
        query_analytics_safe(
            yt_analytics,
            cur_start.isoformat(),
            cur_end.isoformat(),
            "views,engagedViews,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,likes,comments,shares",
            dimensions="video",
            sort="-views",
            max_results=50,
        )
    )
    pub_ledger = load_json(PUBLISHED_LEDGER_PATH, {"published": []})
    vid_meta_map = {p.get("youtube_video_id"): p for p in pub_ledger.get("published", []) if p.get("youtube_video_id")}
    api_titles = fetch_video_titles(youtube, [str(r["video"]) for r in vid_rows if r.get("video")])

    pillars_cfg = load_json(PILLARS_PATH, {"pillars": []})
    pillar_names = {p["id"]: p["name"] for p in pillars_cfg.get("pillars", [])}
    pillar_agg: dict[str, dict[str, Any]] = {
        pid: {"pillar_id": pid, "pillar_name": pname, "videos": 0, "views": 0, "watch_minutes": 0.0, "avg_view_pct_list": []}
        for pid, pname in pillar_names.items()
    }

    top_videos: list[dict[str, Any]] = []
    for vr in vid_rows:
        vid_id = str(vr.get("video", ""))
        meta = vid_meta_map.get(vid_id, {})
        pid = meta.get("pillar_id", "unmapped")
        v_views = int(vr.get("views", 0) or 0)
        v_watch = round(float(vr.get("estimatedMinutesWatched", 0) or 0), 1)
        v_pct = round(float(vr.get("averageViewPercentage", 0) or 0), 1)
        item = {
            "video_id": vid_id,
            "title": meta.get("youtube_title") or api_titles.get(vid_id, vid_id),
            "pillar_id": pid,
            "views": v_views,
            "engaged_views": vr.get("engagedViews"),
            "watch_time_minutes": v_watch,
            "avg_view_duration_sec": round(float(vr.get("averageViewDuration", 0) or 0), 1),
            "avg_view_percentage": v_pct,
            "likes": int(vr.get("likes", 0) or 0),
            "comments": int(vr.get("comments", 0) or 0),
            "shares": int(vr.get("shares", 0) or 0),
        }
        top_videos.append(item)
        if pid in pillar_agg:
            pillar_agg[pid]["videos"] += 1
            pillar_agg[pid]["views"] += v_views
            pillar_agg[pid]["watch_minutes"] += v_watch
            pillar_agg[pid]["avg_view_pct_list"].append(v_pct)

    pillar_summary: list[dict[str, Any]] = []
    for pa in pillar_agg.values():
        pcts = pa.pop("avg_view_pct_list")
        pa["watch_minutes"] = round(pa["watch_minutes"], 1)
        pa["avg_view_percentage"] = round(sum(pcts) / len(pcts), 1) if pcts else 0.0
        pillar_summary.append(pa)

    # Geography breakdown (US, UK, CA, AU focus)
    geo_rows = rows_to_dicts(
        query_analytics_safe(
            yt_analytics,
            cur_start.isoformat(),
            cur_end.isoformat(),
            "views,estimatedMinutesWatched",
            dimensions="country",
            sort="-views",
            max_results=25,
        )
    )
    total_geo_views = sum(int(g.get("views", 0) or 0) for g in geo_rows)
    target_breakdown: dict[str, dict[str, Any]] = {}
    target_views_sum = 0
    for code, cname in TARGET_COUNTRIES.items():
        match = next((g for g in geo_rows if g.get("country") == code), None)
        cv = int(match.get("views", 0) or 0) if match else 0
        target_views_sum += cv
        target_breakdown[code] = {
            "country": cname,
            "views": cv,
            "share_pct": round((cv / total_geo_views) * 100.0, 1) if total_geo_views > 0 else 0.0,
        }

    geo_summary = {
        "total_views_measured": total_geo_views,
        "tier1_combined_share_pct": round((target_views_sum / total_geo_views) * 100.0, 1) if total_geo_views > 0 else 0.0,
        "target_countries": target_breakdown,
        "top_other_countries": [
            {"country": g.get("country"), "views": int(g.get("views", 0) or 0)}
            for g in geo_rows
            if g.get("country") not in TARGET_COUNTRIES
        ][:5],
    }

    ai_insights = generate_ai_recommendations(ov_cur, pillar_summary, geo_summary, top_videos, pillars_cfg)
    quota_snapshot = load_json(QUOTA_REPORT_PATH, {"overall_status": "UNKNOWN"})

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "channel": channel,
        "lifetime_channel_stats": ch_stats,
        "period_current": {"start": cur_start.isoformat(), "end": cur_end.isoformat()},
        "period_previous": {"start": prev_start.isoformat(), "end": prev_end.isoformat()},
        "overview_current": ov_cur,
        "overview_previous": ov_prev,
        "week_over_week": wow,
        "geography_target_markets": geo_summary,
        "pillar_intelligence": pillar_summary,
        "top_videos": top_videos[:15],
        "ai_strategy": ai_insights,
        "free_tier_status": quota_snapshot.get("overall_status"),
    }

    # Save JSON + CSV (Google Sheets ready) + Markdown
    save_json(REPORTS_DIR / "weekly_analytics_latest.json", report_payload)

    csv_path = REPORTS_DIR / f"weekly_analytics_{today_utc.isoformat()}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["MindToNebula Weekly Analytics", f"{cur_start} to {cur_end}", f"Channel: {channel['title']}"])
        writer.writerow([])
        writer.writerow(["Metric", "Current 7d", "Previous 7d", "WoW Change"])
        writer.writerow(["Views", ov_cur["views"], ov_prev["views"], wow["views_delta"]])
        writer.writerow(["Engaged Views", ov_cur["engaged_views"], ov_prev["engaged_views"], "N/A"])
        writer.writerow(["Watch Time (min)", ov_cur["watch_time_minutes"], ov_prev["watch_time_minutes"], wow["watch_minutes_delta"]])
        writer.writerow(["Avg View %", ov_cur["avg_view_percentage"], ov_prev["avg_view_percentage"], wow["avg_view_pct_delta"]])
        writer.writerow(["Net Subscribers", ov_cur["net_subscribers"], ov_prev["net_subscribers"], wow["net_subs_delta"]])
        writer.writerow([])
        writer.writerow(["Video ID", "Title", "Pillar", "Views", "Engaged Views", "Watch Min", "Avg View %", "Likes", "Shares"])
        for tv in top_videos:
            writer.writerow([
                tv["video_id"], tv["title"], tv["pillar_id"], tv["views"],
                tv["engaged_views"], tv["watch_time_minutes"], tv["avg_view_percentage"],
                tv["likes"], tv["shares"],
            ])

    engaged_rate_str = (
        f"{ov_cur['engaged_view_rate_pct']}%"
        if ov_cur["engaged_view_rate_pct"] is not None
        else "N/A (0 views yet)"
    )
    md_lines = [
        f"# MindToNebula Weekly Analytics Report ({cur_start} to {cur_end})",
        f"- **Channel:** {channel['title']} ({channel['handle']}) | **Lifetime Subscribers:** {ch_stats.get('subscriberCount', '0')} | **Lifetime Views:** {ch_stats.get('viewCount', '0')}",
        f"- **Weekly Views:** {ov_cur['views']} (WoW: {wow['views_delta']}) | **Engaged Views:** {ov_cur['engaged_views']} | **Engaged Rate:** {engaged_rate_str}",
        f"- **Swiped Away %:** {ov_cur['swiped_away_exact_pct']}",
        f"- **Watch Time:** {ov_cur['watch_time_minutes']} min (WoW: {wow['watch_minutes_delta']}) | **Avg View %:** {ov_cur['avg_view_percentage']}%",
        f"- **US/UK/CA/AU Combined Share:** {geo_summary['tier1_combined_share_pct']}%",
        "",
        "## AI Strategic Summary",
        ai_insights.get("summary", ""),
        "",
        "## Actionable Recommendations",
    ] + [f"- {r}" for r in ai_insights.get("recommendations", [])]

    topics = ai_insights.get("next_week_14_topics", [])
    if topics:
        md_lines.append("")
        md_lines.append("## Next Week's 14 Suggested Science Topics")
        for idx_t, t in enumerate(topics, start=1):
            md_lines.append(f"{idx_t}. **[{t.get('pillar_id')}]** {t.get('working_title')} — *{t.get('hook_angle')}*")

    md_text = "\n".join(md_lines)
    (REPORTS_DIR / "weekly_analytics_latest.md").write_text(md_text, encoding="utf-8")

    # Send Sunday Report Email
    subj = f"[MindToNebula Sunday Report] {cur_start}..{cur_end} | {ov_cur['views']} views ({wow['views_delta']} WoW)"
    html_recs = "".join(f"<li>{html.escape(str(r))}</li>" for r in ai_insights.get("recommendations", []))
    html_topics = "".join(
        f"<li><b>[{html.escape(str(t.get('pillar_id')))}]</b> {html.escape(str(t.get('working_title')))}</li>"
        for t in topics[:14]
    ) or "<li>Continue automated Phase 3 weighted pillar harvesting.</li>"

    html_body = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:680px;margin:0 auto;color:#0f172a;">
      <h2 style="color:#0a0f1e;border-bottom:2px solid #f59e0b;padding-bottom:8px;">
        MindToNebula Sunday Analytics Intelligence
      </h2>
      <p><b>Window:</b> {cur_start} to {cur_end} (vs {prev_start} to {prev_end})<br>
         <b>Channel:</b> {html.escape(channel['title'])} ({html.escape(channel['handle'])})</p>
      <table style="border-collapse:collapse;width:100%;margin-bottom:16px;">
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Views (7d)</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{ov_cur['views']} ({html.escape(wow['views_delta'])})</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Engaged Views / Rate</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{ov_cur['engaged_views']} ({engaged_rate_str})</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Watch Time (min)</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{ov_cur['watch_time_minutes']} ({html.escape(wow['watch_minutes_delta'])})</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Avg View Duration / %</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{ov_cur['avg_view_duration_sec']}s / {ov_cur['avg_view_percentage']}%</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Net Subscribers (7d)</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{ov_cur['net_subscribers']} ({html.escape(wow['net_subs_delta'])})</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>US / UK / CA / AU Share</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{geo_summary['tier1_combined_share_pct']}%</td></tr>
        <tr><td style="padding:6px;border:1px solid #cbd5e1;"><b>Free-Tier Quota Health</b></td><td style="padding:6px;border:1px solid #cbd5e1;">{html.escape(str(quota_snapshot.get('overall_status')))}</td></tr>
      </table>
      <p style="font-size:12px;color:#64748b;"><b>Studio UI Note:</b> Exact 'Viewed vs Swiped Away %' requires manual check in YouTube Studio Analytics (not exposed via REST API).</p>
      <h3>Strategic Summary</h3>
      <p>{html.escape(str(ai_insights.get('summary', '')))}</p>
      <h3>Recommendations</h3>
      <ul>{html_recs}</ul>
      <h3>Next Week's 14 Topic Angles</h3>
      <ol>{html_topics}</ol>
      <p style="font-size:12px;color:#64748b;">CSV export saved at <code>pipeline/data/reports/{csv_path.name}</code> (import into Google Sheets anytime for $0).</p>
    </div>
    """

    print(md_text)
    send_email_alert(subj, md_text, html_body=html_body, dry_run=dry_run)
    print(f"\n+ Saved Sunday reports to {REPORTS_DIR}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MindToNebula Phase 8 Sunday YouTube Analytics Reporter")
    parser.add_argument("--dry-run", action="store_true", help="Print Sunday email preview without sending SMTP")
    args = parser.parse_args()
    return run_weekly_analytics(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
