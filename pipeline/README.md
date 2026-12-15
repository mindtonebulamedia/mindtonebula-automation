# MindToNebula — Automated Science Education Media Pipeline

> **Brand Promise:** *"Every Short reveals something extraordinary about the world, your body, or your mind — explained through real science."*

## Project Progress Log
- **Phase 1: Brand Research, Naming & Identity** — `DONE` (`MindToNebula`, `@MindToNebula`, `mindtonebula.com`)
- **Phase 2: New Gmail & YouTube Channel Creation** — `DONE` (`mindtonebulamedia@gmail.com`, isolated Brand Account)
- **Phase 3: Science Research & Content Strategy** — `DONE` (PubMed `efetch`, NASA RSS, OpenAlex/Crossref fallback, duplicate detector, source log)
- **Phase 4: AI Scriptwriting & Fact Verification Engine** — `DONE` (Dual-pass scriptwriter + ground-truth fact verifier, mandatory 3–5s CTA gate, 0–100 QA scoring)
- **Phase 5: Automated Shorts Video Production** — `DONE` (Free neural TTS + WordBoundary-aligned scenes, full-bleed 1080×1920 unique stock clips + Gemini semantic visual match judge, sound design, mandatory CTA & dedup QA)
- **Phase 6: Cloud Automation, YouTube Publishing, Free-Tier Quota Monitor & 60-Day GitHub Protection** — `DONE` (Isolated OAuth publisher, GitHub Actions twice-daily schedule + watchdog, Gmail SMTP alerts)
- **Phase 7: Monetization & Digital Business Strategy** — `DONE` (`docs/phase7_monetization_strategy.md` + GitHub Pages Branding)
- **Phase 8: Analytics, Optimization & 90-Day Growth** — `IN PROGRESS` (`src/phase8_weekly_analytics.py`, Sunday workflow, `docs/phase8_90day_growth_plan.md`)

## Operating Principles
1. **$0 Free-Tier Only:** No paid APIs, no auto-billing, no synthetic unverified claims.
2. **Primary Target Audience:** USA, UK, Canada, Australia (Natural American English).
3. **Publishing Cadence:** 2 original 45–60s Shorts daily (14/week, ~60/month).
4. **Source Integrity:** Every concept must map to a verifiable primary scientific source (NIH/PubMed, NASA, OpenAlex/Crossref peer-reviewed DOI, or accredited university research).

## Pipeline Quick Test (Phases 3–8)
```bash
cd pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Phase 3–5: Research, Script, Render
python3 src/phase3_topic_researcher.py --limit 4
python3 src/phase4_script_engine.py --limit 2
python3 src/phase5_video_producer.py --limit 1

# Phase 6 & 8: OAuth setup, Quota Watchdog, Email Test, Upload, Sunday Analytics
python3 src/youtube_auth_helper.py
python3 src/phase6_quota_monitor.py --send-alerts --dry-run
python3 src/phase6_notifier.py --test
python3 src/phase6_youtube_publisher.py --limit 1 --schedule
python3 src/phase8_weekly_analytics.py --dry-run
```
