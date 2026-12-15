# MindToNebula (`@MindToNebula`) — Phase 7: Monetization & Digital Business Strategy

> **Policy Disclaimer:** No revenue figures are guaranteed. All income depends on audience retention, geography (USA, UK, Canada, Australia), advertiser demand, and strict adherence to YouTube Partner Program (YPP) and FTC disclosure rules.

---

## 1. YouTube Partner Program (YPP) Eligibility & Timing Advantage

### Tier 1 — Early Access (Fan Funding & Shopping)
* **Requirements:** **500 subscribers** + **3 valid public uploads in 90 days** + **3 million** public Shorts views in 90 days *(or 3,000 long-form watch hours in 12 months)*.
* **Unlocks:** Channel Memberships, Super Thanks, YouTube Shopping (does **not** include Shorts feed ad revenue).

### Tier 2 — Full Ad Revenue Sharing (Shorts Feed Ads + Long-Form Ads + YouTube Premium)
* **Current Requirements:** **1,000 subscribers** + **10 million** public Shorts views in 90 days *(or **4,000 long-form watch hours** in 12 months)*.
* **Important 2027 Threshold Notice:** YouTube has announced that starting **February 1, 2027**, the view/watch-hour threshold for new applicants entering the full ad-revenue tier increases to **20M Shorts views / 8,000 watch hours**. Pushing consistently in 2026 — and adding a weekly 8–10 minute deep-dive video — is the highest-leverage path to qualify under the current **10M Shorts views / 4,000 watch-hour** rules.

### Baseline Account Requirements
* 2-Step Verification active on `mindtonebulamedia@gmail.com` (completed).
* Active **Advanced Features** enabled on YouTube Studio.
* Zero active Community Guidelines strikes.
* One linked **Google AdSense** account (created only once approaching YPP eligibility).

---

## 2. Passing YouTube's "Inauthentic Content" Policy (July 2025 Rule)

YouTube explicitly allows AI-assisted scripts and clean neural voiceovers **when each video delivers distinct educational value and avoids cookie-cutter "AI slop" templates**.

### How MindToNebula Stays Policy-Compliant
1. **Unique Primary Sources Every Video:** `topics_ledger.json` + `source_log.json` tie each Short to a real, distinct NIH/PubMed paper, NASA release, or peer-reviewed DOI — never recycled trivia lists.
2. **Zero Clip Repetition:** `used_media_ledger.json` blocks reusing stock clips within or across Shorts, and Gemini aligns every ~4s visual beat to the spoken line.
3. **Avoid Template Fatigue (Human Editorial Layer):**
   * Once per week, review queued scripts in `scripts_queue.json` and vary opening structures, pacing, or visual angles.
   * **Never** publish medical diagnosis/treatment advice (Phase 4 Fact Auditor enforces educational-mechanism framing only).
4. **Transparent AI Labeling (`containsSyntheticMedia`):** Labeling realistic altered/synthetic visuals does **not** hurt monetization or feed distribution; failing to disclose realistic synthetic scenes does risk penalties.

---

## 3. Five-Stream Business Model for MindToNebula (Ordered by Execution Stage)

### Stream 1: Shorts-to-Long-Form Funnel ("Related Video" Bridge) — *Highest ROI*
* **Why:** Shorts build fast discovery and subscribers in US/UK/CA/AU, while 6–12 minute science deep-dives (e.g., *"The Complete Science of How Your Gut Controls Your Mood"* combining 4–5 peer-reviewed studies) build **4,000 watch hours** cleanly and earn significantly higher ad RPM than Shorts alone.
* **Action:** Publish 1 long-form compilation/deep-dive per 2 weeks once you have 15+ Shorts live, and link every matching Short to it via YouTube Studio's **Related Video** link.

### Stream 2: YouTube Partner Program (Shorts Feed Ads + Long-Form Ads + Premium)
* **Shorts Ad Pool Mechanics:** Creator revenue share from the Shorts Creator Pool (45% of allocated net Shorts ad pool after music licensing deductions — because MindToNebula uses **100% original synthesized procedural audio**, zero third-party music licensing cut reduces your pool share!).

### Stream 3: Curated Science Book & Gear Affiliate Links (Low Effort, Zero Inventory)
* **When:** After reaching consistent daily views (>1,000 views/day).
* **What fits `@MindToNebula` cleanly:** Popular peer-reviewed science books (neuroscience, cosmology, microbiology), beginner telescopes, USB microscopes — placed in **pinned comments / long-form descriptions** with clear FTC affiliate disclosures (*"As an Amazon Associate, MindToNebula earns from qualifying purchases"*).

### Stream 4: $0-Cost Digital Science Products (High Margin, 100% Owned)
* Build once using existing verified research in `source_log.json`:
  * **Interactive Science Fact Decks / Study Guides** (e.g., *"50 Brain & Space Mechanisms Explained with Primary Citations"* PDF/Notion bundle, $7–$15 on Gumroad/Payhip — $0 upfront cost, small per-sale fee only).
  * **Classroom / Homeschool Science Visual Packs** for US/UK/CA/AU educators.

### Stream 5: Ethical Science & EdTech Sponsorships (50k+ Avg Views / Long-Form)
* Target reputable science-aligned sponsors (e.g., Nebula/CuriosityStream, Brilliant.org, Coursera, telescope/science kits, Audible) using a clean 1-page media kit highlighting US/UK/CA/AU audience % and primary-source editorial standards. Reject pseudoscience, crypto, or unverified health supplements.

---

## 4. Operational Checklist Before Publishing Publicly
1. Verify your Google Cloud OAuth Consent Screen status in `MindToNebula-Automation`: if still **Testing**, switch to **In Production** (or flip uploaded private Shorts to **Public / Scheduled** in YouTube Studio so they enter the Shorts feed).
2. Add your clean channel links in YouTube Studio **Customization -> Basic Info** (`mindtonebulamedia@gmail.com` for business inquiries).
3. Keep `mindtonebulamedia@gmail.com` completely isolated from `FactNova` (separate AdSense, separate brand, zero cross-linking).
