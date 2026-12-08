# CivicRoute — Civic Defect Classification & Administrative Routing Engine

**CivicRoute** resolves **"Jurisdiction Ping-Pong"** in Indian civic grievance reporting. Given a citizen-uploaded photograph of a civic infrastructure defect, CivicRoute extracts location metadata, classifies the defect on CPU using a fine-tuned **YOLO26n ONNX** model, identifies the exact governing body (**Municipal Corporation / ULB**, **Rural Gram Panchayat / BDO**, **State PWD**, or **NHAI**), and generates a ready-to-copy, DPDP-safe grievance draft mapped to verified portals in **Odisha** and **Madhya Pradesh**.

---

## Key Features & Compliance Guardrails

- **Citizen-in-the-Loop Only (No Auto-Submission):** Zero bots, CAPTCHA bypassing, or portal scraping. Handoff is strictly **1-click Copy Text + Launch Official App / Portal URL**.
- **DPDP Safe (Zero Credential Storage):** No user accounts, databases, phone numbers, Aadhaar fields, or OTP storage.
- **4-Tier Deterministic Routing Precedence (`config/taxonomy.json`):**
  1. **Highway Override (`pothole` only):** National Highways (`NH`) $\rightarrow$ **NHAI RajmargYatra / 1033**; State Highways (`SH`/`MDR`) $\rightarrow$ **State PWD** (Odisha Works Dept via Jana Sunani; MP Lok Nirman Vibhag via **MP Lok Path App** & CM Helpline 181).
  2. **Municipal Corporation Override (Urban):** **Indore** $\rightarrow$ **IMC Grievance Portal / Indore 311 App** (`0731-4071717`, escalating to CM Helpline 181); **Bhubaneswar** $\rightarrow$ **Bhubaneswar.me (BMC)** (`1929`, escalating to Jana Sunani).
  3. **Statewide Tier Default:** Urban ULBs $\rightarrow$ **SUJOG Odisha PGR** / **MP e-Nagarpalika**; Rural areas $\rightarrow$ **Jana Sunani Odisha (BDO/GP)** / **MP CM Helpline 181 (Janpad/Gram Panchayat)**.
  4. **National Fallback (Other States):** **CPGRAMS** (`pgportal.gov.in`) & **Swachhata-MoHUA** (`sbmurban.org/swachhtha-app`).
- **Explicit Failure-Mode Degradation:** Handles stripped EXIF (`EXIF_MISSING` $\rightarrow$ Full-Address Geocoder + Interactive Folium Map), out-of-India pins (`INVALID_COORDINATES`), OSM timeouts (`GEO_API_FALLBACK`), low vision confidence `< 0.60` (`NEEDS_DEFECT_CONFIRMATION`), and unlisted defects (`UNSUPPORTED_DEFECT`).

---

## System Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design specification.

```text
[Citizen Photo Upload]
        │
        ▼
[1. core/exif_gps.py] ──(Missing EXIF?)──► [Full Address Search + Folium Pin-Drop Map]
        │ (Validated India Bounds: 6.0–37.5°N, 68.0–97.5°E)
        ▼
[2. core/geo_router.py] (TTL-LRU Cache + 1 req/s OSM Throttle)
   ├── Nominatim (/search & /reverse) ──► State + Urban (ULB) vs Rural (GP)
   └── Overpass QL (25m radius)       ──► Road Hierarchy (NH / SH_MDR / LOCAL)
        │
        ▼
[3. core/vision_engine.py] (ONNX Runtime CPU — YOLO26n NMS-Free)
   └── Confidence >= 0.60? ──(No)──► [Manual 4-Class / "Other" Gate]
        │
        ▼
[4. core/dossier_generator.py + config/taxonomy.json]
   └── 4-Tier Portal Mapping + Dual Copy Drafts (Short <=450 chars & Formal Letter)