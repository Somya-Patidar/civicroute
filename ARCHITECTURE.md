# CivicRoute — System Architecture

## 1. Problem & Core Objective
**CivicRoute** resolves **"Jurisdiction Ping-Pong"** in Indian civic grievance reporting. Given a citizen-uploaded defect photo, the engine extracts geolocation metadata, identifies the administrative tier (Urban Local Body vs. Rural Gram Panchayat vs. State PWD vs. National Highway Authority), classifies the civic defect on CPU, and compiles a verified, ready-to-copy grievance dossier for **Odisha** and **Madhya Pradesh**.

## 2. Compliance & Guardrails
- **Citizen-in-the-Loop Only:** Zero automated form submissions, CAPTCHA bypassing, or scraping. Output is strictly a formatted grievance draft + direct official portal launch link.
- **DPDP Safe (Zero Credential Storage):** No user accounts, databases, mobile numbers, Aadhaar details, or OTP logging.
- **Institutional Routing Only:** Routes exclusively to verified government departments (ULB, BDO, PWD, NHAI).
- **OSM API Etiquette:** Descriptive `User-Agent`, strict `timeout=5.0`, and session-level coordinate caching.

## 3. Pipeline Data Flow
```text
[Citizen Photo Upload]
        │
        ▼
[1. core/exif_gps.py] ──(Missing EXIF?)──► [Interactive Folium Pin-Drop Map]
        │ (Valid India Bounds: 6.0-37.5°N, 68.0-97.5°E)
        ▼
[2. core/geo_router.py]
   ├── Nominatim Reverse Geocode ──► State + Urban (ULB) vs Rural (Block/GP)
   └── Overpass QL (25m radius)  ──► Road Hierarchy (NH / SH / Local)
        │
        ▼
[3. core/vision_engine.py] (ONNX Runtime CPU < 100ms)
   └── Confidence >= 0.60? ──(No)──► [Manual 4-Class / "Other" Gate]
        │
        ▼
[4. core/dossier_generator.py + config/taxonomy.json]
   └── Deterministic Portal Mapping + Grievance Text + SLA Escalation Path