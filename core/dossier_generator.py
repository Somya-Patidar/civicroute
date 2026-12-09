"""
Deterministic Administrative Routing & Grievance Dossier Compiler for CivicRoute.

Fuses geospatial resolution (geo_router), visual classification (vision_engine),
and verified portal rules (config/taxonomy.json) into a structured ActionBlueprint
with 4-tier precedence (Highway -> City ULB -> State Tier -> National Fallback),
scoped manual overrides, and clean citizen-written DPDP-safe grievance drafts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from core.exif_gps import validate_india_coordinates
from core.geo_router import GeoResolutionResult
from core.vision_engine import CLASS_NAMES, VisionPredictionResult

OTHER_DEFECT_LABEL = "Other / Not Listed"
SHORT_DRAFT_MAX_CHARS = 450
DEFAULT_TAXONOMY_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "taxonomy.json"
)


@dataclass(frozen=True)
class PortalTarget:
    """Verified government portal, mobile app, and department routing metadata."""

    authority: str
    portal_name: str
    portal_url: str
    portal_category: str
    sla_note: str
    mobile_app_name: Optional[str] = None
    mobile_app_url: Optional[str] = None
    helpline: Optional[str] = None
    secondary_portal_name: Optional[str] = None
    secondary_portal_url: Optional[str] = None
    jurisdiction_type: str = ""


@dataclass(frozen=True)
class FallbackPortalLink:
    """Verified national or general fallback portal link."""

    name: str
    url: str
    scope: str


@dataclass(frozen=True)
class ActionBlueprint:
    """
    Complete deterministic output consumed by the UI layer.

    Possible status values:
    - "READY": Full department routing + copy-ready grievance drafts generated.
    - "INVALID_COORDINATES": Coordinates outside India bounding box.
    - "GEO_API_FALLBACK": Geocoding unavailable; requires manual State + Urban/Rural input.
    - "UNSUPPORTED_REGION": Valid Indian location outside Odisha & Madhya Pradesh.
    - "NEEDS_DEFECT_CONFIRMATION": Vision confidence < 0.60 or model unavailable.
    - "NEEDS_ROAD_CONFIRMATION": Parallel highway + local road detected for pothole.
    - "UNSUPPORTED_DEFECT": User selected "Other / Not Listed"; automated mapping halted.
    """

    status: str
    message: str
    defect_class: Optional[str] = None
    defect_display_name: Optional[str] = None
    defect_source: Optional[str] = None  # "vision_auto" | "manual_confirmed"
    confidence: float = 0.0
    state: Optional[str] = None
    district: Optional[str] = None
    municipality: Optional[str] = None
    locality: Optional[str] = None
    administrative_tier: Optional[str] = None  # "Urban" | "Rural"
    road_tier: str = "LOCAL"
    road_ref: Optional[str] = None
    road_tier_ambiguous: bool = False
    nearby_highway_tier: Optional[str] = None
    nearby_highway_ref: Optional[str] = None
    nearby_local_road_name: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geo_degraded: bool = False
    primary_target: Optional[PortalTarget] = None
    fallback_portals: tuple[FallbackPortalLink, ...] = ()
    grievance_subject: str = ""
    grievance_short: str = ""
    grievance_body: str = ""
    compliance_disclaimer: str = ""
    safety_tips: tuple[str, ...] = ()
    supported_defect_options: tuple[str, ...] = field(
        default_factory=lambda: (*CLASS_NAMES, OTHER_DEFECT_LABEL)
    )


def load_taxonomy(taxonomy_path: Path = DEFAULT_TAXONOMY_PATH) -> dict[str, Any]:
    """Load and return the verified portal taxonomy schema."""
    with taxonomy_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_manual_state(raw_state: Optional[str], supported_states: list[str]) -> Optional[str]:
    if not raw_state:
        return None
    cleaned = raw_state.strip().lower()
    if cleaned == "orissa":
        cleaned = "odisha"
    for state in supported_states:
        if state.lower() == cleaned:
            return state
    return raw_state.strip()


def _normalize_admin_tier(raw_tier: Optional[str]) -> Optional[str]:
    if not raw_tier:
        return None
    cleaned = raw_tier.strip().lower()
    if cleaned == "urban":
        return "Urban"
    if cleaned == "rural":
        return "Rural"
    return None


def _normalize_road_tier(raw_road_tier: Optional[str]) -> Optional[str]:
    if not raw_road_tier:
        return None
    cleaned = raw_road_tier.strip().upper()
    if cleaned in ("NH", "SH_MDR", "LOCAL"):
        return cleaned
    return None


def _match_city_override(
    taxonomy: dict[str, Any],
    state: str,
    admin_tier: str,
    municipality: Optional[str],
) -> Optional[tuple[str, dict[str, Any]]]:
    """
    Match a dedicated municipal corporation override (e.g., Indore IMC, Bhubaneswar BMC)
    strictly against the explicit Urban municipality name—never against district or
    free-form address text (prevents urban Mhow in Indore district from hitting IMC).
    """
    if admin_tier != "Urban" or not municipality:
        return None

    state_cities = taxonomy.get("city_overrides", {}).get(state, {})
    if not state_cities:
        return None

    muni_clean = municipality.strip().lower()
    if not muni_clean:
        return None

    for city_name, city_cfg in state_cities.items():
        aliases = city_cfg.get("aliases", [city_name.lower()])
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias.lower())}\b", muni_clean):
                return city_name, city_cfg

    return None


def _resolve_portal_target(
    taxonomy: dict[str, Any],
    state: str,
    admin_tier: str,
    road_tier: str,
    defect_class: str,
    municipality: Optional[str] = None,
) -> PortalTarget:
    """
    Apply 4-tier deterministic routing precedence:
    1. Highway Override (NH -> NHAI; SH_MDR -> State PWD, pothole only)
    2. Dedicated City Municipal Corporation Override (Urban Indore IMC / Bhubaneswar BMC)
    3. Statewide Urban/Rural Default (MP e-Nagarpalika / SUJOG / CM Helpline 181 / Jana Sunani)
    """
    overrides = taxonomy.get("highway_overrides", {})
    override_classes = set(overrides.get("applies_to_classes", []))

    if defect_class in override_classes and road_tier == "NH":
        nh = overrides["NH"]
        return PortalTarget(
            authority=nh["authority"],
            portal_name=nh["portal_name"],
            portal_url=nh["portal_url"],
            mobile_app_name=nh.get("mobile_app_name"),
            mobile_app_url=nh.get("mobile_app_url"),
            portal_category=nh["portal_category"],
            sla_note=nh["sla_note"],
            helpline=nh.get("helpline"),
            jurisdiction_type="National Highway Corridor (NHAI)",
        )

    if defect_class in override_classes and road_tier == "SH_MDR":
        sh = overrides["SH_MDR"][state]
        return PortalTarget(
            authority=sh["authority"],
            portal_name=sh["portal_name"],
            portal_url=sh["portal_url"],
            mobile_app_name=sh.get("mobile_app_name"),
            mobile_app_url=sh.get("mobile_app_url"),
            portal_category=sh["portal_category"],
            sla_note=sh["sla_note"],
            helpline=sh.get("helpline"),
            jurisdiction_type=f"State Highway / Major District Road ({state} PWD)",
        )

    city_match = _match_city_override(
        taxonomy=taxonomy,
        state=state,
        admin_tier=admin_tier,
        municipality=municipality,
    )
    if city_match is not None:
        city_name, city_cfg = city_match
        city_route = city_cfg.get("routes", {}).get(defect_class)
        if city_route:
            return PortalTarget(
                authority=city_route["authority"],
                portal_name=city_route["portal_name"],
                portal_url=city_route["portal_url"],
                mobile_app_name=city_route.get("mobile_app_name"),
                mobile_app_url=city_route.get("mobile_app_url"),
                portal_category=city_route["portal_category"],
                sla_note=city_route["sla_note"],
                helpline=city_route.get("helpline"),
                secondary_portal_name=city_route.get("secondary_portal_name"),
                secondary_portal_url=city_route.get("secondary_portal_url"),
                jurisdiction_type=f"Municipal Corporation Override ({city_name}, {state})",
            )

    route = taxonomy["state_routing"][state][admin_tier][defect_class]
    return PortalTarget(
        authority=route["authority"],
        portal_name=route["portal_name"],
        portal_url=route["portal_url"],
        mobile_app_name=route.get("mobile_app_name"),
        mobile_app_url=route.get("mobile_app_url"),
        portal_category=route["portal_category"],
        sla_note=route["sla_note"],
        helpline=route.get("helpline"),
        secondary_portal_name=route.get("secondary_portal_name"),
        secondary_portal_url=route.get("secondary_portal_url"),
        jurisdiction_type=f"{admin_tier} Local Jurisdiction ({state})",
    )


def _format_short_grievance(
    *,
    short_issue_text: str,
    location_summary: str,
    road_descriptor: str,
    lat: Optional[float],
    lon: Optional[float],
    citizen_landmark_note: Optional[str],
) -> str:
    """Build a concise citizen complaint strictly within 450 characters."""
    parts = [short_issue_text, f"Location: {location_summary}{road_descriptor}."]
    if citizen_landmark_note and citizen_landmark_note.strip():
        parts.append(f"Landmark: {citizen_landmark_note.strip()}.")
    if lat is not None and lon is not None:
        parts.append(f"GPS: {lat:.5f}, {lon:.5f}.")

    text = " ".join(parts)
    if len(text) <= SHORT_DRAFT_MAX_CHARS:
        return text

    budget = SHORT_DRAFT_MAX_CHARS - len(short_issue_text) - 55
    compact_loc = location_summary[: max(40, budget)].rstrip(" ,") + "..."
    trimmed = [short_issue_text, f"Location: {compact_loc}."]
    if lat is not None and lon is not None:
        trimmed.append(f"GPS: {lat:.5f}, {lon:.5f}.")
    return " ".join(trimmed)[:SHORT_DRAFT_MAX_CHARS]


def _format_grievance_draft(
    *,
    defect_meta: dict[str, Any],
    target: PortalTarget,
    state: str,
    district: Optional[str],
    locality: Optional[str],
    display_address: Optional[str] = None,
    road_tier: str,
    road_ref: Optional[str],
    road_name: Optional[str],
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    captured_at: Optional[str] = None,
    citizen_landmark_note: Optional[str] = None,
) -> tuple[str, str, str]:
    """Build natural, citizen-written grievance drafts with zero AI telemetry."""
    defect_display_name = str(defect_meta["display_name"])
    short_issue_text = str(
        defect_meta.get("short_issue_text", f"{defect_display_name} requiring urgent repair.")
    )
    formal_issue_detail = str(
        defect_meta.get(
            "formal_issue_detail",
            "I would like to report a civic infrastructure issue at the location below requiring urgent inspection and repair.",
        )
    )

    location_parts = [p for p in (locality, district, state) if p]
    location_summary = (
        display_address.strip()
        if (display_address and display_address.strip())
        else (", ".join(location_parts) if location_parts else state)
    )

    road_descriptor = ""
    if road_ref:
        road_descriptor = f" ({road_ref}" + (f" - {road_name})" if road_name else ")")
    elif road_name:
        road_descriptor = f" ({road_name})"

    subject = f"Request for Urgent Repair: {defect_display_name} at {location_summary}{road_descriptor}"

    short_summary = _format_short_grievance(
        short_issue_text=short_issue_text,
        location_summary=location_summary,
        road_descriptor=road_descriptor,
        lat=lat,
        lon=lon,
        citizen_landmark_note=citizen_landmark_note,
    )

    lines = [
        "To,",
        "The Concerned Officer,",
        f"{target.authority}",
        "",
        f"Subject: {subject}",
        "",
        "Respected Sir/Madam,",
        "",
        formal_issue_detail,
        "",
        f"- Issue Reported: {defect_display_name}",
        f"- Location / Address: {location_summary}{road_descriptor}",
    ]

    if citizen_landmark_note and citizen_landmark_note.strip():
        lines.append(f"- Nearby Landmark: {citizen_landmark_note.strip()}")

    if lat is not None and lon is not None:
        lines.append(
            f"- GPS Coordinates: {lat:.6f}, {lon:.6f} (Map Pin: https://maps.google.com/?q={lat:.6f},{lon:.6f})"
        )

    if road_tier in ("NH", "SH_MDR"):
        lines.append(
            f"- Highway Corridor: {road_tier}" + (f" ({road_ref})" if road_ref else "")
        )

    if captured_at:
        lines.append(f"- Photo Observed On: {captured_at}")

    lines.extend(
        [
            "",
            "A site photograph is attached with this complaint for quick identification. Kindly resolve this issue on priority.",
            "",
            "Thank you.",
        ]
    )

    return subject, short_summary, "\n".join(lines)


def compile_action_blueprint(
    geo_result: GeoResolutionResult,
    vision_result: VisionPredictionResult,
    *,
    manual_defect_class: Optional[str] = None,
    manual_state: Optional[str] = None,
    manual_admin_tier: Optional[str] = None,
    manual_road_tier: Optional[str] = None,
    allow_jurisdiction_override: bool = False,
    captured_at: Optional[str] = None,
    citizen_landmark_note: Optional[str] = None,
    taxonomy: Optional[dict[str, Any]] = None,
) -> ActionBlueprint:
    """
    Compile geospatial and visual outputs into an ActionBlueprint.

    Manual state/tier overrides are accepted ONLY when geo_result.status is
    GEO_API_FALLBACK or MANUAL_ADDRESS (or when allow_jurisdiction_override=True
    is explicitly requested for the current pin), preventing stale overrides from
    hijacking a fresh geocoded location.
    """
    schema = taxonomy if taxonomy is not None else load_taxonomy()
    supported_states: list[str] = schema.get("supported_states", ["Odisha", "Madhya Pradesh"])
    classes_meta: dict[str, Any] = schema.get("classes", {})
    compliance = schema.get("compliance_notice", {})
    disclaimer = str(compliance.get("disclaimer", ""))
    safety_tips = tuple(str(t) for t in compliance.get("safety_tips", []))

    # 1. Validate Indian coordinates (when coordinates are present)
    if geo_result.status == "INVALID_COORDINATES":
        return ActionBlueprint(
            status="INVALID_COORDINATES",
            message=geo_result.message or "Coordinates lie outside India.",
            latitude=geo_result.latitude,
            longitude=geo_result.longitude,
            compliance_disclaimer=disclaimer,
            safety_tips=safety_tips,
        )

    if geo_result.status != "MANUAL_ADDRESS":
        if geo_result.latitude is None or geo_result.longitude is None:
            return ActionBlueprint(
                status="INVALID_COORDINATES",
                message="Missing latitude/longitude coordinates.",
                compliance_disclaimer=disclaimer,
                safety_tips=safety_tips,
            )
        is_valid_coords, coord_reason = validate_india_coordinates(
            geo_result.latitude, geo_result.longitude
        )
        if not is_valid_coords:
            return ActionBlueprint(
                status="INVALID_COORDINATES",
                message=coord_reason,
                latitude=geo_result.latitude,
                longitude=geo_result.longitude,
                compliance_disclaimer=disclaimer,
                safety_tips=safety_tips,
            )

    # 2. Resolve State + Urban/Rural Tier with strict override scoping
    geo_degraded = (
        geo_result.status in ("GEO_API_FALLBACK", "MANUAL_ADDRESS")
        or geo_result.overpass_degraded
    )
    can_apply_manual_geo = (
        geo_result.status in ("GEO_API_FALLBACK", "MANUAL_ADDRESS")
        or allow_jurisdiction_override
    )
    resolved_state = (
        (_normalize_manual_state(manual_state, supported_states) or geo_result.state)
        if can_apply_manual_geo
        else geo_result.state
    )
    resolved_tier = (
        (_normalize_admin_tier(manual_admin_tier) or geo_result.administrative_tier)
        if can_apply_manual_geo
        else geo_result.administrative_tier
    )

    if geo_result.status == "GEO_API_FALLBACK" and (not resolved_state or not resolved_tier):
        return ActionBlueprint(
            status="GEO_API_FALLBACK",
            message=geo_result.message
            or "Geocoding service timed out. Please select State and Urban/Rural tier manually.",
            latitude=geo_result.latitude,
            longitude=geo_result.longitude,
            geo_degraded=True,
            compliance_disclaimer=disclaimer,
            safety_tips=safety_tips,
        )

    # 3. Check Supported Region
    if not resolved_state or resolved_state not in supported_states:
        nat_fb = schema.get("national_fallback", {})
        fallback_links = tuple(
            FallbackPortalLink(
                name=p["name"],
                url=p["url"],
                scope=p["scope"],
            )
            for p in nat_fb.get("portals", [])
        )
        state_label = resolved_state or "Unknown State"
        return ActionBlueprint(
            status="UNSUPPORTED_REGION",
            message=(f"Detected region '{state_label}'. {nat_fb.get('message', '')}").strip(),
            state=resolved_state,
            district=geo_result.district,
            municipality=geo_result.municipality,
            locality=geo_result.locality,
            administrative_tier=resolved_tier,
            latitude=geo_result.latitude,
            longitude=geo_result.longitude,
            geo_degraded=geo_degraded,
            fallback_portals=fallback_links,
            compliance_disclaimer=disclaimer,
            safety_tips=safety_tips,
        )

    effective_tier = resolved_tier if resolved_tier in ("Urban", "Rural") else "Rural"

    # 4. Resolve Defect Class & Enforce Confidence / Unsupported-Defect Gates
    state_helpline = schema["state_routing"][resolved_state]["general_helpline"]

    if manual_defect_class is not None:
        cleaned_manual = manual_defect_class.strip()
        if cleaned_manual == OTHER_DEFECT_LABEL or cleaned_manual not in classes_meta:
            return ActionBlueprint(
                status="UNSUPPORTED_DEFECT",
                message=(
                    f"'{cleaned_manual}' is outside CivicRoute Milestone 1's 4 verified categories. "
                    f"Automated department mapping is halted; please lodge your grievance directly via {state_helpline}."
                ),
                defect_class=cleaned_manual,
                defect_source="manual_confirmed",
                confidence=vision_result.confidence,
                state=resolved_state,
                district=geo_result.district,
                municipality=geo_result.municipality,
                locality=geo_result.locality,
                administrative_tier=effective_tier,
                road_tier=geo_result.road_tier,
                road_ref=geo_result.road_ref,
                latitude=geo_result.latitude,
                longitude=geo_result.longitude,
                geo_degraded=geo_degraded,
                fallback_portals=(
                    FallbackPortalLink(
                        name=f"{resolved_state} General Grievance Portal",
                        url=schema["state_routing"][resolved_state]["Rural"]["pothole"]["portal_url"],
                        scope=state_helpline,
                    ),
                ),
                compliance_disclaimer=disclaimer,
                safety_tips=safety_tips,
            )

        effective_defect = cleaned_manual
        defect_source = "manual_confirmed"
    else:
        if (
            vision_result.status != "CONFIDENT"
            or vision_result.engine_mode != "onnx"
            or not vision_result.predicted_class
            or vision_result.predicted_class not in classes_meta
        ):
            return ActionBlueprint(
                status="NEEDS_DEFECT_CONFIRMATION",
                message=vision_result.message
                or "Manual confirmation required before portal mapping.",
                defect_class=vision_result.predicted_class if vision_result.engine_mode == "onnx" else None,
                confidence=vision_result.confidence if vision_result.engine_mode == "onnx" else 0.0,
                state=resolved_state,
                district=geo_result.district,
                municipality=geo_result.municipality,
                locality=geo_result.locality,
                administrative_tier=effective_tier,
                road_tier=geo_result.road_tier,
                road_ref=geo_result.road_ref,
                latitude=geo_result.latitude,
                longitude=geo_result.longitude,
                geo_degraded=geo_degraded,
                compliance_disclaimer=disclaimer,
                safety_tips=safety_tips,
            )

        effective_defect = vision_result.predicted_class
        defect_source = "vision_auto"

    # 5. Parallel Highway Ambiguity Gate (only when highway overrides apply to this defect)
    override_classes = set(schema.get("highway_overrides", {}).get("applies_to_classes", []))
    normalized_manual_road = _normalize_road_tier(manual_road_tier)

    if (
        effective_defect in override_classes
        and geo_result.road_tier_ambiguous
        and normalized_manual_road is None
    ):
        hw_label = geo_result.nearby_highway_ref or geo_result.nearby_highway_tier or "Highway"
        local_label = geo_result.nearby_local_road_name or "Local / Service Road"
        return ActionBlueprint(
            status="NEEDS_ROAD_CONFIRMATION",
            message=(
                f"Both {hw_label} and a nearby {local_label} were detected within 25 m. "
                "Please confirm which road the pothole is on so we route to the correct department."
            ),
            defect_class=effective_defect,
            defect_display_name=str(classes_meta[effective_defect]["display_name"]),
            defect_source=defect_source,
            confidence=vision_result.confidence,
            state=resolved_state,
            district=geo_result.district,
            municipality=geo_result.municipality,
            locality=geo_result.locality,
            administrative_tier=effective_tier,
            road_tier=geo_result.road_tier,
            road_ref=geo_result.road_ref,
            road_tier_ambiguous=True,
            nearby_highway_tier=geo_result.nearby_highway_tier,
            nearby_highway_ref=geo_result.nearby_highway_ref,
            nearby_local_road_name=geo_result.nearby_local_road_name,
            latitude=geo_result.latitude,
            longitude=geo_result.longitude,
            geo_degraded=geo_degraded,
            compliance_disclaimer=disclaimer,
            safety_tips=safety_tips,
        )

    effective_road_tier = normalized_manual_road or geo_result.road_tier
    if effective_road_tier == "LOCAL":
        effective_road_ref = None
        effective_road_name = (
            geo_result.nearby_local_road_name
            if geo_result.road_tier_ambiguous
            else geo_result.road_name
        )
    else:
        effective_road_ref = geo_result.nearby_highway_ref or geo_result.road_ref
        effective_road_name = geo_result.nearby_highway_name or geo_result.road_name

    # 6. All gates passed -> Compile Target Portal & Clean Citizen Grievance Drafts
    target = _resolve_portal_target(
        taxonomy=schema,
        state=resolved_state,
        admin_tier=effective_tier,
        road_tier=effective_road_tier,
        defect_class=effective_defect,
        municipality=geo_result.municipality,
    )

    defect_meta = classes_meta[effective_defect]
    subject, short_summary, body = _format_grievance_draft(
        defect_meta=defect_meta,
        target=target,
        state=resolved_state,
        district=geo_result.district,
        locality=geo_result.locality,
        display_address=geo_result.display_address,
        road_tier=effective_road_tier,
        road_ref=effective_road_ref,
        road_name=effective_road_name,
        lat=geo_result.latitude,
        lon=geo_result.longitude,
        captured_at=captured_at,
        citizen_landmark_note=citizen_landmark_note,
    )

    return ActionBlueprint(
        status="READY",
        message=f"Routed to {target.authority} via {target.portal_name}.",
        defect_class=effective_defect,
        defect_display_name=str(defect_meta["display_name"]),
        defect_source=defect_source,
        confidence=vision_result.confidence,
        state=resolved_state,
        district=geo_result.district,
        municipality=geo_result.municipality,
        locality=geo_result.locality,
        administrative_tier=effective_tier,
        road_tier=effective_road_tier,
        road_ref=effective_road_ref,
        road_tier_ambiguous=geo_result.road_tier_ambiguous,
        nearby_highway_tier=geo_result.nearby_highway_tier,
        nearby_highway_ref=geo_result.nearby_highway_ref,
        nearby_local_road_name=geo_result.nearby_local_road_name,
        latitude=geo_result.latitude,
        longitude=geo_result.longitude,
        geo_degraded=geo_degraded,
        primary_target=target,
        grievance_subject=subject,
        grievance_short=short_summary,
        grievance_body=body,
        compliance_disclaimer=disclaimer,
        safety_tips=safety_tips,
    )