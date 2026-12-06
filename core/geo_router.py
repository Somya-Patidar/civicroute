"""
Geospatial and Road-Hierarchy Resolution Engine for CivicRoute.

Resolves validated Indian (lat, lon) coordinates into:
1. Administrative State and Urban vs. Rural tier via OSM Nominatim.
2. Road corridor classification (NH, SH_MDR, LOCAL) within 25m via OSM Overpass QL.
3. Explicit, non-crashing fallback states (GEO_API_FALLBACK) on network timeouts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

import requests

from core.exif_gps import validate_india_coordinates

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
DEFAULT_TIMEOUT_SEC = 5.0

# Descriptive User-Agent required by OSM Nominatim & Overpass usage policies
USER_AGENT = "CivicRoute-CivicGrievanceRouter/1.0 (https://github.com/Somya-Patidar/civicroute; civic-tech-portfolio)"

# In-memory coordinate cache keyed by (round(lat, 4), round(lon, 4)) (~11m grid)
_GEO_CACHE: dict[tuple[float, float], "GeoResolutionResult"] = {}

# Regex patterns for Indian highway route references (e.g., "NH 16", "NH-52", "SH 10", "MDR-4")
_NH_REF_PATTERN = re.compile(r"\bNH[\s\-]?\d+[A-Z]?\b", re.IGNORECASE)
_SH_MDR_REF_PATTERN = re.compile(r"\b(?:SH|MDR)[\s\-]?\d+[A-Z]?\b", re.IGNORECASE)

# State name normalization map for historical/alternate OSM spellings
_STATE_NORMALIZATION = {
    "orissa": "Odisha",
    "odisha": "Odisha",
    "madhya pradesh": "Madhya Pradesh",
}


@dataclass(frozen=True)
class GeoResolutionResult:
    """Structured geospatial classification emitted by geo_router."""

    status: str  # "OK" | "INVALID_COORDINATES" | "GEO_API_FALLBACK"
    latitude: float
    longitude: float
    state: Optional[str] = None
    district: Optional[str] = None
    locality: Optional[str] = None
    administrative_tier: Optional[str] = None  # "Urban" | "Rural"
    road_tier: str = "LOCAL"  # "NH" | "SH_MDR" | "LOCAL"
    road_ref: Optional[str] = None
    road_name: Optional[str] = None
    display_address: Optional[str] = None
    overpass_degraded: bool = False
    from_cache: bool = False
    message: str = ""


def clear_geo_cache() -> None:
    """Clear the in-memory coordinate lookup cache (useful for testing)."""
    _GEO_CACHE.clear()


def _build_session() -> requests.Session:
    """Create a configured HTTP session compliant with OSM API etiquette."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Language": "en",
        }
    )
    return session


def _normalize_state_name(raw_state: str) -> str:
    cleaned = raw_state.strip()
    return _STATE_NORMALIZATION.get(cleaned.lower(), cleaned)


def _classify_administrative_tier(address: dict[str, Any]) -> str:
    """
    Determine whether an Indian OSM address belongs to an Urban Local Body (Urban)
    or a Gram Panchayat / Block jurisdiction (Rural).
    """
    urban_keys = ("city", "town", "municipality", "city_district", "borough", "quarter")
    for key in urban_keys:
        if address.get(key):
            return "Urban"

    # Check if county/district field explicitly names a municipal corporation/council
    admin_blob = " ".join(
        str(address.get(k, "")) for k in ("county", "state_district", "suburb", "local_authority")
    ).lower()
    urban_keywords = (
        "municipal",
        "nagar nigam",
        "nagar palika",
        "nagar parishad",
        "cantonment",
        "notified area",
    )
    if any(kw in admin_blob for kw in urban_keywords):
        return "Urban"

    if address.get("village") or address.get("hamlet"):
        return "Rural"

    # Suburb without village usually indicates an urban/peri-urban ward
    if address.get("suburb"):
        return "Urban"

    return "Rural"


def _classify_road_elements(elements: list[dict[str, Any]]) -> tuple[str, Optional[str], Optional[str]]:
    """
    Inspect Overpass way elements within 25m and select the highest-priority road tier.
    Priority order: NH > SH_MDR > LOCAL.
    """
    best_tier = "LOCAL"
    best_ref: Optional[str] = None
    best_name: Optional[str] = None

    for el in elements:
        tags = el.get("tags", {})
        if not tags:
            continue

        ref_raw = str(tags.get("ref", "")).strip()
        name_raw = str(tags.get("name", "")).strip() or None

        if ref_raw and _NH_REF_PATTERN.search(ref_raw):
            return "NH", ref_raw, name_raw

        if ref_raw and _SH_MDR_REF_PATTERN.search(ref_raw):
            best_tier = "SH_MDR"
            best_ref = ref_raw
            best_name = name_raw
        elif best_tier == "LOCAL" and name_raw and not best_name:
            best_name = name_raw

    return best_tier, best_ref, best_name


def _query_nominatim(
    session: requests.Session, lat: float, lon: float, timeout: float
) -> dict[str, Any]:
    params = {
        "format": "jsonv2",
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "zoom": 18,
        "addressdetails": 1,
    }
    resp = session.get(NOMINATIM_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _query_overpass_roads(
    session: requests.Session, lat: float, lon: float, timeout: float
) -> list[dict[str, Any]]:
    query = f'[out:json][timeout:5];way(around:25,{lat:.6f},{lon:.6f})["highway"];out tags;'
    resp = session.post(OVERPASS_URL, data={"data": query}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("elements", [])


def resolve_location(
    lat: float,
    lon: float,
    *,
    use_cache: bool = True,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    session: Optional[requests.Session] = None,
) -> GeoResolutionResult:
    """
    Resolve coordinates into administrative jurisdiction and road corridor tier.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        use_cache: Whether to read/write the 4-decimal-place session cache.
        timeout: Maximum request timeout in seconds (default 5.0s).
        session: Optional injected requests.Session (used in unit tests).
    """
    is_valid, reason = validate_india_coordinates(lat, lon)
    if not is_valid:
        return GeoResolutionResult(
            status="INVALID_COORDINATES",
            latitude=lat,
            longitude=lon,
            message=reason,
        )

    cache_key = (round(lat, 4), round(lon, 4))
    if use_cache and cache_key in _GEO_CACHE:
        cached = _GEO_CACHE[cache_key]
        return GeoResolutionResult(
            status=cached.status,
            latitude=lat,
            longitude=lon,
            state=cached.state,
            district=cached.district,
            locality=cached.locality,
            administrative_tier=cached.administrative_tier,
            road_tier=cached.road_tier,
            road_ref=cached.road_ref,
            road_name=cached.road_name,
            display_address=cached.display_address,
            overpass_degraded=cached.overpass_degraded,
            from_cache=True,
            message=cached.message,
        )

    http = session or _build_session()
    owns_session = session is None

    try:
        # 1. Reverse geocode administrative hierarchy via Nominatim
        try:
            nom_data = _query_nominatim(http, lat, lon, timeout)
        except (requests.RequestException, ValueError) as exc:
            return GeoResolutionResult(
                status="GEO_API_FALLBACK",
                latitude=lat,
                longitude=lon,
                message=f"Reverse geocoding service unavailable ({type(exc).__name__}). Please select State and Urban/Rural tier manually.",
            )

        address = nom_data.get("address", {})
        if not address:
            return GeoResolutionResult(
                status="GEO_API_FALLBACK",
                latitude=lat,
                longitude=lon,
                message="No administrative address returned for coordinates. Please select State and Urban/Rural tier manually.",
            )

        state = _normalize_state_name(str(address.get("state", "")))
        district = (
            address.get("state_district")
            or address.get("county")
            or address.get("district")
            or ""
        ).strip() or None

        locality = (
            address.get("suburb")
            or address.get("neighbourhood")
            or address.get("village")
            or address.get("town")
            or address.get("city")
            or ""
        ).strip() or None

        admin_tier = _classify_administrative_tier(address)
        display_address = str(nom_data.get("display_name", "")).strip() or None

        # 2. Query 25m road corridor via Overpass QL (degrades gracefully on timeout)
        road_tier = "LOCAL"
        road_ref: Optional[str] = None
        road_name: Optional[str] = None
        overpass_degraded = False
        note = "Location and road hierarchy resolved."

        try:
            elements = _query_overpass_roads(http, lat, lon, timeout)
            road_tier, road_ref, road_name = _classify_road_elements(elements)
        except (requests.RequestException, ValueError):
            overpass_degraded = True
            note = "Administrative region resolved; road-tier lookup timed out (defaulted to local road)."

        result = GeoResolutionResult(
            status="OK",
            latitude=lat,
            longitude=lon,
            state=state or None,
            district=district,
            locality=locality,
            administrative_tier=admin_tier,
            road_tier=road_tier,
            road_ref=road_ref,
            road_name=road_name,
            display_address=display_address,
            overpass_degraded=overpass_degraded,
            from_cache=False,
            message=note,
        )

        if use_cache:
            _GEO_CACHE[cache_key] = result

        return result
    finally:
        if owns_session:
            http.close()