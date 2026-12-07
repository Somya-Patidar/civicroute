"""
Geospatial and Road-Hierarchy Resolution Engine for CivicRoute.

Supports:
1. Forward Address Geocoding (OSM Nominatim /search) for citizen-entered addresses.
2. Reverse Geocoding (OSM Nominatim /reverse) for EXIF GPS or map pin-drops.
3. Road corridor classification (NH, SH_MDR, LOCAL) within 25m via OSM Overpass QL.
4. Bounded TTL+LRU caching, OSM-compliant 1 req/s throttling, and fail-fast
   GEO_API_FALLBACK degradation on network or rate-limit errors.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

import requests

from core.exif_gps import validate_india_coordinates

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
class GeoRouterConfig:
    """Centralized, injectable configuration for OSM API endpoints, caching, and throttling."""

    nominatim_url: str = os.getenv(
        "CIVICROUTE_NOMINATIM_URL", "https://nominatim.openstreetmap.org/reverse"
    )
    nominatim_search_url: str = os.getenv(
        "CIVICROUTE_NOMINATIM_SEARCH_URL", "https://nominatim.openstreetmap.org/search"
    )
    overpass_url: str = os.getenv(
        "CIVICROUTE_OVERPASS_URL", "https://overpass-api.de/api/interpreter"
    )
    timeout_sec: float = float(os.getenv("CIVICROUTE_GEO_TIMEOUT_SEC", "5.0"))
    min_request_interval_sec: float = float(
        os.getenv("CIVICROUTE_NOMINATIM_MIN_INTERVAL", "1.0")
    )
    cache_max_size: int = int(os.getenv("CIVICROUTE_GEO_CACHE_MAX_SIZE", "512"))
    cache_ttl_sec: float = float(os.getenv("CIVICROUTE_GEO_CACHE_TTL_SEC", "86400.0"))
    user_agent: str = os.getenv(
        "CIVICROUTE_USER_AGENT",
        "CivicRoute-CivicGrievanceRouter/1.0 (https://github.com/Somya-Patidar/civicroute; civic-tech-portfolio)",
    )


DEFAULT_CONFIG = GeoRouterConfig()


@dataclass(frozen=True)
class AddressSearchCandidate:
    """Single geocoded address candidate returned by Nominatim /search."""

    display_name: str
    latitude: float
    longitude: float
    state: Optional[str] = None
    district: Optional[str] = None
    locality: Optional[str] = None
    administrative_tier: str = "Rural"


@dataclass(frozen=True)
class GeoResolutionResult:
    """Structured geospatial classification emitted by geo_router."""

    status: str  # "OK" | "MANUAL_ADDRESS" | "INVALID_COORDINATES" | "GEO_API_FALLBACK"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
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


class _BoundedTTLCache:
    """Thread-safe LRU cache with monotonic per-entry TTL expiration."""

    def __init__(self, max_size: int = 512, ttl_sec: float = 86400.0) -> None:
        self.max_size = max(1, max_size)
        self.ttl_sec = max(0.0, ttl_sec)
        self._store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def configure(self, max_size: int, ttl_sec: float) -> None:
        with self._lock:
            self.max_size = max(1, max_size)
            self.ttl_sec = max(0.0, ttl_sec)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def get(self, key: Any) -> Optional[Any]:
        if self.ttl_sec <= 0.0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: Any, value: Any) -> None:
        if self.ttl_sec <= 0.0:
            return
        expires_at = time.monotonic() + self.ttl_sec
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class _MinIntervalRateLimiter:
    """Thread-safe minimum-interval throttle to respect OSM Nominatim 1 req/s policy."""

    def __init__(self) -> None:
        self._last_call_ts: float = 0.0
        self._lock = threading.Lock()

    def wait_for_slot(self, min_interval_sec: float) -> None:
        if min_interval_sec <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            if self._last_call_ts > 0.0 and elapsed < min_interval_sec:
                time.sleep(min_interval_sec - elapsed)
            self._last_call_ts = time.monotonic()

    def reset(self) -> None:
        with self._lock:
            self._last_call_ts = 0.0


_GEO_CACHE = _BoundedTTLCache(
    max_size=DEFAULT_CONFIG.cache_max_size,
    ttl_sec=DEFAULT_CONFIG.cache_ttl_sec,
)
_SEARCH_CACHE = _BoundedTTLCache(
    max_size=DEFAULT_CONFIG.cache_max_size,
    ttl_sec=DEFAULT_CONFIG.cache_ttl_sec,
)
_RATE_LIMITER = _MinIntervalRateLimiter()


def clear_geo_cache() -> None:
    """Clear both reverse and forward geocoding caches and reset throttle state."""
    _GEO_CACHE.clear()
    _SEARCH_CACHE.clear()
    _RATE_LIMITER.reset()


def _build_session(user_agent: str) -> requests.Session:
    """Create a configured HTTP session compliant with OSM API etiquette."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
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

    if address.get("suburb"):
        return "Urban"

    return "Rural"


def _extract_district_and_locality(address: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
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

    return district, locality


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


def _format_http_fallback_reason(exc: Exception) -> str:
    """Produce a clear, non-technical diagnostic message for GEO_API_FALLBACK."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if code == 429:
            return "Geocoding rate limit reached (HTTP 429). Please select State and Urban/Rural tier manually."
        if 500 <= code < 600:
            return f"Geocoding server temporarily unavailable (HTTP {code}). Please select State and Urban/Rural tier manually."
        return f"Geocoding request rejected (HTTP {code}). Please select State and Urban/Rural tier manually."
    if isinstance(exc, requests.Timeout):
        return "Geocoding request timed out. Please select State and Urban/Rural tier manually."
    return f"Geocoding service unreachable ({type(exc).__name__}). Please select State and Urban/Rural tier manually."


def search_address_candidates(
    address_query: str,
    *,
    limit: int = 5,
    use_cache: bool = True,
    timeout: Optional[float] = None,
    config: GeoRouterConfig = DEFAULT_CONFIG,
    session: Optional[requests.Session] = None,
) -> tuple[str, list[AddressSearchCandidate], str]:
    """
    Forward-geocode a citizen-entered Indian address via Nominatim /search.

    Returns:
        (status, candidates, message) where status is:
        - "OK": One or more matching Indian locations found.
        - "NO_RESULTS": Query succeeded but matched zero indexed OSM places.
        - "INVALID_QUERY": Empty or too-short input.
        - "GEO_API_FALLBACK": Network/rate-limit error; use direct manual State+Tier entry.
    """
    cleaned_query = " ".join(address_query.strip().split())
    if len(cleaned_query) < 3:
        return "INVALID_QUERY", [], "Please enter at least 3 characters (e.g., locality, street, village, or PIN code)."

    effective_timeout = timeout if timeout is not None else config.timeout_sec
    _SEARCH_CACHE.configure(max_size=config.cache_max_size, ttl_sec=config.cache_ttl_sec)

    cache_key = (cleaned_query.lower(), max(1, min(10, limit)))
    if use_cache:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None:
            status_c, cands_c, msg_c = cached
            return status_c, list(cands_c), msg_c

    http = session or _build_session(config.user_agent)
    owns_session = session is None

    try:
        _RATE_LIMITER.wait_for_slot(config.min_request_interval_sec)
        params = {
            "q": cleaned_query,
            "format": "jsonv2",
            "addressdetails": 1,
            "countrycodes": "in",
            "limit": max(1, min(10, limit)),
        }
        try:
            resp = http.get(config.nominatim_search_url, params=params, timeout=effective_timeout)
            resp.raise_for_status()
            raw_items = resp.json()
        except (requests.RequestException, ValueError) as exc:
            return "GEO_API_FALLBACK", [], _format_http_fallback_reason(exc)

        if not isinstance(raw_items, list) or not raw_items:
            msg = (
                f"No exact map match found for '{cleaned_query}'. "
                "Try adding district/state (e.g., 'Namli, Ratlam, MP'), drop a pin on the map, or enter State & Area Tier manually below."
            )
            if use_cache:
                _SEARCH_CACHE.set(cache_key, ("NO_RESULTS", (), msg))
            return "NO_RESULTS", [], msg

        candidates: list[AddressSearchCandidate] = []
        for item in raw_items:
            try:
                lat = round(float(item["lat"]), 6)
                lon = round(float(item["lon"]), 6)
            except (KeyError, ValueError, TypeError):
                continue

            is_valid, _ = validate_india_coordinates(lat, lon)
            if not is_valid:
                continue

            addr = item.get("address") or {}
            state = _normalize_state_name(str(addr.get("state", ""))) or None
            district, locality = _extract_district_and_locality(addr)
            admin_tier = _classify_administrative_tier(addr)
            display_name = str(item.get("display_name", cleaned_query)).strip()

            candidates.append(
                AddressSearchCandidate(
                    display_name=display_name,
                    latitude=lat,
                    longitude=lon,
                    state=state,
                    district=district,
                    locality=locality,
                    administrative_tier=admin_tier,
                )
            )

        if not candidates:
            msg = f"No valid Indian coordinates returned for '{cleaned_query}'."
            return "NO_RESULTS", [], msg

        msg = f"Found {len(candidates)} matching location(s) for '{cleaned_query}'."
        if use_cache:
            _SEARCH_CACHE.set(cache_key, ("OK", tuple(candidates), msg))
        return "OK", candidates, msg
    finally:
        if owns_session:
            http.close()


def _query_nominatim(
    session: requests.Session, lat: float, lon: float, config: GeoRouterConfig, timeout: float
) -> dict[str, Any]:
    _RATE_LIMITER.wait_for_slot(config.min_request_interval_sec)
    params = {
        "format": "jsonv2",
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "zoom": 18,
        "addressdetails": 1,
    }
    resp = session.get(config.nominatim_url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _query_overpass_roads(
    session: requests.Session, lat: float, lon: float, config: GeoRouterConfig, timeout: float
) -> list[dict[str, Any]]:
    query = f'[out:json][timeout:5];way(around:25,{lat:.6f},{lon:.6f})["highway"];out tags;'
    resp = session.post(config.overpass_url, data={"data": query}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("elements", [])


def resolve_location(
    lat: float,
    lon: float,
    *,
    use_cache: bool = True,
    timeout: Optional[float] = None,
    config: GeoRouterConfig = DEFAULT_CONFIG,
    session: Optional[requests.Session] = None,
) -> GeoResolutionResult:
    """
    Resolve coordinates into administrative jurisdiction and road corridor tier.
    """
    is_valid, reason = validate_india_coordinates(lat, lon)
    if not is_valid:
        return GeoResolutionResult(
            status="INVALID_COORDINATES",
            latitude=lat,
            longitude=lon,
            message=reason,
        )

    effective_timeout = timeout if timeout is not None else config.timeout_sec
    _GEO_CACHE.configure(max_size=config.cache_max_size, ttl_sec=config.cache_ttl_sec)

    cache_key = (round(lat, 4), round(lon, 4))
    if use_cache:
        cached = _GEO_CACHE.get(cache_key)
        if cached is not None:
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

    http = session or _build_session(config.user_agent)
    owns_session = session is None

    try:
        try:
            nom_data = _query_nominatim(http, lat, lon, config, effective_timeout)
        except (requests.RequestException, ValueError) as exc:
            return GeoResolutionResult(
                status="GEO_API_FALLBACK",
                latitude=lat,
                longitude=lon,
                message=_format_http_fallback_reason(exc),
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
        district, locality = _extract_district_and_locality(address)
        admin_tier = _classify_administrative_tier(address)
        display_address = str(nom_data.get("display_name", "")).strip() or None

        road_tier = "LOCAL"
        road_ref: Optional[str] = None
        road_name: Optional[str] = None
        overpass_degraded = False
        note = "Location and road hierarchy resolved."

        try:
            elements = _query_overpass_roads(http, lat, lon, config, effective_timeout)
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
            _GEO_CACHE.set(cache_key, result)

        return result
    finally:
        if owns_session:
            http.close()