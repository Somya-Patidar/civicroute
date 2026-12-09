"""
Geospatial and Road-Hierarchy Resolution Engine for CivicRoute.

Supports:
1. Forward Address Geocoding (OSM Nominatim /search) for citizen-entered addresses.
2. Reverse Geocoding (OSM Nominatim /reverse) for EXIF GPS or map pin-drops.
3. Geometric road corridor classification (NH, SH_MDR, LOCAL) within 25m via
   OSM Overpass QL (`out geom;`) with parallel-road ambiguity detection.
4. Strict upstream JSON validation, bounded 1h TTL+LRU caching with SHA-256
   hashed search keys, non-blocking bounded 1 req/s OSM throttling (sized for
   single-worker deployment; multi-replica deployments require a shared rate
   limiter or dedicated geocoder), and fail-fast GEO_API_FALLBACK degradation.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

import requests

from core.exif_gps import validate_india_coordinates

_NH_REF_PATTERN = re.compile(r"\bNH[\s\-]?\d+[A-Z]?\b", re.IGNORECASE)
_SH_MDR_REF_PATTERN = re.compile(r"\b(?:SH|MDR)[\s\-]?\d+[A-Z]?\b", re.IGNORECASE)

_STATE_NORMALIZATION = {
    "orissa": "Odisha",
    "odisha": "Odisha",
    "madhya pradesh": "Madhya Pradesh",
}

_NON_VEHICLE_HIGHWAYS = frozenset(
    {"footway", "path", "pedestrian", "cycleway", "steps", "bridleway", "corridor", "track"}
)
_LOCAL_ONLY_HIGHWAYS = frozenset({"service", "residential", "living_street"})


class _RateLimitQueueExceeded(Exception):
    """Raised when waiting for a Nominatim throttle slot would exceed max_queue_wait_sec."""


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
    max_queue_wait_sec: float = float(
        os.getenv("CIVICROUTE_NOMINATIM_MAX_WAIT_SEC", "3.0")
    )
    cache_max_size: int = int(os.getenv("CIVICROUTE_GEO_CACHE_MAX_SIZE", "512"))
    cache_ttl_sec: float = float(os.getenv("CIVICROUTE_GEO_CACHE_TTL_SEC", "3600.0"))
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
    municipality: Optional[str] = None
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
    municipality: Optional[str] = None
    locality: Optional[str] = None
    administrative_tier: Optional[str] = None  # "Urban" | "Rural"
    road_tier: str = "LOCAL"  # "NH" | "SH_MDR" | "LOCAL"
    road_ref: Optional[str] = None
    road_name: Optional[str] = None
    road_tier_ambiguous: bool = False
    nearby_highway_tier: Optional[str] = None
    nearby_highway_ref: Optional[str] = None
    nearby_highway_name: Optional[str] = None
    nearby_local_road_name: Optional[str] = None
    display_address: Optional[str] = None
    overpass_degraded: bool = False
    from_cache: bool = False
    message: str = ""


class _BoundedTTLCache:
    """Thread-safe LRU cache with monotonic per-entry TTL expiration."""

    def __init__(self, max_size: int = 512, ttl_sec: float = 3600.0) -> None:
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
    """
    Thread-safe slot-reservation throttle for OSM Nominatim's 1 req/s policy.

    Reserves a future slot under the lock, fails fast if the wait would exceed
    max_wait_sec, and releases the lock BEFORE sleeping so concurrent callers
    are never blocked on I/O or sleep.
    """

    def __init__(self) -> None:
        self._next_slot_ts: float = 0.0
        self._lock = threading.Lock()

    def wait_for_slot(
        self, min_interval_sec: float, max_wait_sec: float = 3.0
    ) -> None:
        if min_interval_sec <= 0.0:
            return

        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_slot_ts)
            wait_time = scheduled - now
            if wait_time > max_wait_sec:
                raise _RateLimitQueueExceeded(
                    f"Geocoding queue wait ({wait_time:.1f}s) exceeded limit ({max_wait_sec:.1f}s)."
                )
            self._next_slot_ts = scheduled + min_interval_sec

        if wait_time > 0.0:
            time.sleep(wait_time)

    def reset(self) -> None:
        with self._lock:
            self._next_slot_ts = 0.0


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
    session.trust_env = False
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "application/json",
            "Accept-Language": "en",
        }
    )
    return session


def _clean_str(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    return cleaned or None


def _normalize_state_name(raw_state: Any) -> str:
    cleaned = _clean_str(raw_state) or ""
    return _STATE_NORMALIZATION.get(cleaned.lower(), cleaned)


def _classify_administrative_tier(address: dict[str, Any]) -> str:
    urban_keys = ("city", "town", "municipality", "city_district", "borough", "quarter")
    for key in urban_keys:
        if _clean_str(address.get(key)):
            return "Urban"

    admin_blob = " ".join(
        _clean_str(address.get(k)) or ""
        for k in ("county", "state_district", "suburb", "local_authority")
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

    if _clean_str(address.get("village")) or _clean_str(address.get("hamlet")):
        return "Rural"

    if _clean_str(address.get("suburb")):
        return "Urban"

    return "Rural"


def _extract_municipality(address: dict[str, Any]) -> Optional[str]:
    for key in ("city", "town", "municipality", "city_district"):
        val = _clean_str(address.get(key))
        if val:
            return val
    return None


def _extract_district_and_locality(address: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    district = (
        _clean_str(address.get("state_district"))
        or _clean_str(address.get("county"))
        or _clean_str(address.get("district"))
    )
    locality = (
        _clean_str(address.get("suburb"))
        or _clean_str(address.get("neighbourhood"))
        or _clean_str(address.get("village"))
        or _clean_str(address.get("town"))
        or _clean_str(address.get("city"))
    )
    return district, locality


def _distance_to_way_m(lat: float, lon: float, geometry: Any) -> Optional[float]:
    if not isinstance(geometry, list) or not geometry:
        return None

    cos_lat = math.cos(math.radians(lat))
    pts: list[tuple[float, float]] = []
    for node in geometry:
        if not isinstance(node, dict):
            continue
        try:
            nlat = float(node["lat"])
            nlon = float(node["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(nlat) and math.isfinite(nlon)):
            continue
        x = (nlon - lon) * 111320.0 * cos_lat
        y = (nlat - lat) * 110540.0
        pts.append((x, y))

    if not pts:
        return None
    if len(pts) == 1:
        return math.hypot(pts[0][0], pts[0][1])

    best = float("inf")
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        dx = x2 - x1
        dy = y2 - y1
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-12:
            dist = math.hypot(x1, y1)
        else:
            t = max(0.0, min(1.0, -(x1 * dx + y1 * dy) / seg_len_sq))
            dist = math.hypot(x1 + t * dx, y1 + t * dy)
        if dist < best:
            best = dist

    return best if math.isfinite(best) else None


@dataclass(frozen=True)
class _RoadClassification:
    road_tier: str = "LOCAL"
    road_ref: Optional[str] = None
    road_name: Optional[str] = None
    ambiguous: bool = False
    nearby_highway_tier: Optional[str] = None
    nearby_highway_ref: Optional[str] = None
    nearby_highway_name: Optional[str] = None
    nearby_local_road_name: Optional[str] = None


def _classify_road_elements(
    elements: list[Any],
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> _RoadClassification:
    highway_candidates: list[tuple[float, int, str, Optional[str], Optional[str]]] = []
    local_candidates: list[tuple[float, Optional[str]]] = []

    for el in elements:
        if not isinstance(el, dict):
            continue
        tags = el.get("tags")
        if not isinstance(tags, dict) or not tags:
            continue

        hw_type = (_clean_str(tags.get("highway")) or "").lower()
        if hw_type in _NON_VEHICLE_HIGHWAYS:
            continue

        ref_raw = _clean_str(tags.get("ref")) or ""
        name_raw = _clean_str(tags.get("name"))

        dist = (
            _distance_to_way_m(lat, lon, el.get("geometry"))
            if (lat is not None and lon is not None)
            else None
        )
        sort_dist = dist if dist is not None else float("inf")

        is_local_only = hw_type in _LOCAL_ONLY_HIGHWAYS
        if not is_local_only and ref_raw and _NH_REF_PATTERN.search(ref_raw):
            highway_candidates.append((sort_dist, 0, "NH", ref_raw, name_raw))
        elif not is_local_only and ref_raw and _SH_MDR_REF_PATTERN.search(ref_raw):
            highway_candidates.append((sort_dist, 1, "SH_MDR", ref_raw, name_raw))
        else:
            label = name_raw or (f"{hw_type.replace('_', ' ').title()} Road" if hw_type else "Local Street")
            local_candidates.append((sort_dist, label))

    if not highway_candidates and not local_candidates:
        return _RoadClassification()

    highway_candidates.sort(key=lambda item: (item[0], item[1]))
    local_candidates.sort(key=lambda item: item[0])

    if highway_candidates and not local_candidates:
        _, _, tier, ref, name = highway_candidates[0]
        return _RoadClassification(road_tier=tier, road_ref=ref, road_name=name, ambiguous=False)

    if local_candidates and not highway_candidates:
        _, local_name = local_candidates[0]
        return _RoadClassification(road_tier="LOCAL", road_name=local_name, ambiguous=False)

    hw_dist, _, hw_tier, hw_ref, hw_name = highway_candidates[0]
    loc_dist, loc_name = local_candidates[0]

    if math.isfinite(hw_dist) and math.isfinite(loc_dist) and loc_dist < hw_dist:
        default_tier, default_ref, default_name = "LOCAL", None, loc_name
    else:
        default_tier, default_ref, default_name = hw_tier, hw_ref, hw_name

    return _RoadClassification(
        road_tier=default_tier,
        road_ref=default_ref,
        road_name=default_name,
        ambiguous=True,
        nearby_highway_tier=hw_tier,
        nearby_highway_ref=hw_ref,
        nearby_highway_name=hw_name,
        nearby_local_road_name=loc_name,
    )


def _format_http_fallback_reason(exc: Exception) -> str:
    if isinstance(exc, _RateLimitQueueExceeded):
        return (
            "Geocoding queue is currently busy. Please wait a few seconds and retry, "
            "or select State and Urban/Rural tier manually."
        )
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
    Uses SHA-256 hashed cache keys to avoid retaining raw typed address text.
    """
    cleaned_query = " ".join(address_query.strip().split())
    if len(cleaned_query) < 3:
        return "INVALID_QUERY", [], "Please enter at least 3 characters (e.g., locality, street, village, or PIN code)."

    effective_timeout = timeout if timeout is not None else config.timeout_sec
    effective_limit = max(1, min(10, limit))
    _SEARCH_CACHE.configure(max_size=config.cache_max_size, ttl_sec=config.cache_ttl_sec)

    query_digest = hashlib.sha256(cleaned_query.lower().encode("utf-8")).hexdigest()
    cache_key = (query_digest, effective_limit)
    if use_cache:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None:
            status_c, cands_c, msg_c = cached
            return status_c, list(cands_c), msg_c

    http = session or _build_session(config.user_agent)
    owns_session = session is None

    try:
        try:
            _RATE_LIMITER.wait_for_slot(
                config.min_request_interval_sec, config.max_queue_wait_sec
            )
            params = {
                "q": cleaned_query,
                "format": "jsonv2",
                "addressdetails": 1,
                "countrycodes": "in",
                "limit": effective_limit,
            }
            resp = http.get(config.nominatim_search_url, params=params, timeout=effective_timeout)
            resp.raise_for_status()
            raw_items = resp.json()
        except (_RateLimitQueueExceeded, requests.RequestException, ValueError) as exc:
            return "GEO_API_FALLBACK", [], _format_http_fallback_reason(exc)

        if not isinstance(raw_items, list):
            return (
                "GEO_API_FALLBACK",
                [],
                "Geocoding service returned an unexpected response format. Please select State and Urban/Rural tier manually.",
            )

        if not raw_items:
            msg = (
                "No exact map match found for the entered address. "
                "Try adding district/state (e.g., 'Namli, Ratlam, MP'), drop a pin on the map, or enter State & Area Tier manually below."
            )
            if use_cache:
                _SEARCH_CACHE.set(cache_key, ("NO_RESULTS", (), msg))
            return "NO_RESULTS", [], msg

        candidates: list[AddressSearchCandidate] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            try:
                lat = round(float(item["lat"]), 6)
                lon = round(float(item["lon"]), 6)
            except (KeyError, ValueError, TypeError):
                continue

            is_valid, _ = validate_india_coordinates(lat, lon)
            if not is_valid:
                continue

            raw_addr = item.get("address")
            addr = raw_addr if isinstance(raw_addr, dict) else {}
            state = _normalize_state_name(addr.get("state")) or None
            municipality = _extract_municipality(addr)
            district, locality = _extract_district_and_locality(addr)
            admin_tier = _classify_administrative_tier(addr)
            display_name = _clean_str(item.get("display_name")) or "Matched Indian Location"

            candidates.append(
                AddressSearchCandidate(
                    display_name=display_name,
                    latitude=lat,
                    longitude=lon,
                    state=state,
                    district=district,
                    municipality=municipality,
                    locality=locality,
                    administrative_tier=admin_tier,
                )
            )

        if not candidates:
            return "NO_RESULTS", [], "No valid Indian coordinates returned for the entered address."

        msg = f"Found {len(candidates)} matching location(s)."
        if use_cache:
            _SEARCH_CACHE.set(cache_key, ("OK", tuple(candidates), msg))
        return "OK", candidates, msg
    finally:
        if owns_session:
            http.close()


def _query_nominatim(
    session: requests.Session, lat: float, lon: float, config: GeoRouterConfig, timeout: float
) -> dict[str, Any]:
    _RATE_LIMITER.wait_for_slot(
        config.min_request_interval_sec, config.max_queue_wait_sec
    )
    params = {
        "format": "jsonv2",
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "zoom": 18,
        "addressdetails": 1,
    }
    resp = session.get(config.nominatim_url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise ValueError("Nominatim reverse payload is not a JSON object.")
    return payload


def _query_overpass_roads(
    session: requests.Session, lat: float, lon: float, config: GeoRouterConfig, timeout: float
) -> list[Any]:
    query = f'[out:json][timeout:5];way(around:25,{lat:.6f},{lon:.6f})["highway"];out geom;'
    resp = session.post(config.overpass_url, data={"data": query}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise ValueError("Overpass payload is not a JSON object.")
    elements = payload.get("elements")
    if elements is None:
        return []
    if not isinstance(elements, list):
        raise ValueError("Overpass 'elements' field is not a list.")
    return elements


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
    Resolve coordinates into administrative jurisdiction and geometric road corridor tier.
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
                municipality=cached.municipality,
                locality=cached.locality,
                administrative_tier=cached.administrative_tier,
                road_tier=cached.road_tier,
                road_ref=cached.road_ref,
                road_name=cached.road_name,
                road_tier_ambiguous=cached.road_tier_ambiguous,
                nearby_highway_tier=cached.nearby_highway_tier,
                nearby_highway_ref=cached.nearby_highway_ref,
                nearby_highway_name=cached.nearby_highway_name,
                nearby_local_road_name=cached.nearby_local_road_name,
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
        except (_RateLimitQueueExceeded, requests.RequestException, ValueError, TypeError) as exc:
            return GeoResolutionResult(
                status="GEO_API_FALLBACK",
                latitude=lat,
                longitude=lon,
                message=_format_http_fallback_reason(exc),
            )

        raw_address = nom_data.get("address")
        if not isinstance(raw_address, dict) or not raw_address:
            return GeoResolutionResult(
                status="GEO_API_FALLBACK",
                latitude=lat,
                longitude=lon,
                message="No administrative address returned for coordinates. Please select State and Urban/Rural tier manually.",
            )

        state = _normalize_state_name(raw_address.get("state"))
        municipality = _extract_municipality(raw_address)
        district, locality = _extract_district_and_locality(raw_address)
        admin_tier = _classify_administrative_tier(raw_address)
        display_address = _clean_str(nom_data.get("display_name"))

        road_cls = _RoadClassification()
        overpass_degraded = False
        note = "Location and road hierarchy resolved."

        try:
            elements = _query_overpass_roads(http, lat, lon, config, effective_timeout)
            road_cls = _classify_road_elements(elements, lat=lat, lon=lon)
        except (requests.RequestException, ValueError, TypeError):
            overpass_degraded = True
            note = "Administrative region resolved; road-tier lookup unavailable (defaulted to local road)."

        result = GeoResolutionResult(
            status="OK",
            latitude=lat,
            longitude=lon,
            state=state or None,
            district=district,
            municipality=municipality,
            locality=locality,
            administrative_tier=admin_tier,
            road_tier=road_cls.road_tier,
            road_ref=road_cls.road_ref,
            road_name=road_cls.road_name,
            road_tier_ambiguous=road_cls.ambiguous,
            nearby_highway_tier=road_cls.nearby_highway_tier,
            nearby_highway_ref=road_cls.nearby_highway_ref,
            nearby_highway_name=road_cls.nearby_highway_name,
            nearby_local_road_name=road_cls.nearby_local_road_name,
            display_address=display_address,
            overpass_degraded=overpass_degraded,
            from_cache=False,
            message=note,
        )

        if use_cache and not overpass_degraded:
            _GEO_CACHE.set(cache_key, result)

        return result
    finally:
        if owns_session:
            http.close()