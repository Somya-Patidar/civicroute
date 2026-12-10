"""
CivicRoute — Citizen-in-the-Loop Civic Defect Classification & Administrative Routing App.

Orchestrates:
1. core.image_safety      -> 10 MB / 25 MP / JPEG-PNG-WebP allowlisted decoding
2. core.exif_gps          -> EXIF GPS extraction & India bounds validation
3. core.geo_router        -> OSM Nominatim (/search & /reverse) + Overpass geometry
4. core.vision_engine     -> CPU ONNX YOLO26n defect classification + 0.60 gate
5. core.dossier_generator -> Deterministic portal routing + clean citizen drafts
6. ui.components          -> Native Streamlit presentation primitives
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import folium
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_folium import st_folium

from core.dossier_generator import (
    ActionBlueprint,
    compile_action_blueprint,
    load_taxonomy,
)
from core.exif_gps import (
    ExifLocationResult,
    extract_gps_from_image,
    validate_india_coordinates,
)
from core.geo_router import (
    AddressSearchCandidate,
    GeoResolutionResult,
    resolve_location,
    search_address_candidates,
)
from core.image_safety import (
    ImageValidationError,
    open_validated_image,
    read_bounded_bytes,
)
from core.vision_engine import (
    VisionPredictionResult,
    classify_defect_image,
)
from ui.components import (
    CLASS_LABELS,
    inject_minimal_styles,
    render_blueprint_panel,
    render_detection_summary,
    render_empty_state,
    render_exif_gps_card,
    render_footer,
    render_header,
    render_waiting_for_location,
)
from ui.capture_location import capture_location_prompt

DEFAULT_MAP_CENTER = (22.35, 81.50)
DEFAULT_MAP_ZOOM = 5

_STATE_DEFAULTS: dict[str, Any] = {
    "uploaded_file_hash": None,
    "exif_result": None,
    "vision_result": None,
    "annotated_preview": None,
    "location_source": "none",
    "map_revision": 0,
    "active_coords": None,
    "selected_address_label": None,
    "manual_full_address": "",
    "manual_municipality": None,
    "manual_state": None,
    "manual_admin_tier": None,
    "manual_road_tier": None,
    "address_candidates": [],
    "address_search_msg": "",
    "applied_candidate_idx": None,
    "manual_defect_choice": None,
    "landmark_note": "",
    "cached_geo_key": None,
    "cached_geo_result": None,
}


@st.cache_data(show_spinner=False)
def _get_taxonomy() -> dict[str, Any]:
    """Load and cache the static portal taxonomy configuration."""
    return load_taxonomy()


def _init_session_state() -> None:
    """Defensively initialize all session-state keys before reading them."""
    for key, default in _STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(default) if isinstance(default, list) else default


def _render_annotated_image(raw_bytes: bytes, vision_res: VisionPredictionResult) -> Image.Image:
    """Draw detected bounding boxes on a validated RGB copy of the uploaded image."""
    canvas = open_validated_image(raw_bytes, decode_rgb=True)
    if not vision_res.detections:
        canvas.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        return canvas

    original_width, original_height = canvas.size
    canvas.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    scale_x = canvas.width / original_width
    scale_y = canvas.height / original_height
    draw = ImageDraw.Draw(canvas)
    line_width = max(3, round(min(canvas.size) * 0.006))

    for det in vision_res.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        x1, y1, x2, y2 = x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y
        color = "#2563EB" if det.confidence >= 0.60 else "#D97706"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        label = f"{CLASS_LABELS.get(det.class_name, det.class_name)} ({det.confidence:.0%})"
        text_y = max(4, y1 - 22)
        draw.rectangle([x1, text_y, x1 + len(label) * 7 + 12, text_y + 20], fill=color)
        draw.text((x1 + 6, text_y + 4), label, fill="#FFFFFF")

    return canvas


def _set_location_state(
    *,
    source: str,
    coords: Optional[tuple[float, float]] = None,
    selected_label: Optional[str] = None,
    manual_address: str = "",
    manual_municipality: Optional[str] = None,
    manual_state: Optional[str] = None,
    manual_admin_tier: Optional[str] = None,
    clear_search_candidates: bool = True,
) -> None:
    """
    Atomically transition location state and wipe overrides from prior locations
    so stale manual state or search candidates never hijack a new pin/address.
    """
    st.session_state["location_source"] = source
    st.session_state["active_coords"] = coords
    st.session_state["selected_address_label"] = selected_label
    st.session_state["manual_full_address"] = manual_address
    st.session_state["manual_municipality"] = manual_municipality
    st.session_state["manual_state"] = manual_state
    st.session_state["manual_admin_tier"] = manual_admin_tier
    st.session_state["manual_road_tier"] = None
    st.session_state["cached_geo_key"] = None
    st.session_state["cached_geo_result"] = None
    if source != "map":
        st.session_state["map_revision"] += 1

    if clear_search_candidates:
        st.session_state["address_candidates"] = []
        st.session_state["address_search_msg"] = ""
        st.session_state["applied_candidate_idx"] = None


def _reset_upload_state(file_hash: str | None) -> None:
    """Reset per-photo session state whenever a different image is uploaded."""
    st.session_state["uploaded_file_hash"] = file_hash
    st.session_state["exif_result"] = None
    st.session_state["vision_result"] = None
    st.session_state["annotated_preview"] = None
    st.session_state["manual_defect_choice"] = None
    st.session_state["landmark_note"] = ""
    _set_location_state(source="none", clear_search_candidates=True)


def _render_pin_drop_map(current_coords: Optional[tuple[float, float]]) -> None:
    """Interactive Folium map for dropping or fine-tuning the exact defect pin."""
    center = current_coords if current_coords is not None else DEFAULT_MAP_CENTER
    zoom = 16 if current_coords is not None else DEFAULT_MAP_ZOOM

    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")
    if current_coords is not None:
        folium.Marker(
            location=current_coords,
            tooltip=f"Pinned Site ({current_coords[0]:.5f}, {current_coords[1]:.5f})",
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(m)

    map_state = st_folium(
        m,
        height=275,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key=f"civic_pin_drop_map_{st.session_state['map_revision']}",
    )

    if map_state and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        new_lat = round(float(clicked["lat"]), 6)
        new_lon = round(float(clicked["lng"]), 6)
        if current_coords != (new_lat, new_lon):
            is_valid, err_msg = validate_india_coordinates(new_lat, new_lon)
            if is_valid:
                _set_location_state(
                    source="map",
                    coords=(new_lat, new_lon),
                    clear_search_candidates=True,
                )
                st.rerun()
            else:
                st.error(err_msg)


def _render_location_tabs(current_coords: Optional[tuple[float, float]]) -> None:
    """Tabbed location picker: Search Address, Drop Map Pin, or Enter Manually."""
    tab_search, tab_map, tab_manual = st.tabs(
        [
            ":material/search: Search address",
            ":material/pin_drop: Map pin",
            ":material/edit_location_alt: Manual entry",
        ]
    )

    with tab_search:
        with st.form("address_search_form", clear_on_submit=False):
            query = st.text_input(
                "Street, locality, village, or PIN code",
                placeholder="e.g., MG Road, Ward 12, or 6-digit PIN code",
                help="Enter a public street, locality, village, or PIN code (no personal contact details).",
                key="address_search_input",
            )
            submitted = st.form_submit_button(
                "Search address",
                type="secondary",
                icon=":material/search:",
                width="stretch",
            )

        if submitted:
            with st.spinner("Searching address..."):
                status, candidates, msg = search_address_candidates(query, limit=5)
            st.session_state["address_search_msg"] = msg
            st.session_state["address_candidates"] = candidates
            if status == "OK" and candidates:
                top = candidates[0]
                st.session_state["applied_candidate_idx"] = 0
                st.session_state["address_candidate_picker"] = 0
                _set_location_state(
                    source="search",
                    coords=(top.latitude, top.longitude),
                    selected_label=top.display_name,
                    clear_search_candidates=False,
                )
                st.rerun()
            else:
                st.session_state["applied_candidate_idx"] = None

        search_msg: str = st.session_state["address_search_msg"]
        candidates: list[AddressSearchCandidate] = st.session_state["address_candidates"]

        if search_msg and not candidates:
            st.warning(search_msg)

        if candidates and st.session_state["location_source"] == "search":
            option_labels = [
                f"{c.display_name}  [{c.state or 'India'} · {c.administrative_tier}]"
                for c in candidates
            ]
            selected_idx = st.selectbox(
                f"Matching locations ({len(candidates)})",
                options=range(len(candidates)),
                format_func=lambda idx: option_labels[idx],
                key="address_candidate_picker",
            )
            if selected_idx != st.session_state["applied_candidate_idx"]:
                chosen = candidates[selected_idx]
                st.session_state["applied_candidate_idx"] = selected_idx
                _set_location_state(
                    source="search",
                    coords=(chosen.latitude, chosen.longitude),
                    selected_label=chosen.display_name,
                    clear_search_candidates=False,
                )
                st.rerun()

    with tab_map:
        st.caption("Click anywhere on the map to pin the defect site.")
        _render_pin_drop_map(current_coords)

    with tab_manual:
        with st.form("manual_jurisdiction_form", clear_on_submit=False):
            typed_addr = st.text_input(
                "Street, ward, or Gram Panchayat address",
                value=st.session_state["manual_full_address"],
                placeholder="e.g., Ward 5, Main Market Road, Near Bus Stand",
                key="manual_address_input",
            )
            typed_city = st.text_input(
                "City or town (optional)",
                value=st.session_state["manual_municipality"] or "",
                placeholder="e.g., City or town name for municipal routing",
                key="manual_city_input",
            )
            col_s, col_t = st.columns(2)
            with col_s:
                state_pick = st.selectbox(
                    "State",
                    options=["Odisha", "Madhya Pradesh", "Other State"],
                    key="direct_manual_state",
                )
            with col_t:
                tier_pick = st.selectbox(
                    "Area type",
                    options=["Urban", "Rural"],
                    key="direct_manual_tier",
                )
            apply_manual = st.form_submit_button(
                "Apply manual location",
                type="secondary",
                icon=":material/check:",
                width="stretch",
            )

        if apply_manual:
            if len(typed_addr.strip()) < 5:
                st.error("Enter at least 5 characters for the street, ward, or village address.")
            else:
                _set_location_state(
                    source="manual",
                    coords=None,
                    manual_address=typed_addr.strip(),
                    manual_municipality=typed_city.strip() or None,
                    manual_state=state_pick,
                    manual_admin_tier=tier_pick,
                    clear_search_candidates=True,
                )
                st.rerun()


def _resolve_active_geo() -> GeoResolutionResult:
    """Resolve or retrieve cached GeoResolutionResult for the active location."""
    location_source: str = st.session_state["location_source"]

    if location_source == "manual":
        return GeoResolutionResult(
            status="MANUAL_ADDRESS",
            state=st.session_state["manual_state"],
            municipality=st.session_state["manual_municipality"],
            administrative_tier=st.session_state["manual_admin_tier"],
            display_address=st.session_state["manual_full_address"],
            road_tier="LOCAL",
            message="Full address and administrative tier entered manually.",
        )

    active_coords = st.session_state["active_coords"]
    assert active_coords is not None

    if (
        st.session_state["cached_geo_key"] == active_coords
        and st.session_state["cached_geo_result"] is not None
    ):
        return st.session_state["cached_geo_result"]

    lat, lon = active_coords
    with st.spinner("Resolving jurisdiction and road hierarchy..."):
        geo_res = resolve_location(lat, lon)

    selected_label = st.session_state["selected_address_label"]
    if selected_label and not geo_res.display_address:
        geo_res = GeoResolutionResult(
            status=geo_res.status,
            latitude=geo_res.latitude,
            longitude=geo_res.longitude,
            state=geo_res.state,
            district=geo_res.district,
            municipality=geo_res.municipality,
            locality=geo_res.locality,
            administrative_tier=geo_res.administrative_tier,
            road_tier=geo_res.road_tier,
            road_ref=geo_res.road_ref,
            road_name=geo_res.road_name,
            road_tier_ambiguous=geo_res.road_tier_ambiguous,
            nearby_highway_tier=geo_res.nearby_highway_tier,
            nearby_highway_ref=geo_res.nearby_highway_ref,
            nearby_highway_name=geo_res.nearby_highway_name,
            nearby_local_road_name=geo_res.nearby_local_road_name,
            display_address=selected_label,
            overpass_degraded=geo_res.overpass_degraded,
            from_cache=geo_res.from_cache,
            message=geo_res.message,
        )

    st.session_state["cached_geo_key"] = active_coords
    st.session_state["cached_geo_result"] = geo_res
    return geo_res


def main() -> None:
    st.set_page_config(
        page_title="CivicRoute — Civic Defect & Authority Router",
        page_icon=":material/alt_route:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    inject_minimal_styles()

    taxonomy = _get_taxonomy()
    compliance = taxonomy.get("compliance_notice", {})

    render_header(compliance)

    uploaded = st.file_uploader(
        "Upload a civic defect photograph (JPG, PNG, or WebP · max 10 MB)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Take a photo or choose a saved original. CivicRoute uses photo GPS when available.",
        key="defect_photo_uploader",
        max_upload_size=10,
    )

    if uploaded is None:
        if st.session_state["uploaded_file_hash"] is not None:
            _reset_upload_state(None)
        render_empty_state()
        render_footer(str(compliance.get("disclaimer", "")))
        return

    try:
        raw_bytes = read_bounded_bytes(uploaded)
    except ImageValidationError as exc:
        st.error(str(exc))
        return

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    if st.session_state["uploaded_file_hash"] != file_hash:
        _reset_upload_state(file_hash)

    if st.session_state["exif_result"] is None:
        st.session_state["exif_result"] = extract_gps_from_image(raw_bytes)
    exif_res: ExifLocationResult = st.session_state["exif_result"]

    if exif_res.status == "READ_ERROR":
        st.error(exif_res.message)
        return

    if st.session_state["vision_result"] is None:
        with st.spinner("Analyzing uploaded photograph..."):
            st.session_state["vision_result"] = classify_defect_image(raw_bytes)
    vision_res: VisionPredictionResult = st.session_state["vision_result"]

    if vision_res.status == "READ_ERROR":
        st.error(vision_res.message)
        return

    if st.session_state["annotated_preview"] is None:
        try:
            st.session_state["annotated_preview"] = _render_annotated_image(raw_bytes, vision_res)
        except ImageValidationError as exc:
            st.error(str(exc))
            return

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        st.markdown("#### 1. Evidence & Location")
        with st.container(border=True):
            st.image(st.session_state["annotated_preview"], width="stretch")

        render_detection_summary(vision_res)

        active_coords: Optional[tuple[float, float]] = st.session_state["active_coords"]
        location_source: str = st.session_state["location_source"]

        if exif_res.has_valid_location and exif_res.latitude is not None and exif_res.longitude is not None:
            if render_exif_gps_card(exif_res, location_source):
                _set_location_state(
                    source="exif",
                    coords=(exif_res.latitude, exif_res.longitude),
                    clear_search_candidates=True,
                )
                st.rerun()

        else:
            if location_source == "capture" and active_coords is not None:
                st.success("Device location captured")
                latitude, longitude = active_coords
                st.caption(f"Coordinates {latitude:.5f}, {longitude:.5f}")
            else:
                coordinates = capture_location_prompt(file_hash)
                if coordinates is not None:
                    _set_location_state(source="capture", coords=coordinates)
                    st.rerun()

        st.markdown("**Set or change the defect location**")
        _render_location_tabs(active_coords)

    with right_col:
        location_source = st.session_state["location_source"]
        active_coords = st.session_state["active_coords"]
        manual_full_addr: str = st.session_state["manual_full_address"]

        if location_source == "none" or (active_coords is None and not manual_full_addr):
            render_waiting_for_location(exif_res.has_valid_location)
        else:
            geo_res = _resolve_active_geo()
            blueprint: ActionBlueprint = compile_action_blueprint(
                geo_res,
                vision_res,
                manual_defect_class=st.session_state["manual_defect_choice"],
                manual_state=st.session_state["manual_state"],
                manual_admin_tier=st.session_state["manual_admin_tier"],
                manual_road_tier=st.session_state["manual_road_tier"],
                captured_at=exif_res.captured_at,
                citizen_landmark_note=st.session_state["landmark_note"],
                taxonomy=taxonomy,
            )

            actions = render_blueprint_panel(
                blueprint,
                landmark_note=st.session_state["landmark_note"],
                has_defect_override=bool(st.session_state["manual_defect_choice"]),
                has_road_override=bool(st.session_state["manual_road_tier"]),
            )

            if "fallback_geo" in actions:
                st.session_state["manual_state"], st.session_state["manual_admin_tier"] = actions["fallback_geo"]
                st.rerun()
            if "defect_choice" in actions:
                st.session_state["manual_defect_choice"] = actions["defect_choice"]
                st.rerun()
            if "road_tier" in actions:
                st.session_state["manual_road_tier"] = actions["road_tier"]
                st.rerun()
            if "landmark_note" in actions:
                st.session_state["landmark_note"] = actions["landmark_note"]
                st.rerun()
            if actions.get("reset_defect"):
                st.session_state["manual_defect_choice"] = None
                st.rerun()
            if actions.get("reset_road"):
                st.session_state["manual_road_tier"] = None
                st.rerun()

    render_footer(str(compliance.get("disclaimer", "")))


if __name__ == "__main__":
    main()
