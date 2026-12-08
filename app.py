"""
CivicRoute — Citizen-in-the-Loop Civic Defect Classification & Administrative Routing UI.

Connects:
1. core.exif_gps          -> EXIF GPS extraction & India bounds validation
2. core.geo_router        -> OSM Nominatim (/search & /reverse) + Overpass (Road Tier)
3. core.vision_engine     -> CPU ONNX / Stub defect classification + 0.60 confidence gate
4. core.dossier_generator -> Deterministic Odisha & MP portal routing + DPDP-safe draft
"""

from __future__ import annotations

import hashlib
import io
from typing import Optional
import html

import folium
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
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
from core.vision_engine import (
    CLASS_NAMES,
    VisionPredictionResult,
    classify_defect_image,
)

DEFAULT_MAP_CENTER = (22.35, 81.50)  # Central view spanning Odisha & Madhya Pradesh
DEFAULT_MAP_ZOOM = 5


def _inject_civic_css() -> None:
    """Apply crisp, accessible light-civic styling and clear status badges."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .civic-header {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 6px solid #1D4ED8;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .civic-header h1 {
            margin: 0;
            font-size: 1.55rem;
            color: #0F172A;
        }
        .civic-header p {
            margin: 0.25rem 0 0 0;
            color: #475569;
            font-size: 0.95rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .badge-ok { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .badge-warn { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
        .badge-err { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
        .badge-info { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }
        .route-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .route-card h4 {
            margin: 0 0 0.45rem 0;
            color: #0F172A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_annotated_image(raw_bytes: bytes, vision_res: VisionPredictionResult) -> Image.Image:
    """Draw detected bounding boxes on a copy of the uploaded image."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        canvas = ImageOps.exif_transpose(img).convert("RGB")

    if not vision_res.detections:
        return canvas

    draw = ImageDraw.Draw(canvas)
    line_width = max(3, round(min(canvas.size) * 0.006))

    for det in vision_res.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = "#1D4ED8" if det.confidence >= 0.60 else "#D97706"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        label = f"{det.class_name} ({det.confidence:.0%})"
        text_y = max(4, y1 - 22)
        draw.rectangle([x1, text_y, x1 + len(label) * 8 + 10, text_y + 20], fill=color)
        draw.text((x1 + 5, text_y + 4), label, fill="#FFFFFF")

    return canvas


def _reset_upload_state(file_hash: str) -> None:
    """Reset per-photo session state whenever a different image is uploaded."""
    st.session_state["uploaded_file_hash"] = file_hash
    st.session_state["exif_result"] = None
    st.session_state["vision_result"] = None
    st.session_state["active_coords"] = None
    st.session_state["address_candidates"] = []
    st.session_state["address_search_msg"] = ""
    st.session_state["selected_address_label"] = None
    st.session_state["manual_full_address"] = ""
    st.session_state["manual_defect_choice"] = None
    st.session_state["manual_state"] = None
    st.session_state["manual_admin_tier"] = None


def _render_address_search_and_manual_entry() -> None:
    """
    Allow citizens to enter a full street/locality/village address (resolved via Nominatim /search)
    or directly specify full address + State + Urban/Rural tier if unmapped in OSM.
    """
    with st.form("address_search_form", clear_on_submit=False):
        query = st.text_input(
            "Enter Full Defect Address (Street, Locality/Village, District, State or PIN)",
            placeholder="e.g., Saheed Nagar, Bhubaneswar, Odisha  or  Station Road, Ratlam, MP",
            help="Do NOT enter personal phone numbers or Aadhaar IDs. Public street/landmark/ward details only.",
        )
        submitted = st.form_submit_button("Find Address & Jurisdiction", use_container_width=True)

    if submitted:
        status, candidates, msg = search_address_candidates(query, limit=5)
        st.session_state["address_search_msg"] = msg
        st.session_state["address_candidates"] = candidates
        # Clear any prior direct manual override when a fresh search is run
        st.session_state["manual_full_address"] = ""
        if status == "OK" and candidates:
            top = candidates[0]
            st.session_state["active_coords"] = (top.latitude, top.longitude)
            st.session_state["selected_address_label"] = top.display_name
        else:
            st.session_state["selected_address_label"] = None

    search_msg: str = st.session_state.get("address_search_msg", "")
    candidates: list[AddressSearchCandidate] = st.session_state.get("address_candidates", [])

    if search_msg and not candidates:
        st.warning(search_msg)

    if candidates:
        option_labels = [
            f"{c.display_name}  [{c.state or 'India'} · {c.administrative_tier}]"
            for c in candidates
        ]
        selected_idx = st.selectbox(
            f"Select matching address ({len(candidates)} found):",
            options=range(len(candidates)),
            format_func=lambda idx: option_labels[idx],
            key="address_candidate_picker",
        )
        chosen = candidates[selected_idx]
        if st.session_state.get("active_coords") != (chosen.latitude, chosen.longitude):
            st.session_state["active_coords"] = (chosen.latitude, chosen.longitude)
            st.session_state["selected_address_label"] = chosen.display_name
            st.rerun()

    with st.expander("Address not listed on map? Enter Full Address & Jurisdiction Manually"):
        with st.form("manual_jurisdiction_form", clear_on_submit=False):
            typed_addr = st.text_input(
                "Full Street / Ward / Gram Panchayat Address",
                value=st.session_state.get("manual_full_address", ""),
                placeholder="e.g., Ward 5, Near Primary School, Village Namli, Block Ratlam, MP",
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
                    "Area Type",
                    options=["Urban", "Rural"],
                    key="direct_manual_tier",
                )
            apply_manual = st.form_submit_button(
                "Use Manual Address & Jurisdiction", use_container_width=True
            )

        if apply_manual:
            if len(typed_addr.strip()) < 5:
                st.error("Please enter a complete street, ward, or village address (at least 5 characters).")
            else:
                st.session_state["active_coords"] = None
                st.session_state["manual_full_address"] = typed_addr.strip()
                st.session_state["manual_state"] = state_pick
                st.session_state["manual_admin_tier"] = tier_pick
                st.rerun()


def _render_pin_drop_map(current_coords: Optional[tuple[float, float]]) -> None:
    """Render an interactive Folium map so citizens can drop or fine-tune the exact defect pin."""
    center = current_coords if current_coords is not None else DEFAULT_MAP_CENTER
    zoom = 16 if current_coords is not None else DEFAULT_MAP_ZOOM

    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")
    if current_coords is not None:
        folium.Marker(
            location=current_coords,
            tooltip=f"Pinned Defect Site ({current_coords[0]:.5f}, {current_coords[1]:.5f})",
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(m)

    map_state = st_folium(
        m,
        height=300,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="civic_pin_drop_map",
    )

    if map_state and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        new_lat = round(float(clicked["lat"]), 6)
        new_lon = round(float(clicked["lng"]), 6)
        if current_coords != (new_lat, new_lon):
            is_valid, err_msg = validate_india_coordinates(new_lat, new_lon)
            if is_valid:
                st.session_state["active_coords"] = (new_lat, new_lon)
                st.session_state["manual_full_address"] = ""
                st.session_state["selected_address_label"] = None
                st.rerun()
            else:
                st.error(err_msg)


def _render_blueprint_panel(blueprint: ActionBlueprint) -> None:
    """Render the right-hand routing decision, fallback controls, or ready-to-copy dossier."""
    st.subheader("2. Administrative Jurisdiction & Grievance Dossier")

    if blueprint.status == "INVALID_COORDINATES":
        st.markdown('<span class="badge badge-err">INVALID_COORDINATES</span>', unsafe_allow_html=True)
        st.error(blueprint.message)
        return

    if blueprint.status == "GEO_API_FALLBACK":
        st.markdown('<span class="badge badge-warn">GEO_API_FALLBACK</span>', unsafe_allow_html=True)
        st.warning(blueprint.message)
        col_s, col_t = st.columns(2)
        with col_s:
            state_pick = st.selectbox(
                "Select State",
                options=["-- Select --", "Odisha", "Madhya Pradesh", "Other State"],
                key="fb_state_select",
            )
        with col_t:
            tier_pick = st.selectbox(
                "Select Administrative Tier",
                options=["-- Select --", "Urban", "Rural"],
                key="fb_tier_select",
            )
        if state_pick != "-- Select --" and tier_pick != "-- Select --":
            st.session_state["manual_state"] = state_pick
            st.session_state["manual_admin_tier"] = tier_pick
            st.rerun()
        return

    if blueprint.status == "UNSUPPORTED_REGION":
        st.markdown('<span class="badge badge-warn">UNSUPPORTED_REGION</span>', unsafe_allow_html=True)
        st.info(blueprint.message)
        for portal in blueprint.fallback_portals:
            st.markdown(f"**{portal.name}** — _{portal.scope}_")
            st.link_button(f"Open {portal.name} ↗", portal.url, use_container_width=True)
        return

    badges_html = f'<span class="badge badge-ok">State: {blueprint.state}</span>'
    if blueprint.administrative_tier:
        badges_html += f'<span class="badge badge-info">Tier: {blueprint.administrative_tier}</span>'
    road_label = (
        f"{blueprint.road_tier} ({blueprint.road_ref})"
        if blueprint.road_ref
        else blueprint.road_tier
    )
    badges_html += f'<span class="badge badge-info">Road: {road_label}</span>'
    if blueprint.geo_degraded:
        badges_html += '<span class="badge badge-warn">Manual / Partial Geo</span>'
    st.markdown(badges_html, unsafe_allow_html=True)

    if blueprint.status == "NEEDS_DEFECT_CONFIRMATION":
        st.markdown(
            '<span class="badge badge-warn">CONFIDENCE &lt; 0.60 — CONFIRMATION REQUIRED</span>',
            unsafe_allow_html=True,
        )
        st.warning(blueprint.message)
        choice = st.radio(
            "Confirm the civic defect category (or choose Other if unlisted):",
            options=list(blueprint.supported_defect_options),
            index=None,
            key="manual_defect_radio",
        )
        if choice is not None:
            st.session_state["manual_defect_choice"] = choice
            st.rerun()
        return

    if blueprint.status == "UNSUPPORTED_DEFECT":
        st.markdown('<span class="badge badge-err">UNSUPPORTED_DEFECT</span>', unsafe_allow_html=True)
        st.warning(blueprint.message)
        for portal in blueprint.fallback_portals:
            st.markdown(f"**{portal.name}:** {portal.scope}")
            st.link_button(f"Open {portal.name} ↗", portal.url, use_container_width=True)
        if st.button("Re-select Defect Category", use_container_width=True):
            st.session_state["manual_defect_choice"] = None
            st.rerun()
        return

    target = blueprint.primary_target
    assert target is not None

    card_lines = [
        '<div class="route-card">',
        f"<h4>Target Authority: {html.escape(target.authority)}</h4>",
    ]
    if target.mobile_app_name:
        card_lines.append(
            f'<p style="margin:0.2rem 0;"><strong>Recommended Dedicated App:</strong> '
            f"{html.escape(target.mobile_app_name)}</p>"
        )
    card_lines.extend(
        [
            f'<p style="margin:0.2rem 0;"><strong>Official Web Portal:</strong> {html.escape(target.portal_name)}</p>',
            f'<p style="margin:0.2rem 0;"><strong>Category / Path:</strong> <code>{html.escape(target.portal_category)}</code></p>',
            f'<p style="margin:0.2rem 0;"><strong>Jurisdiction Basis:</strong> {html.escape(target.jurisdiction_type)}</p>',
            f'<p style="margin:0.2rem 0; color:#334155;"><strong>SLA / Escalation Note:</strong> {html.escape(target.sla_note)}</p>',
            "</div>",
        ]
    )
    st.markdown("\n".join(card_lines), unsafe_allow_html=True)

    if target.helpline:
        st.info(f"Direct Helpline Number: **{target.helpline}**")

    landmark_note = st.text_input(
        "Optional Nearby Landmark (e.g., 'Opposite Primary School Gate' — do NOT enter phone or Aadhaar)",
        value=st.session_state.get("landmark_note", ""),
        key="landmark_input",
    )
    if landmark_note != st.session_state.get("landmark_note", ""):
        st.session_state["landmark_note"] = landmark_note
        st.rerun()

    st.markdown("**Ready-to-Copy Citizen Complaint** *(use the copy icon in the top-right corner of the box)*:")
    tab_short, tab_formal = st.tabs(
        [
            f"Short App / Portal Box ({len(blueprint.grievance_short)} chars)",
            "Formal Detailed Letter",
        ]
    )
    with tab_short:
        st.code(blueprint.grievance_short, language=None)
    with tab_formal:
        st.code(blueprint.grievance_body, language=None)

    # Action Buttons: prioritize dedicated municipal/PWD app when available, then web portal & escalation
    if target.mobile_app_url and target.mobile_app_name:
        st.link_button(
            f"Open {target.mobile_app_name} ↗",
            target.mobile_app_url,
            type="primary",
            use_container_width=True,
        )
        col_web, col_esc = st.columns(2)
        with col_web:
            st.link_button(
                f"Web Portal: {target.portal_name} ↗",
                target.portal_url,
                use_container_width=True,
            )
        with col_esc:
            if target.secondary_portal_url and target.secondary_portal_name:
                st.link_button(
                    f"Escalation: {target.secondary_portal_name} ↗",
                    target.secondary_portal_url,
                    use_container_width=True,
                )
    else:
        col_primary, col_secondary = st.columns(2)
        with col_primary:
            st.link_button(
                f"Launch {target.portal_name} ↗",
                target.portal_url,
                type="primary",
                use_container_width=True,
            )
        with col_secondary:
            if target.secondary_portal_url and target.secondary_portal_name:
                st.link_button(
                    f"Alternative / Escalation: {target.secondary_portal_name} ↗",
                    target.secondary_portal_url,
                    use_container_width=True,
                )

    if st.session_state.get("manual_defect_choice"):
        if st.button("Reset Manual Category Override"):
            st.session_state["manual_defect_choice"] = None
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="CivicRoute — Civic Defect & Jurisdiction Router",
        page_icon="🛣️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_civic_css()

    taxonomy = load_taxonomy()
    compliance = taxonomy.get("compliance_notice", {})

    st.markdown(
        """
        <div class="civic-header">
            <h1>CivicRoute — Civic Defect Classification &amp; Administrative Router</h1>
            <p>Upload a civic defect photo to identify the exact authority (ULB, Gram Panchayat, State PWD, or NHAI) in Odisha &amp; Madhya Pradesh and generate a ready-to-copy grievance draft.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload Civic Defect Photograph (JPG, JPEG, PNG, WebP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Photos taken with GPS enabled auto-fill location. Otherwise search by full address or drop a pin on the map.",
    )

    if uploaded is None:
        st.info(
            "Upload a photograph of a **pothole**, **garbage pile**, **damaged street light**, or **open drain/manhole** to begin."
        )
        with st.expander("Citizen Privacy & Compliance Notice", expanded=True):
            st.write(compliance.get("disclaimer", ""))
            for tip in compliance.get("safety_tips", []):
                st.markdown(f"- {tip}")
        return

    raw_bytes = uploaded.getvalue()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    if st.session_state.get("uploaded_file_hash") != file_hash:
        _reset_upload_state(file_hash)

    if st.session_state.get("exif_result") is None:
        exif_res: ExifLocationResult = extract_gps_from_image(raw_bytes)
        st.session_state["exif_result"] = exif_res
        if exif_res.has_valid_location and exif_res.latitude is not None and exif_res.longitude is not None:
            st.session_state["active_coords"] = (exif_res.latitude, exif_res.longitude)
    else:
        exif_res = st.session_state["exif_result"]

    if st.session_state.get("vision_result") is None:
        st.session_state["vision_result"] = classify_defect_image(raw_bytes)
    vision_res: VisionPredictionResult = st.session_state["vision_result"]

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("1. Evidence & Location Verification")
        annotated = _render_annotated_image(raw_bytes, vision_res)
        st.image(annotated, use_container_width=True)

        mode_label = (
            "ONNX Runtime (CPU)"
            if vision_res.engine_mode == "onnx"
            else "Stub Vision Mode (Step 7)"
        )
        st.caption(
            f"Engine: **{mode_label}** | Latency: **{vision_res.inference_ms:.1f} ms** | "
            f"Top Prediction: **{vision_res.predicted_class or 'None'}** ({vision_res.confidence:.0%})"
        )

        if vision_res.engine_mode == "stub":
            with st.expander("Stub Mode Test Controls (Before Step 8 ONNX Weights)"):
                sim_class = st.selectbox(
                    "Simulated Vision Class",
                    options=list(CLASS_NAMES),
                    index=CLASS_NAMES.index(vision_res.predicted_class)
                    if vision_res.predicted_class in CLASS_NAMES
                    else 0,
                    key="stub_sim_class",
                )
                sim_conf = st.slider(
                    "Simulated Confidence (slide < 0.60 to test manual gate)",
                    min_value=0.20,
                    max_value=0.98,
                    value=float(vision_res.confidence or 0.85),
                    step=0.02,
                    key="stub_sim_conf",
                )
                if st.button("Apply Stub Simulation", use_container_width=True):
                    st.session_state["vision_result"] = classify_defect_image(
                        raw_bytes,
                        force_stub=True,
                        stub_class=sim_class,
                        stub_confidence=sim_conf,
                    )
                    st.session_state["manual_defect_choice"] = None
                    st.rerun()

        active_coords: Optional[tuple[float, float]] = st.session_state.get("active_coords")
        manual_full_addr: str = st.session_state.get("manual_full_address", "")

        if exif_res.has_valid_location:
            st.success(f"EXIF GPS Verified: `{exif_res.latitude:.5f}, {exif_res.longitude:.5f}`")
            with st.expander("Search Different Address or Adjust Pin on Map"):
                _render_address_search_and_manual_entry()
                _render_pin_drop_map(active_coords)
        else:
            st.warning(exif_res.message)
            _render_address_search_and_manual_entry()
            st.caption("Or click directly on the map below to place/fine-tune the defect pin:")
            _render_pin_drop_map(active_coords)

    with right_col:
        active_coords = st.session_state.get("active_coords")
        manual_full_addr = st.session_state.get("manual_full_address", "")

        if active_coords is None and not manual_full_addr:
            st.subheader("2. Administrative Jurisdiction & Grievance Dossier")
            st.info(
                "Enter the full defect address on the left (or click a point on the map) to resolve the governing department and portal."
            )
        else:
            if active_coords is not None:
                lat, lon = active_coords
                geo_res: GeoResolutionResult = resolve_location(lat, lon)
                selected_label = st.session_state.get("selected_address_label")
                if selected_label and not geo_res.display_address:
                    geo_res = GeoResolutionResult(
                        status=geo_res.status,
                        latitude=geo_res.latitude,
                        longitude=geo_res.longitude,
                        state=geo_res.state,
                        district=geo_res.district,
                        locality=geo_res.locality,
                        administrative_tier=geo_res.administrative_tier,
                        road_tier=geo_res.road_tier,
                        road_ref=geo_res.road_ref,
                        road_name=geo_res.road_name,
                        display_address=selected_label,
                        overpass_degraded=geo_res.overpass_degraded,
                        from_cache=geo_res.from_cache,
                        message=geo_res.message,
                    )
            else:
                geo_res = GeoResolutionResult(
                    status="MANUAL_ADDRESS",
                    state=st.session_state.get("manual_state"),
                    administrative_tier=st.session_state.get("manual_admin_tier"),
                    display_address=manual_full_addr,
                    road_tier="LOCAL",
                    message="Full address and administrative tier entered manually.",
                )

            blueprint: ActionBlueprint = compile_action_blueprint(
                geo_res,
                vision_res,
                manual_defect_class=st.session_state.get("manual_defect_choice"),
                manual_state=st.session_state.get("manual_state"),
                manual_admin_tier=st.session_state.get("manual_admin_tier"),
                captured_at=exif_res.captured_at,
                citizen_landmark_note=st.session_state.get("landmark_note"),
                taxonomy=taxonomy,
            )
            _render_blueprint_panel(blueprint)

    st.divider()
    st.caption(
        f"**Disclaimer:** {compliance.get('disclaimer', '')} | "
        f"**Safety Tip:** {(compliance.get('safety_tips') or [''])[0]}"
    )


if __name__ == "__main__":
    main()