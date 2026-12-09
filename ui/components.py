"""
Reusable native Streamlit UI components for CivicRoute.

Pure presentation layer: zero backend API calls and zero direct session-state
mutations. All user interactions return lightweight action flags to app.py.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import streamlit as st

from core.dossier_generator import ActionBlueprint
from core.exif_gps import ExifLocationResult
from core.vision_engine import VisionPredictionResult

CLASS_LABELS: dict[str, str] = {
    "pothole": "Road Pothole",
    "garbage_pile": "Garbage Pile",
    "street_light": "Street Light",
    "open_drain_manhole": "Open Drain / Manhole",
}


def _safe_md(text: object) -> str:
    """Escape inline Markdown control characters so external API strings render safely."""
    cleaned = " ".join(str(text).split())
    return re.sub(r"([\\`*_~\[\]$])", r"\\\1", cleaned)


def _badge_md(label: str, color: str = "gray", icon: Optional[str] = None) -> str:
    """Build a native Streamlit inline color-badge Markdown directive."""
    prefix = f":material/{icon}: " if icon else ""
    return f":{color}-badge[{prefix}{_safe_md(label)}]"


def inject_minimal_styles() -> None:
    """Apply lightweight, stable layout polish without brittle internal class overrides."""
    st.html(
        """
        <style>
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 2.5rem;
            max-width: 1140px;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        </style>
        """
    )


def render_header(compliance: dict[str, Any]) -> None:
    """Render a clean, unclipped editorial top bar with a compact Privacy & Info popover."""
    privacy_notice = str(compliance.get("privacy_data_flow", ""))
    disclaimer = str(compliance.get("disclaimer", ""))
    safety_tips = compliance.get("safety_tips", [])

    title_col, action_col = st.columns([5, 1.35], vertical_alignment="center")
    with title_col:
        st.markdown("## :material/alt_route: CivicRoute")
        st.caption(
            "Identify civic infrastructure defects, pinpoint the responsible authority, "
            "and prepare a ready-to-file citizen complaint."
        )
    with action_col:
        with st.popover("Privacy & Info", icon=":material/shield:", width="stretch"):
            st.markdown("**Data & Privacy**")
            if privacy_notice:
                st.caption(privacy_notice)
            if disclaimer:
                st.markdown("**Disclaimer**")
                st.caption(disclaimer)
            if safety_tips:
                st.markdown("**Safety Reminders**")
                for tip in safety_tips:
                    st.markdown(f"- {tip}")

    st.divider()


def render_empty_state() -> None:
    """Render a clear, scannable onboarding strip before a photo is uploaded."""
    st.markdown("#### How it works")
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown(_badge_md("Step 1", color="blue", icon="photo_camera"))
            st.markdown("**Upload a defect photo**")
            st.caption(
                "Analyzes road and street defects locally on CPU to detect the issue category."
            )

    with c2:
        with st.container(border=True):
            st.markdown(_badge_md("Step 2", color="blue", icon="location_on"))
            st.markdown("**Confirm the exact spot**")
            st.caption(
                "Use embedded photo GPS on confirmation, search any street address, or drop a map pin."
            )

    with c3:
        with st.container(border=True):
            st.markdown(_badge_md("Step 3", color="blue", icon="send"))
            st.markdown("**Copy & submit directly**")
            st.caption(
                "Routes to the responsible civic department with a clean, portal-ready grievance draft."
            )

    badges = " ".join(
        _badge_md(label, color="gray")
        for label in CLASS_LABELS.values()
    )
    st.markdown(f"**Supported categories:** {badges}")


def render_detection_summary(vision_res: VisionPredictionResult) -> None:
    """Display the model detection result in a clean native bordered card."""
    with st.container(border=True):
        if vision_res.engine_mode == "onnx":
            pred_label = CLASS_LABELS.get(vision_res.predicted_class or "", "Needs confirmation")
            is_confident = vision_res.status == "CONFIDENT"
            conf_text = f"{vision_res.confidence:.0%} confidence" if vision_res.predicted_class else "Low signal"
            badge_color = "green" if is_confident else "orange"
            badge_icon = "check_circle" if is_confident else "help"

            top_l, top_r = st.columns([3, 1.4], vertical_alignment="center")
            with top_l:
                st.markdown(f"**Detected:** {_safe_md(pred_label)}")
            with top_r:
                st.markdown(_badge_md(conf_text, color=badge_color, icon=badge_icon))
            st.caption(f"Local CPU inference · {vision_res.inference_ms:.0f} ms")
        else:
            st.warning(
                vision_res.message
                or "Automated classifier is unavailable. Select the defect category on the right.",
                icon=":material/warning:",
            )


def render_exif_gps_card(exif_res: ExifLocationResult, location_source: str) -> bool:
    """
    Display detected photo GPS coordinates.
    Returns True if the user clicks 'Use Photo GPS' to authorize external lookup.
    """
    coords_str = f"{exif_res.latitude:.5f}, {exif_res.longitude:.5f}"

    with st.container(border=True):
        if location_source == "exif":
            st.markdown(
                f"{_badge_md('Using Photo GPS', color='green', icon='my_location')} `{coords_str}`"
            )
            return False

        st.markdown(
            f"{_badge_md('Photo GPS Found', color='blue', icon='my_location')} `{coords_str}`"
        )
        clicked = st.button(
            "Use Photo GPS",
            type="primary",
            icon=":material/location_searching:",
            width="stretch",
            key="confirm_exif_gps_btn",
        )
        st.caption("Resolves jurisdiction via OpenStreetMap. See Privacy & Info above.")
        return clicked


def render_waiting_for_location(has_exif: bool) -> None:
    """Display a clean right-hand empty state while awaiting location selection."""
    st.markdown("#### 2. Authority & Grievance Draft")
    with st.container(border=True):
        st.markdown("**Waiting for location**")
        if has_exif:
            st.caption(
                "Click **Use Photo GPS** on the left, or choose another address/map pin to identify the responsible authority."
            )
        else:
            st.caption(
                "Search the defect address, drop a pin on the map, or enter details manually on the left to continue."
            )


def render_blueprint_panel(
    blueprint: ActionBlueprint,
    *,
    landmark_note: str,
    has_defect_override: bool,
    has_road_override: bool,
) -> dict[str, Any]:
    """
    Render the jurisdiction routing result, interactive confirmation gates,
    and copy-ready citizen drafts. Returns any user actions to app.py.
    """
    actions: dict[str, Any] = {}
    st.markdown("#### 2. Authority & Grievance Draft")

    if blueprint.status == "INVALID_COORDINATES":
        st.badge("Invalid coordinates", icon=":material/error:", color="red")
        st.error(blueprint.message)
        return actions

    if blueprint.status == "GEO_API_FALLBACK":
        st.badge("Map lookup unavailable", icon=":material/cloud_off:", color="orange")
        st.warning(blueprint.message)
        with st.container(border=True):
            st.markdown("**Select jurisdiction manually**")
            col_s, col_t = st.columns(2)
            with col_s:
                state_pick = st.selectbox(
                    "State",
                    options=["-- Select --", "Odisha", "Madhya Pradesh", "Other State"],
                    key="fb_state_select",
                )
            with col_t:
                tier_pick = st.selectbox(
                    "Area type",
                    options=["-- Select --", "Urban", "Rural"],
                    key="fb_tier_select",
                )
            if state_pick != "-- Select --" and tier_pick != "-- Select --":
                actions["fallback_geo"] = (state_pick, tier_pick)
        return actions

    if blueprint.status == "UNSUPPORTED_REGION":
        st.badge("National portal fallback", icon=":material/public:", color="orange")
        st.info(blueprint.message)
        with st.container(border=True):
            for portal in blueprint.fallback_portals:
                st.markdown(f"**{_safe_md(portal.name)}**")
                st.caption(portal.scope)
                st.link_button(
                    f"Open {portal.name}",
                    portal.url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )
        return actions

    # Status chips strip (native Markdown badges with escaped dynamic values)
    chips = [_badge_md(str(blueprint.state or "Unknown"), color="green", icon="verified")]
    if blueprint.municipality:
        chips.append(_badge_md(str(blueprint.municipality), color="blue", icon="location_city"))
    if blueprint.administrative_tier:
        chips.append(_badge_md(str(blueprint.administrative_tier), color="gray"))
    road_label = (
        f"{blueprint.road_tier} · {blueprint.road_ref}"
        if blueprint.road_ref
        else blueprint.road_tier
    )
    chips.append(_badge_md(f"Road: {road_label}", color="gray", icon="add_road"))
    if blueprint.geo_degraded:
        chips.append(_badge_md("Manual / Partial Geo", color="orange"))
    st.markdown(" ".join(chips))

    if blueprint.status == "NEEDS_DEFECT_CONFIRMATION":
        with st.container(border=True):
            st.warning(blueprint.message, icon=":material/help:")
            choice = st.radio(
                "Confirm the civic defect category",
                options=list(blueprint.supported_defect_options),
                format_func=lambda c: CLASS_LABELS.get(c, c),
                index=None,
                key="manual_defect_radio",
            )
            if choice is not None:
                actions["defect_choice"] = choice
        return actions

    if blueprint.status == "NEEDS_ROAD_CONFIRMATION":
        with st.container(border=True):
            st.warning(blueprint.message, icon=":material/fork_right:")
            hw_tier = blueprint.nearby_highway_tier or "NH"
            hw_desc = blueprint.nearby_highway_ref or hw_tier
            local_desc = blueprint.nearby_local_road_name or "Local / Service Road"
            road_options = [
                (hw_tier, f"Main Highway ({hw_desc})"),
                ("LOCAL", f"Parallel Local / Service Road ({local_desc})"),
            ]
            selected_road = st.radio(
                "Which road is the pothole on?",
                options=road_options,
                format_func=lambda opt: opt[1],
                index=None,
                key="road_disambiguation_radio",
            )
            if selected_road is not None:
                actions["road_tier"] = selected_road[0]
        return actions

    if blueprint.status == "UNSUPPORTED_DEFECT":
        with st.container(border=True):
            st.warning(blueprint.message, icon=":material/info:")
            for portal in blueprint.fallback_portals:
                st.link_button(
                    f"Open {portal.name}",
                    portal.url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )
            if st.button(
                "Choose another category",
                icon=":material/refresh:",
                width="stretch",
                key="reset_unsupported_defect_btn",
            ):
                actions["reset_defect"] = True
        return actions

    target = blueprint.primary_target
    assert target is not None

    # Primary Authority Routing Card (native bordered container)
    with st.container(border=True):
        st.caption("RESPONSIBLE AUTHORITY")
        st.markdown(f"#### {_safe_md(target.authority)}")

        if target.helpline:
            tel_digits = re.sub(r"[^\d+]", "", target.helpline)
            if tel_digits:
                st.link_button(
                    f"Call Helpline: {target.helpline}",
                    f"tel:{tel_digits}",
                    icon=":material/call:",
                    width="stretch",
                    wrap=True,
                )
            else:
                st.markdown(f":material/call: **Helpline:** {_safe_md(target.helpline)}")

        meta_c1, meta_c2 = st.columns(2)
        with meta_c1:
            if target.mobile_app_name:
                st.caption("Recommended app")
                st.markdown(f"**{_safe_md(target.mobile_app_name)}**")
            st.caption("Official web portal")
            st.markdown(f"**{_safe_md(target.portal_name)}**")
        with meta_c2:
            st.caption("Jurisdiction")
            st.markdown(f"**{_safe_md(target.jurisdiction_type)}**")

        st.caption("Portal category path")
        st.code(target.portal_category, language=None, wrap_lines=True)

        st.divider()
        st.caption(f":material/schedule: {target.sla_note}")

    # Grievance Draft Card
    with st.container(border=True):
        st.markdown("**Ready-to-copy complaint**")
        updated_landmark = st.text_input(
            "Nearby landmark (optional)",
            value=landmark_note,
            placeholder="e.g., Opposite Main Gate or Bus Stop",
            help="Adds a helpful reference to the complaint text. Do not enter personal phone numbers or ID numbers.",
            key="landmark_input",
        )
        if updated_landmark != landmark_note:
            actions["landmark_note"] = updated_landmark

        tab_short, tab_formal = st.tabs(
            [
                f"Short copy ({len(blueprint.grievance_short)} chars)",
                "Formal letter",
            ]
        )
        with tab_short:
            st.code(blueprint.grievance_short, language=None, wrap_lines=True)
        with tab_formal:
            st.code(blueprint.grievance_body, language=None, wrap_lines=True)

    # Primary & Secondary Portal Actions
    if target.mobile_app_url and target.mobile_app_name:
        st.link_button(
            f"Open {target.mobile_app_name}",
            target.mobile_app_url,
            type="primary",
            icon=":material/smartphone:",
            width="stretch",
        )
        col_web, col_esc = st.columns(2)
        with col_web:
            st.link_button(
                target.portal_name,
                target.portal_url,
                icon=":material/open_in_new:",
                width="stretch",
            )
        with col_esc:
            if target.secondary_portal_url and target.secondary_portal_name:
                st.link_button(
                    target.secondary_portal_name,
                    target.secondary_portal_url,
                    icon=":material/escalator_warning:",
                    width="stretch",
                )
    else:
        col_primary, col_secondary = st.columns(2)
        with col_primary:
            st.link_button(
                f"Open {target.portal_name}",
                target.portal_url,
                type="primary",
                icon=":material/open_in_new:",
                width="stretch",
            )
        with col_secondary:
            if target.secondary_portal_url and target.secondary_portal_name:
                st.link_button(
                    target.secondary_portal_name,
                    target.secondary_portal_url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )

    if has_defect_override or has_road_override:
        c1, c2 = st.columns(2)
        with c1:
            if has_defect_override and st.button(
                "Reset category",
                icon=":material/refresh:",
                width="stretch",
                key="reset_defect_override_btn",
            ):
                actions["reset_defect"] = True
        with c2:
            if has_road_override and st.button(
                "Change road type",
                icon=":material/alt_route:",
                width="stretch",
                key="reset_road_override_btn",
            ):
                actions["reset_road"] = True

    return actions


def render_footer(disclaimer: str) -> None:
    """Render a subtle, single-line footer."""
    if disclaimer:
        st.divider()
        st.caption(disclaimer)