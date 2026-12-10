"""Optional browser location for a photo just taken at the defect site."""

import streamlit as st

from core.exif_gps import validate_india_coordinates


_LOCATION = st.components.v2.component(
    "civicroute_capture_location",
    html="""
        <button type="button" title="Uses your current location to locate the defect.">
            I just took this photo here
        </button>
        <div role="status"></div>
    """,
    css="""
        button {
            font: inherit;
            color: var(--st-text-color);
            background: var(--st-secondary-background-color);
            border: 1px solid currentColor;
            border-radius: 0.5rem;
            padding: 0.4rem 0.75rem;
        }
    """,
    js="""
        export default function({parentElement, setTriggerValue}) {
            const button = parentElement.querySelector('button');
            const status = parentElement.querySelector('[role=status]');
            let disposed = false;

            button.onclick = () => {
                if (!navigator.geolocation) {
                    status.textContent = 'Location is unavailable. Use the map or enter an address.';
                    return;
                }
                button.disabled = true;
                status.textContent = 'Getting your location…';
                navigator.geolocation.getCurrentPosition(
                    ({coords}) => {
                        if (disposed) return;
                        status.textContent = '';
                        button.disabled = false;
                        setTriggerValue('position', [coords.latitude, coords.longitude]);
                    },
                    () => {
                        if (disposed) return;
                        status.textContent = 'Location unavailable. Check browser permissions or use the map or address.';
                        button.disabled = false;
                    },
                    {enableHighAccuracy: true, maximumAge: 0, timeout: 10000}
                );
            };
            return () => { disposed = true; };
        }
    """,
)


def capture_location_prompt(photo_key: str) -> tuple[float, float] | None:
    result = _LOCATION(key=f"site_location_{photo_key}", on_position_change=lambda: None)
    position = result.position
    if not isinstance(position, list) or len(position) != 2:
        return None

    try:
        latitude, longitude = map(float, position)
    except (TypeError, ValueError, OverflowError):
        return None
    valid, _ = validate_india_coordinates(latitude, longitude)
    if not valid:
        st.warning("The browser didn’t provide a usable location for India. Try the map or an address.")
        return None
    return latitude, longitude
