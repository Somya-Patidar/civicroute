"""
End-to-end deterministic unit tests for CivicRoute core pipeline (Steps 3–6).
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import numpy as np
import requests
from PIL import Image, ExifTags
from PIL.TiffImagePlugin import IFDRational

from core.dossier_generator import (
    OTHER_DEFECT_LABEL,
    compile_action_blueprint,
)
from core.exif_gps import extract_gps_from_image
from core.geo_router import GeoResolutionResult, GeoRouterConfig, clear_geo_cache, resolve_location
from core.vision_engine import (
    VisionPredictionResult,
    classify_defect_image,
    decode_yolo_output,
    preprocess_image,
)


def _make_jpeg_bytes(
    lat_dms=None, lat_ref=None, lon_dms=None, lon_ref=None, width: int = 128, height: int = 128
) -> bytes:
    img = Image.new("RGB", (width, height), color=(110, 120, 130))
    buf = io.BytesIO()
    if lat_dms is not None:
        exif = Image.Exif()
        exif[ExifTags.Base.DateTime] = "2026:12:07 09:15:00"
        exif[ExifTags.IFD.GPSInfo] = {
            1: lat_ref,
            2: tuple(IFDRational(n, d) for n, d in lat_dms),
            3: lon_ref,
            4: tuple(IFDRational(n, d) for n, d in lon_dms),
        }
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def test_exif_parser_valid_missing_and_outside_india():
    # Valid Bhubaneswar coordinates
    valid_bytes = _make_jpeg_bytes(
        ((20, 1), (17, 1), (4596, 100)), "N",
        ((85, 1), (49, 1), (2820, 100)), "E",
    )
    ok = extract_gps_from_image(valid_bytes)
    assert ok.status == "OK"
    assert abs(ok.latitude - 20.2961) < 1e-4

    # Stripped EXIF (WhatsApp)
    missing = extract_gps_from_image(_make_jpeg_bytes())
    assert missing.status == "EXIF_MISSING"

    # Outside India (London)
    outside = extract_gps_from_image(
        _make_jpeg_bytes(((51, 1), (30, 1), (2664, 100)), "N", ((0, 1), (7, 1), (4008, 100)), "W")
    )
    assert outside.status == "INVALID_COORDINATES"


def test_geo_router_nh_override_and_timeout_fallback():
    clear_geo_cache()
    cfg = GeoRouterConfig(min_request_interval_sec=0.0)
    session = MagicMock(spec=requests.Session)

    nom = MagicMock()
    nom.json.return_value = {
        "display_name": "Rasulgarh, Bhubaneswar, Khordha, Odisha, India",
        "address": {"suburb": "Rasulgarh", "city": "Bhubaneswar", "state_district": "Khordha", "state": "Odisha"},
    }
    ovp = MagicMock()
    ovp.json.return_value = {
        "elements": [{"type": "way", "tags": {"highway": "trunk", "ref": "NH 16", "name": "NH 16"}}]
    }
    session.get.return_value = nom
    session.post.return_value = ovp

    res = resolve_location(20.2961, 85.8580, config=cfg, session=session)
    assert res.status == "OK"
    assert res.state == "Odisha"
    assert res.administrative_tier == "Urban"
    assert res.road_tier == "NH"

    # Simulate Nominatim timeout -> GEO_API_FALLBACK
    clear_geo_cache()
    session.get.side_effect = requests.Timeout("timeout")
    fb = resolve_location(23.2599, 77.4126, config=cfg, session=session)
    assert fb.status == "GEO_API_FALLBACK"


def test_vision_engine_threshold_and_letterbox_decoder():
    img = Image.new("RGB", (1280, 720), color=(80, 80, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    raw = buf.getvalue()

    high = classify_defect_image(raw, force_stub=True, stub_class="pothole", stub_confidence=0.85)
    assert high.status == "CONFIDENT"
    assert high.needs_manual_confirmation is False

    low = classify_defect_image(raw, force_stub=True, stub_class="pothole", stub_confidence=0.45)
    assert low.status == "NEEDS_CONFIRMATION"
    assert low.needs_manual_confirmation is True

    _, meta = preprocess_image(img)
    fake_out = np.zeros((1, 1000, 6), dtype=np.float32)
    fake_out[0, 0] = [100.0, 140.0, 300.0, 320.0, 0.92, 0.0]
    boxes = decode_yolo_output(fake_out, meta)
    assert len(boxes) == 1
    assert boxes[0].class_name == "pothole"
    assert boxes[0].bbox_xyxy == (200, 0, 600, 360)


def test_vision_engine_live_onnx_blank_image_triggers_gate():
    from core.vision_engine import DEFAULT_MODEL_PATH

    if not DEFAULT_MODEL_PATH.is_file():
        return  # Skip gracefully when running before ONNX artifact is present

    img = Image.new("RGB", (640, 480), color=(120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    res = classify_defect_image(buf.getvalue())
    assert res.engine_mode == "onnx"
    assert res.status == "NEEDS_CONFIRMATION"


def test_dossier_routing_odisha_urban_and_nhai_override():
    vision_pothole = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="pothole", confidence=0.89, needs_manual_confirmation=False
    )
    vision_garbage = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="garbage_pile", confidence=0.91, needs_manual_confirmation=False
    )

    # 1. Local road in Bhubaneswar -> SUJOG Odisha PGR
    geo_local = GeoResolutionResult(
        status="OK", latitude=20.2961, longitude=85.8245, state="Odisha", district="Khordha",
        locality="Saheed Nagar", administrative_tier="Urban", road_tier="LOCAL",
    )
    bp_local = compile_action_blueprint(geo_local, vision_pothole)
    assert bp_local.status == "READY"
    assert bp_local.primary_target.portal_name == "SUJOG Odisha PGR"
    assert "20.296100, 85.824500" in bp_local.grievance_body

    # 2. National Highway pothole in Odisha -> NHAI RajmargYatra (1033)
    geo_nh = GeoResolutionResult(
        status="OK", latitude=20.2961, longitude=85.8580, state="Odisha", district="Khordha",
        locality="Rasulgarh", administrative_tier="Urban", road_tier="NH", road_ref="NH 16",
    )
    bp_nh = compile_action_blueprint(geo_nh, vision_pothole)
    assert bp_nh.status == "READY"
    assert bp_nh.primary_target.portal_name == "NHAI RajmargYatra"
    assert bp_nh.primary_target.helpline == "1033"

    # 3. Garbage pile near NH 16 -> stays with SUJOG Odisha PGR (no false NHAI override)
    bp_nh_garbage = compile_action_blueprint(geo_nh, vision_garbage)
    assert bp_nh_garbage.status == "READY"
    assert bp_nh_garbage.primary_target.portal_name == "SUJOG Odisha PGR"


def test_dossier_routing_mp_rural_and_state_highway():
    vision_pothole = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="pothole", confidence=0.84, needs_manual_confirmation=False
    )

    # Rural Madhya Pradesh -> MP CM Helpline 181 (Janpad / Gram Panchayat)
    geo_mp_rural = GeoResolutionResult(
        status="OK", latitude=23.4350, longitude=75.0520, state="Madhya Pradesh", district="Ratlam",
        locality="Namli", administrative_tier="Rural", road_tier="LOCAL",
    )
    bp_rural = compile_action_blueprint(geo_mp_rural, vision_pothole)
    assert bp_rural.status == "READY"
    assert bp_rural.primary_target.portal_name == "MP CM Helpline 181"
    assert "Janpad Panchayat" in bp_rural.primary_target.authority

    # State Highway in MP -> State PWD (Lok Nirman Vibhag)
    geo_mp_sh = GeoResolutionResult(
        status="OK", latitude=23.2599, longitude=77.4126, state="Madhya Pradesh", district="Bhopal",
        locality="Kolar Road", administrative_tier="Urban", road_tier="SH_MDR", road_ref="SH 18",
    )
    bp_sh = compile_action_blueprint(geo_mp_sh, vision_pothole)
    assert bp_sh.status == "READY"
    assert "Lok Nirman Vibhag" in bp_sh.primary_target.authority


def test_dossier_all_fallback_states():
    vision_ok = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="street_light", confidence=0.80, needs_manual_confirmation=False
    )
    vision_low = VisionPredictionResult(
        status="NEEDS_CONFIRMATION", engine_mode="stub", predicted_class="street_light", confidence=0.41, needs_manual_confirmation=True
    )

    # 1. UNSUPPORTED_REGION (Maharashtra)
    geo_mh = GeoResolutionResult(
        status="OK", latitude=19.0760, longitude=72.8777, state="Maharashtra",
        district="Mumbai", locality="Andheri", administrative_tier="Urban",
    )
    bp_region = compile_action_blueprint(geo_mh, vision_ok)
    assert bp_region.status == "UNSUPPORTED_REGION"
    assert any("pgportal.gov.in" in p.url for p in bp_region.fallback_portals)

    # 2. NEEDS_DEFECT_CONFIRMATION (< 0.60 confidence)
    geo_od = GeoResolutionResult(
        status="OK", latitude=20.2961, longitude=85.8245, state="Odisha",
        district="Khordha", locality="Bhubaneswar", administrative_tier="Urban",
    )
    bp_confirm = compile_action_blueprint(geo_od, vision_low)
    assert bp_confirm.status == "NEEDS_DEFECT_CONFIRMATION"

    # 3. UNSUPPORTED_DEFECT ("Other / Not Listed")
    bp_other = compile_action_blueprint(geo_od, vision_low, manual_defect_class=OTHER_DEFECT_LABEL)
    assert bp_other.status == "UNSUPPORTED_DEFECT"
    assert bp_other.primary_target is None

    # 4. GEO_API_FALLBACK -> pause without manual input, recover with manual State + Tier
    geo_fb = GeoResolutionResult(
        status="GEO_API_FALLBACK", latitude=22.7196, longitude=75.8577, message="Timeout"
    )
    bp_wait = compile_action_blueprint(geo_fb, vision_ok)
    assert bp_wait.status == "GEO_API_FALLBACK"

    bp_recovered = compile_action_blueprint(
        geo_fb, vision_ok, manual_state="Madhya Pradesh", manual_admin_tier="Urban"
    )
    assert bp_recovered.status == "READY"
    assert bp_recovered.primary_target.portal_name == "MP e-Nagarpalika"
    assert bp_recovered.geo_degraded is True

def test_city_overrides_indore_bhubaneswar_and_clean_draft():
    vision_drain = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="open_drain_manhole",
        confidence=0.91, needs_manual_confirmation=False,
    )

    # 1. Urban Indore -> IMC + Indore 311 App + 0731-4071717 + CM Helpline 181 escalation
    geo_indore_urban = GeoResolutionResult(
        status="OK", latitude=22.7533, longitude=75.8937, state="Madhya Pradesh",
        district="Indore", locality="Vijay Nagar", administrative_tier="Urban",
        road_tier="LOCAL", display_address="Vijay Nagar, Indore, Madhya Pradesh, India",
    )
    bp_indore = compile_action_blueprint(geo_indore_urban, vision_drain)
    assert bp_indore.status == "READY"
    assert "Indore Municipal Corporation" in bp_indore.primary_target.authority
    assert bp_indore.primary_target.portal_url == "https://imcindore.mp.gov.in/grievance"
    assert "com.everythingcivic.indore" in (bp_indore.primary_target.mobile_app_url or "")
    assert bp_indore.primary_target.helpline == "0731-4071717"
    assert bp_indore.primary_target.secondary_portal_url == "https://cmhelpline.mp.gov.in/"

    # Verify clean citizen draft (zero AI telemetry, concise short summary <= 450 chars)
    assert "Automated Vision" not in bp_indore.grievance_body
    assert "confidence" not in bp_indore.grievance_body.lower()
    assert "[open_drain_manhole]" not in bp_indore.grievance_body
    assert 40 < len(bp_indore.grievance_short) <= 450

    # 2. Rural village in Indore district -> must NOT route to IMC (stays on Gram Panchayat / 181)
    geo_indore_rural = GeoResolutionResult(
        status="OK", latitude=22.5500, longitude=75.7600, state="Madhya Pradesh",
        district="Indore", locality="Mhowgaon", administrative_tier="Rural",
        road_tier="LOCAL", display_address="Mhowgaon, Indore, Madhya Pradesh, India",
    )
    bp_rural = compile_action_blueprint(geo_indore_rural, vision_drain)
    assert bp_rural.status == "READY"
    assert bp_rural.primary_target.portal_name == "MP CM Helpline 181"
    assert "Indore Municipal Corporation" not in bp_rural.primary_target.authority

    # 3. Urban Bhubaneswar -> BMC (Bhubaneswar.me + 1929 Helpline)
    geo_bbsr = GeoResolutionResult(
        status="OK", latitude=20.2910, longitude=85.8435, state="Odisha",
        district="Khordha", locality="Saheed Nagar", administrative_tier="Urban",
        road_tier="LOCAL", display_address="Saheed Nagar, Bhubaneswar, Khordha, Odisha, India",
    )
    bp_bbsr = compile_action_blueprint(geo_bbsr, vision_drain)
    assert bp_bbsr.status == "READY"
    assert "Bhubaneswar Municipal Corporation" in bp_bbsr.primary_target.authority
    assert bp_bbsr.primary_target.helpline == "1929"