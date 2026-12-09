"""
End-to-end deterministic unit tests for CivicRoute core pipeline (Steps 3–6).
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import numpy as np
from pathlib import Path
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
        status="CONFIDENT", engine_mode="onnx", predicted_class="pothole", confidence=0.89, needs_manual_confirmation=False
    )
    vision_garbage = VisionPredictionResult(
        status="CONFIDENT", engine_mode="onnx", predicted_class="garbage_pile", confidence=0.91, needs_manual_confirmation=False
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
        status="CONFIDENT", engine_mode="onnx", predicted_class="pothole", confidence=0.84, needs_manual_confirmation=False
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
        status="CONFIDENT", engine_mode="onnx", predicted_class="street_light", confidence=0.80, needs_manual_confirmation=False
    )
    vision_low = VisionPredictionResult(
        status="NEEDS_CONFIRMATION", engine_mode="onnx", predicted_class="street_light", confidence=0.41, needs_manual_confirmation=True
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
        status="CONFIDENT", engine_mode="onnx", predicted_class="open_drain_manhole",
        confidence=0.91, needs_manual_confirmation=False,
    )

    # 1. Urban Indore -> IMC + Indore 311 App + 0731-4071717 + CM Helpline 181 escalation
    geo_indore_urban = GeoResolutionResult(
        status="OK", latitude=22.7533, longitude=75.8937, state="Madhya Pradesh",
        district="Indore", locality="Vijay Nagar", administrative_tier="Urban", municipality="Indore",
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
        district="Khordha", locality="Saheed Nagar", administrative_tier="Urban", municipality="Bhubaneswar",
        road_tier="LOCAL", display_address="Saheed Nagar, Bhubaneswar, Khordha, Odisha, India",
    )
    bp_bbsr = compile_action_blueprint(geo_bbsr, vision_drain)
    assert bp_bbsr.status == "READY"
    assert "Bhubaneswar Municipal Corporation" in bp_bbsr.primary_target.authority
    assert bp_bbsr.primary_target.helpline == "1929"

def test_wave1_image_format_allowlist_and_size_cap():
    # 1. Fake TIFF/PSD/garbage renamed to .jpg must be rejected cleanly with READ_ERROR
    tiff_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(50, 60, 70)).save(tiff_buf, format="TIFF")
    tiff_bytes = tiff_buf.getvalue()

    assert extract_gps_from_image(tiff_bytes).status == "READ_ERROR"
    assert classify_defect_image(tiff_bytes).status == "READ_ERROR"

    # 2. Oversized payload (> 10 MB) rejected before decode
    oversized = b"\xff\xd8\xff" + (b"\x00" * (10 * 1024 * 1024 + 64))
    assert extract_gps_from_image(oversized).status == "READ_ERROR"
    assert classify_defect_image(oversized).status == "READ_ERROR"


def test_wave1_missing_model_and_stub_never_autoroute(tmp_path):
    img_bytes = _make_jpeg_bytes()
    missing_model = tmp_path / "does_not_exist.onnx"

    # Missing model -> MODEL_UNAVAILABLE (never silent stub)
    res_missing = classify_defect_image(img_bytes, model_path=missing_model)
    assert res_missing.status == "MODEL_UNAVAILABLE"
    assert res_missing.engine_mode == "unavailable"
    assert res_missing.needs_manual_confirmation is True

    # Even a high-confidence stub fixture is blocked from automatic routing by dossier_generator
    geo = GeoResolutionResult(
        status="OK", latitude=20.2961, longitude=85.8245, state="Odisha",
        district="Khordha", locality="Saheed Nagar", administrative_tier="Urban",
    )
    stub_vis = VisionPredictionResult(
        status="CONFIDENT", engine_mode="stub", predicted_class="pothole",
        confidence=0.95, needs_manual_confirmation=False,
    )
    bp = compile_action_blueprint(geo, stub_vis)
    assert bp.status == "NEEDS_DEFECT_CONFIRMATION"

def test_wave2_stale_manual_override_ignored_on_fresh_geocode():
    geo_mp = GeoResolutionResult(
        status="OK", latitude=23.2332, longitude=77.4343, state="Madhya Pradesh",
        district="Bhopal", municipality="Bhopal", locality="MP Nagar",
        administrative_tier="Urban", road_tier="LOCAL",
    )
    vis = VisionPredictionResult(
        status="CONFIDENT", engine_mode="onnx", predicted_class="pothole",
        confidence=0.90, needs_manual_confirmation=False,
    )
    # Stale Odisha Rural manual state must NOT hijack a fresh OK Madhya Pradesh result
    bp = compile_action_blueprint(
        geo_mp, vis, manual_state="Odisha", manual_admin_tier="Rural"
    )
    assert bp.status == "READY"
    assert bp.state == "Madhya Pradesh"
    assert bp.administrative_tier == "Urban"
    assert bp.primary_target.portal_name == "MP e-Nagarpalika"


def test_wave2_mhow_urban_in_indore_district_does_not_route_to_imc():
    geo_mhow = GeoResolutionResult(
        status="OK", latitude=22.5524, longitude=75.7565, state="Madhya Pradesh",
        district="Indore", municipality="Mhow", locality="Mhow",
        administrative_tier="Urban", road_tier="LOCAL",
        display_address="Mhow, Indore, Madhya Pradesh, India",
    )
    vis = VisionPredictionResult(
        status="CONFIDENT", engine_mode="onnx", predicted_class="open_drain_manhole",
        confidence=0.89, needs_manual_confirmation=False,
    )
    bp = compile_action_blueprint(geo_mhow, vis)
    assert bp.status == "READY"
    assert bp.primary_target.portal_name == "MP e-Nagarpalika"
    assert "Indore Municipal Corporation" not in bp.primary_target.authority


def test_wave2_parallel_highway_ambiguity_and_resolution():
    clear_geo_cache()
    cfg = GeoRouterConfig(min_request_interval_sec=0.0)
    sess = MagicMock(spec=requests.Session)

    nom_resp = MagicMock()
    nom_resp.json.return_value = {
        "display_name": "Service Road, Saheed Nagar, Bhubaneswar, Odisha, India",
        "address": {"suburb": "Saheed Nagar", "city": "Bhubaneswar", "state_district": "Khordha", "state": "Odisha"},
    }
    ov_resp = MagicMock()
    # Local street is ~2m away; NH 16 is ~18m north
    ov_resp.json.return_value = {
        "elements": [
            {
                "type": "way",
                "tags": {"highway": "trunk", "ref": "NH 16", "name": "Cuttack-Bhubaneswar Highway"},
                "geometry": [{"lat": 20.29626, "lon": 85.8240}, {"lat": 20.29626, "lon": 85.8250}],
            },
            {
                "type": "way",
                "tags": {"highway": "residential", "name": "Saheed Nagar Colony Road"},
                "geometry": [{"lat": 20.29612, "lon": 85.8240}, {"lat": 20.29612, "lon": 85.8250}],
            },
        ]
    }
    sess.get.return_value = nom_resp
    sess.post.return_value = ov_resp

    geo = resolve_location(20.29610, 85.82450, config=cfg, session=sess)
    assert geo.status == "OK"
    assert geo.municipality == "Bhubaneswar"
    assert geo.road_tier_ambiguous is True
    assert geo.road_tier == "LOCAL"  # Geometrically closer local road is default
    assert geo.nearby_highway_ref == "NH 16"

    vis_pothole = VisionPredictionResult(
        status="CONFIDENT", engine_mode="onnx", predicted_class="pothole",
        confidence=0.91, needs_manual_confirmation=False,
    )
    # 1. Without road confirmation -> prompts citizen
    bp_ambig = compile_action_blueprint(geo, vis_pothole)
    assert bp_ambig.status == "NEEDS_ROAD_CONFIRMATION"

    # 2. Citizen confirms LOCAL -> routes to BMC (not NHAI) and omits NH 16 from draft
    bp_local = compile_action_blueprint(geo, vis_pothole, manual_road_tier="LOCAL")
    assert bp_local.status == "READY"
    assert "Bhubaneswar Municipal Corporation" in bp_local.primary_target.authority
    assert "NH 16" not in bp_local.grievance_body

    # 3. Citizen confirms NH -> routes to NHAI
    bp_nh = compile_action_blueprint(geo, vis_pothole, manual_road_tier="NH")
    assert bp_nh.status == "READY"
    assert bp_nh.primary_target.portal_name == "NHAI RajmargYatra"

    # 4. Non-pothole defect (garbage_pile) skips road disambiguation completely
    vis_garbage = VisionPredictionResult(
        status="CONFIDENT", engine_mode="onnx", predicted_class="garbage_pile",
        confidence=0.91, needs_manual_confirmation=False,
    )
    bp_garbage = compile_action_blueprint(geo, vis_garbage)
    assert bp_garbage.status == "READY"
    assert "Bhubaneswar Municipal Corporation" in bp_garbage.primary_target.authority


def test_wave2_malformed_upstream_json_and_no_degraded_cache_poisoning():
    from core.geo_router import search_address_candidates

    clear_geo_cache()
    cfg = GeoRouterConfig(min_request_interval_sec=0.0)
    sess = MagicMock(spec=requests.Session)

    # 1. Malformed reverse payload (list instead of dict) -> GEO_API_FALLBACK
    bad_rev = MagicMock()
    bad_rev.json.return_value = ["unexpected", "list"]
    sess.get.return_value = bad_rev
    res_bad = resolve_location(20.2961, 85.8245, config=cfg, session=sess)
    assert res_bad.status == "GEO_API_FALLBACK"

    # 2. Malformed forward payload (dict instead of list) -> GEO_API_FALLBACK
    bad_fwd = MagicMock()
    bad_fwd.json.return_value = {"error": "unexpected shape"}
    sess.get.return_value = bad_fwd
    fwd_status, fwd_cands, _ = search_address_candidates("Indore, MP", config=cfg, session=sess)
    assert fwd_status == "GEO_API_FALLBACK" and fwd_cands == []

    # 3. Overpass malformed JSON -> degraded result must NOT be cached
    ok_nom = MagicMock()
    ok_nom.json.return_value = {
        "display_name": "Bhubaneswar, Odisha, India",
        "address": {"city": "Bhubaneswar", "state": "Odisha"},
    }
    bad_ov = MagicMock()
    bad_ov.json.return_value = {"elements": "not-a-list"}
    sess.get.return_value = ok_nom
    sess.post.return_value = bad_ov

    res_deg = resolve_location(20.3000, 85.8300, config=cfg, session=sess)
    assert res_deg.status == "OK" and res_deg.overpass_degraded is True

    # Next call after Overpass recovers must fetch fresh data (not return stale degraded cache)
    good_ov = MagicMock()
    good_ov.json.return_value = {
        "elements": [{"type": "way", "tags": {"highway": "trunk", "ref": "NH 16"}}]
    }
    sess.post.return_value = good_ov
    res_rec = resolve_location(20.3000, 85.8300, config=cfg, session=sess)
    assert res_rec.overpass_degraded is False
    assert res_rec.from_cache is False
    assert res_rec.road_tier == "NH"

def test_wave3_search_cache_hashes_query_and_uses_1h_ttl():
    from core.geo_router import (
        DEFAULT_CONFIG,
        _SEARCH_CACHE,
        search_address_candidates,
    )

    assert DEFAULT_CONFIG.cache_ttl_sec == 3600.0
    clear_geo_cache()
    cfg = GeoRouterConfig(min_request_interval_sec=0.0)
    sess = MagicMock(spec=requests.Session)
    resp = MagicMock()
    resp.json.return_value = [
        {
            "lat": "22.7533",
            "lon": "75.8937",
            "display_name": "Vijay Nagar, Indore, Madhya Pradesh, India",
            "address": {"city": "Indore", "state": "Madhya Pradesh"},
        }
    ]
    sess.get.return_value = resp

    raw_query = "42 Private Lane, Vijay Nagar, Indore"
    status, cands, _ = search_address_candidates(raw_query, config=cfg, session=sess)
    assert status == "OK" and len(cands) == 1

    # Raw typed query text must NOT appear in shared cache keys
    for key in _SEARCH_CACHE._store.keys():
        assert "private lane" not in str(key).lower()
        assert len(key[0]) == 64  # SHA-256 hex digest


def test_wave3_bounded_rate_limiter_fails_fast_into_fallback():
    import time as _time
    from core.geo_router import _RATE_LIMITER

    clear_geo_cache()
    # Simulate backlog 10s ahead so a request with max_queue_wait_sec=0.2s fails fast
    _RATE_LIMITER._next_slot_ts = _time.monotonic() + 10.0
    cfg = GeoRouterConfig(min_request_interval_sec=1.0, max_queue_wait_sec=0.2)
    sess = MagicMock(spec=requests.Session)

    t0 = _time.monotonic()
    res = resolve_location(20.2961, 85.8245, use_cache=False, config=cfg, session=sess)
    elapsed = _time.monotonic() - t0

    assert res.status == "GEO_API_FALLBACK"
    assert "busy" in res.message.lower()
    assert elapsed < 0.5
    sess.get.assert_not_called()
    clear_geo_cache()


def test_wave3_merge_datasets_staged_swap_and_unsafe_path_guard(tmp_path):
    import json
    from training.merge_datasets import merge_datasets

    # 1. Existing output directory must remain untouched if rebuild fails
    existing_out = tmp_path / "merged_existing"
    existing_out.mkdir()
    sentinel = existing_out / "keep_me.txt"
    sentinel.write_text("do not delete")

    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text(
        json.dumps({"sources": [{"name": "missing", "path": str(tmp_path / "nope"), "class_map": {"0": "pothole"}}]})
    )
    try:
        merge_datasets(empty_manifest, existing_out)
        assert False, "Expected RuntimeError on empty sources"
    except RuntimeError:
        pass
    assert sentinel.is_file() and sentinel.read_text() == "do not delete"

    # 2. Unsafe paths (cwd / root) must be rejected before any writes
    try:
        merge_datasets(empty_manifest, Path.cwd())
        assert False, "Expected ValueError on unsafe cwd output_dir"
    except ValueError:
        pass