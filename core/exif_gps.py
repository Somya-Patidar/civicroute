"""
EXIF GPS Metadata Extraction and Coordinate Validation for CivicRoute.

Parses embedded EXIF GPSInfo tags from uploaded image bytes, converts
Degrees-Minutes-Seconds (DMS) rational values into signed decimal degrees,
and validates coordinates against India's geographic bounding box.
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional, Tuple, Union

from PIL import ExifTags, Image, UnidentifiedImageError

# Default India bounding box (overridden dynamically by config/taxonomy.json if present)
DEFAULT_INDIA_BOUNDS = {
    "min_lat": 6.0,
    "max_lat": 37.5,
    "min_lon": 68.0,
    "max_lon": 97.5,
}

# Reverse lookup maps for Pillow EXIF & GPS tag names
_GPS_TAG_NAMES = {tag_id: name for tag_id, name in ExifTags.GPSTAGS.items()}
_EXIF_TAG_NAMES = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}


@dataclass(frozen=True)
class ExifLocationResult:
    """Structured result emitted by the EXIF parser."""

    status: str  # "OK" | "EXIF_MISSING" | "INVALID_COORDINATES" | "READ_ERROR"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    captured_at: Optional[str] = None
    message: str = ""

    @property
    def has_valid_location(self) -> bool:
        return (
            self.status == "OK"
            and self.latitude is not None
            and self.longitude is not None
        )


def _load_india_bounds() -> dict[str, float]:
    """Load India bounding box from config/taxonomy.json with safe fallback."""
    taxonomy_path = Path(__file__).resolve().parent.parent / "config" / "taxonomy.json"
    try:
        with taxonomy_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        bounds = data.get("india_bounding_box", {})
        return {
            "min_lat": float(bounds.get("min_lat", DEFAULT_INDIA_BOUNDS["min_lat"])),
            "max_lat": float(bounds.get("max_lat", DEFAULT_INDIA_BOUNDS["max_lat"])),
            "min_lon": float(bounds.get("min_lon", DEFAULT_INDIA_BOUNDS["min_lon"])),
            "max_lon": float(bounds.get("max_lon", DEFAULT_INDIA_BOUNDS["max_lon"])),
        }
    except (OSError, ValueError, TypeError):
        return DEFAULT_INDIA_BOUNDS.copy()


def validate_india_coordinates(lat: float, lon: float) -> Tuple[bool, str]:
    """
    Validate that coordinates are finite numbers inside India's bounding box.
    Reused by both EXIF extraction and interactive map pin-drop validation.
    """
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False, "Coordinates contain non-finite values."

    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return False, "Coordinates resolved to (0.0, 0.0), indicating missing GPS lock."

    bounds = _load_india_bounds()
    in_lat = bounds["min_lat"] <= lat <= bounds["max_lat"]
    in_lon = bounds["min_lon"] <= lon <= bounds["max_lon"]

    if not (in_lat and in_lon):
        return (
            False,
            f"Coordinates ({lat:.5f}, {lon:.5f}) lie outside India's bounding box "
            f"({bounds['min_lat']}–{bounds['max_lat']}°N, {bounds['min_lon']}–{bounds['max_lon']}°E).",
        )

    return True, "Valid coordinates within India."


def _rational_to_float(value: Any) -> float:
    """Safely convert a Pillow IFDRational, (num, den) tuple, or number to float."""
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if den == 0:
            raise ValueError("Zero denominator in EXIF rational tuple.")
        return float(num) / float(den)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite EXIF rational value.")
    return result


def _dms_to_decimal(dms: Any, ref: Any) -> float:
    """Convert EXIF (Degrees, Minutes, Seconds) + hemisphere ref to signed decimal degrees."""
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        raise ValueError(f"Expected 3-element DMS sequence, got: {dms!r}")

    degrees = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])

    if degrees < 0 or minutes < 0 or seconds < 0:
        raise ValueError("Negative component found in unsigned EXIF DMS tuple.")

    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)

    if isinstance(ref, bytes):
        ref_str = ref.decode("ascii", errors="ignore").strip().upper()
    else:
        ref_str = str(ref).strip().upper()

    if ref_str in ("S", "W"):
        decimal = -decimal
    elif ref_str not in ("N", "E"):
        raise ValueError(f"Invalid GPS hemisphere reference: {ref_str!r}")

    return round(decimal, 6)


def extract_gps_from_image(
    source: Union[bytes, bytearray, Path, str, BinaryIO]
) -> ExifLocationResult:
    """
    Extract and validate GPS coordinates from an image source in memory.

    Args:
        source: Raw image bytes, file-like stream, or filesystem path.

    Returns:
        ExifLocationResult with deterministic status code and parsed lat/lon.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            stream: Any = io.BytesIO(source)
        else:
            stream = source

        with Image.open(stream) as img:
            exif = img.getexif()
            if not exif:
                return ExifLocationResult(
                    status="EXIF_MISSING",
                    message="No EXIF metadata found in image (often stripped by messaging apps). Please drop a pin on the map.",
                )

            # Extract optional capture timestamp (privacy-safe: date/time only)
            captured_at: Optional[str] = None
            for tag_id, val in exif.items():
                if _EXIF_TAG_NAMES.get(tag_id) in ("DateTimeOriginal", "DateTime"):
                    captured_at = str(val).strip()
                    break

            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            if not gps_ifd:
                return ExifLocationResult(
                    status="EXIF_MISSING",
                    captured_at=captured_at,
                    message="Image contains EXIF metadata, but no GPS coordinates were recorded. Please drop a pin on the map.",
                )

            gps_data = {
                _GPS_TAG_NAMES.get(tag_id, str(tag_id)): val
                for tag_id, val in gps_ifd.items()
            }

            required_keys = {"GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef"}
            if not required_keys.issubset(gps_data.keys()):
                return ExifLocationResult(
                    status="EXIF_MISSING",
                    captured_at=captured_at,
                    message="Incomplete GPS tags in image header. Please drop a pin on the map.",
                )

            lat = _dms_to_decimal(gps_data["GPSLatitude"], gps_data["GPSLatitudeRef"])
            lon = _dms_to_decimal(gps_data["GPSLongitude"], gps_data["GPSLongitudeRef"])

            is_valid, reason = validate_india_coordinates(lat, lon)
            if not is_valid:
                return ExifLocationResult(
                    status="INVALID_COORDINATES",
                    latitude=lat,
                    longitude=lon,
                    captured_at=captured_at,
                    message=reason,
                )

            return ExifLocationResult(
                status="OK",
                latitude=lat,
                longitude=lon,
                captured_at=captured_at,
                message="GPS coordinates extracted and verified within India.",
            )

    except (ValueError, TypeError, ZeroDivisionError) as exc:
        return ExifLocationResult(
            status="INVALID_COORDINATES",
            message=f"Malformed GPS metadata in image: {exc}",
        )
    except (UnidentifiedImageError, OSError) as exc:
        return ExifLocationResult(
            status="READ_ERROR",
            message=f"Unable to read image file: {exc}",
        )


#Its primary purpose is to automatically identify the geographical location where an uploaded photograph was captured by reading the GPS information embedded inside the image.

# EXIF stands for Exchangeable Image File Format.It is a standard used to store metadata inside image files, particularly JPEG and TIFF images.

# GPS coordinates in EXIF metadata are commonly represented in DMS(degree, minute, seconds) format. However, most mapping applications and geographical APIs expect decimal degrees rather than DMS.
# Therefore, we need to convert DMS into decimal degrees.

# Overall execution flow
# 1. Image Input [Bytes / File / File path: BytesIO() takes your existing bytes and creates an in-memory binary stream around them. Think of it as creating a virtual file in RAM. As uploaded images contains the actual binary contents of the image not file object]
# 2. Open Image and Read EXIF [Pillow library]
# 3. Extract GPS Metadata [Latitude, longitude and hemisphere references]
# 4. DMS to Decimal Conversion  [Rational values → Floating-point coordinates]
# 5. Coordinate Validation  [Check geographical boundaries of India]
# 6. Structured Result  [OK / EXIF_MISSING / INVALID_COORDINATES / READ_ERROR]

# Understanding the four possible statuses

# OK [Success]: GPS metadata was successfully extracted and passed the configured coord. checks.
# EXIF_MISSING [Missing data]: Image does not contain EXIF metadata, GPS info.
# INVALID_COORDINATES [Validation failed]: GPS metadata is malformed, or the extracted coordinates fail the validation checks.
# READ_ERROR: [Image error] : The image could not be opened or read.