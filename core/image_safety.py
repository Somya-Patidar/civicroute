"""
Hardened Image Upload & Decoding Boundary for CivicRoute.

Enforces:
1. Maximum compressed payload size (10 MB) before hashing or decoding.
2. Strict Pillow format allowlist (JPEG, PNG, WEBP only) so unrelated decoders
   (PSD, FITS, TIFF, EPS, etc.) are never invoked on untrusted uploads.
3. Maximum decoded pixel budget (25 MP) checked before pixel allocation.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS: int = 25_000_000        # 25 Megapixels

# Enforce Pillow's global decompression bomb guard as defense-in-depth
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImageValidationError(ValueError):
    """Raised when an uploaded image violates size, format, or pixel limits."""


def read_bounded_bytes(
    source: Union[bytes, bytearray, Path, str, BinaryIO],
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> bytes:
    """
    Read image bytes while refusing payloads exceeding max_bytes before full allocation.
    """
    if isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise ImageValidationError("Uploaded file is empty.")
        if len(source) > max_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
            )
        return bytes(source)

    if isinstance(source, (Path, str)):
        path = Path(source)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ImageValidationError(f"Unable to access image file: {exc}") from exc
        if size == 0:
            raise ImageValidationError("Image file is empty.")
        if size > max_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
            )
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ImageValidationError(f"Unable to read image file: {exc}") from exc

    # File-like stream (e.g., Streamlit UploadedFile or io.BytesIO)
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        chunk = source.read(max_bytes + 1)
    except OSError as exc:
        raise ImageValidationError(f"Unable to read uploaded stream: {exc}") from exc

    if not chunk:
        raise ImageValidationError("Uploaded file is empty.")
    if len(chunk) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
        )
    return bytes(chunk)


def open_validated_image(
    source: Union[bytes, bytearray, Path, str, BinaryIO],
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
    decode_rgb: bool = False,
) -> Image.Image:
    """
    Validate payload size, format allowlist, and pixel count before opening an image.

    When decode_rgb=False, returns a lazy Pillow Image handle suitable for header/EXIF
    inspection without decoding full pixel buffers.
    When decode_rgb=True, applies EXIF orientation transpose and returns an RGB Image.
    """
    raw = read_bounded_bytes(source, max_bytes=max_bytes)

    try:
        img = Image.open(io.BytesIO(raw), formats=ALLOWED_IMAGE_FORMATS)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Unsupported or corrupted image. Only valid JPEG, PNG, and WebP photographs are accepted."
        ) from exc

    width, height = img.size
    if width <= 0 or height <= 0:
        img.close()
        raise ImageValidationError(f"Invalid image dimensions: {width}x{height}.")

    if width * height > max_pixels:
        img.close()
        raise ImageValidationError(
            f"Image resolution ({width}x{height}) exceeds the {max_pixels // 1_000_000} MP safety limit."
        )

    if not decode_rgb:
        return img

    try:
        with img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Failed to decode image pixels: {exc}") from exc