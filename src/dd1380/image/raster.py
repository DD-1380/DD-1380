"""Decode uploads and sample a capture into form space once."""

from __future__ import annotations

import io

import numpy as np

from dd1380.contract.geometry import Matrix3, Projective, Rect
from dd1380.contract.results import RectifiedPage
from dd1380.contract.version import CONTRACT_VERSION

IDENTITY: Matrix3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class Undecodable(Exception):
    pass


def decode_rgb(data: bytes) -> tuple[np.ndarray, str, int | None, str | None]:
    """Return oriented 8-bit RGB, the container format, the EXIF orientation, and a detail note.

    Orientation is applied here so later stages never see a container or a tagged rotation.
    The returned array is read-only.
    """

    import pillow_heif
    from PIL import Image, ImageOps, UnidentifiedImageError

    pillow_heif.register_heif_opener()
    try:
        with Image.open(io.BytesIO(data)) as image:
            exif = image.getexif()
            orientation = exif.get(274) if exif is not None else None
            format_name = (image.format or _sniff(data)).lower()
            frames = int(getattr(image, "n_frames", 1) or 1)
            image.seek(0)
            transposed = ImageOps.exif_transpose(image)
            rgb = transposed.convert("RGB")
            pixels = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise Undecodable(str(exc)) from exc
    if pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1:
        raise Undecodable("Image has no RGB pixels.")
    frozen = np.ascontiguousarray(pixels)
    frozen.setflags(write=False)
    detail = "Used the first frame." if frames > 1 else None
    applied = orientation if isinstance(orientation, int) else None
    return frozen, format_name, applied, detail


def _sniff(data: bytes) -> str:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return data[8:12].decode("ascii", "ignore") or "heif"
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpeg"
    return "unknown"


def normalize_to_form(
    image: np.ndarray,
    width: int,
    height: int,
    transform: Projective | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place an image on the form grid at the working resolution.

    This is the alignment function. The raster it returns is the reference
    later stages read. They do not read the raw image.

    With no transform, the image's full extent is the form, which is how a
    blank reference is normalized. With a transform, capture-normalized
    coordinates map onto the form, which is how a photograph is normalized.
    Both sample once, through the same warp.
    """

    used = transform if transform is not None else Projective(matrix=IDENTITY, inverse=IDENTITY)
    return sample_rectified(image, used, width, height)


def sample_rectified(capture: np.ndarray, transform: Projective, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample native capture pixels into the working grid.

    The map is the published inverse: rectified pixel coordinates go to capture
    pixels. The mask is 255 only where that sample landed inside the capture.
    """

    import cv2

    source = np.ascontiguousarray(capture)
    cap_h, cap_w = source.shape[:2]
    to_form = np.array(
        [[1.0 / width, 0.0, 0.0], [0.0, 1.0 / height, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    to_pixels = np.array(
        [[float(cap_w), 0.0, 0.0], [0.0, float(cap_h), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    to_capture = to_pixels @ transform.backward() @ to_form
    pixels = cv2.warpPerspective(
        source,
        to_capture,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    coverage = np.full((cap_h, cap_w), 255, np.uint8)
    mask = cv2.warpPerspective(
        coverage,
        to_capture,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    pixels = np.ascontiguousarray(pixels)
    mask = np.ascontiguousarray(mask)
    pixels.setflags(write=False)
    mask.setflags(write=False)
    return pixels, mask


def rect_bounds(rect: Rect, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = int(np.floor(rect.x * width))
    y0 = int(np.floor(rect.y * height))
    x1 = int(np.ceil((rect.x + rect.width) * width))
    y1 = int(np.ceil((rect.y + rect.height) * height))
    return x0, y0, x1, y1


def take_crop(
    pixels: np.ndarray,
    mask: np.ndarray,
    rect: Rect,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Crop a form-space rectangle. Coverage counts pixels outside the raster as invalid."""

    height, width = pixels.shape[:2]
    x0, y0, x1, y1 = rect_bounds(rect, width, height)
    full = max(0, x1 - x0) * max(0, y1 - y0)
    left, top = max(0, x0), max(0, y0)
    right, bottom = min(width, x1), min(height, y1)
    if full == 0 or right <= left or bottom <= top:
        empty = np.zeros((0, 0, pixels.shape[2]), np.uint8)
        return empty, np.zeros((0, 0), np.uint8), 0.0
    crop = pixels[top:bottom, left:right]
    crop_mask = mask[top:bottom, left:right]
    valid = int(np.count_nonzero(crop_mask))
    return crop, crop_mask, valid / full


def long_side(image: np.ndarray, target: int) -> tuple[np.ndarray, float]:
    """Shrink so the longer side is at most ``target`` pixels. Returns the image and the scale applied."""

    import cv2

    height, width = image.shape[:2]
    scale = min(1.0, target / max(height, width))
    if scale == 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def measure_crop(
    crop: np.ndarray, valid: np.ndarray, glare_saturation: int, glare_value: int
) -> tuple[float, float, float] | None:
    """Sharpness, contrast, and glare share over the valid pixels of an RGB crop.

    ``None`` when too few pixels are valid to measure anything.
    """

    import cv2

    count = int(valid.sum())
    if count <= 9:
        return None
    source = np.ascontiguousarray(crop)
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F)[valid].var())
    contrast = float(gray[valid].std())
    hsv = cv2.cvtColor(source, cv2.COLOR_RGB2HSV)
    glare = (hsv[..., 1] < glare_saturation) & (hsv[..., 2] > glare_value) & valid
    return sharpness, contrast, float(np.count_nonzero(glare) / count)


def check_rectified(page: RectifiedPage) -> None:
    """Refuse a page an interpreter cannot read: wrong contract, wrong size, or not 8-bit RGB."""

    if page.contract_version != CONTRACT_VERSION:
        raise RuntimeError(f"Unsupported rectified page contract {page.contract_version}.")
    pixels = np.asarray(page.pixels)
    mask = np.asarray(page.mask)
    if pixels.shape[:2] != (page.height, page.width) or mask.shape[:2] != (page.height, page.width):
        raise RuntimeError("Rectified raster does not match the working resolution.")
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise RuntimeError("Rectified raster must be 8-bit RGB.")
