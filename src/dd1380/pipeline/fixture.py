"""A rectified page with no photograph behind it, for interpreter tests."""

from __future__ import annotations

import numpy as np

from dd1380.contract.geometry import LocalOffset, Projective
from dd1380.contract.reasons import AlignReason, Status, code
from dd1380.contract.results import RectifiedPage, Registration, RegistrationQuality, SideScore
from dd1380.contract.version import CONTRACT_VERSION
from dd1380.image.raster import IDENTITY


def synthetic_page(
    *,
    width: int,
    height: int,
    side: str = "front",
    form_id: str = "fixture",
    version: str = "1",
    content_hash: str = "synthetic",
    fill: int = 255,
    mask_value: int = 255,
    refinements: dict[str, LocalOffset] | None = None,
) -> RectifiedPage:
    pixels = np.full((height, width, 3), fill, np.uint8)
    mask = np.full((height, width), mask_value, np.uint8)
    pixels.setflags(write=False)
    mask.setflags(write=False)
    quality = RegistrationQuality(
        inliers=100,
        inlier_ratio=1.0,
        residual=0.0,
        spread=1.0,
        visible=1.0,
        page_short_side_px=float(min(width, height)),
    )
    registration = Registration(
        form_id=form_id,
        version=version,
        content_hash=content_hash,
        side=side,
        status=Status.OK,
        reasons=[code(AlignReason.OK)],
        scores=[
            SideScore(
                form_id=form_id,
                version=version,
                content_hash=content_hash,
                side=side,
                score=1.0,
                status=Status.OK,
                reasons=[code(AlignReason.OK)],
                quality=quality,
            )
        ],
        margin=1.0,
        transform=Projective(matrix=IDENTITY, inverse=IDENTITY),
        quality=quality,
        method="fixture",
    )
    return RectifiedPage(
        pixels=pixels,
        mask=mask,
        registration=registration,
        refinements=dict(refinements or {}),
        width=width,
        height=height,
        contract_version=CONTRACT_VERSION,
    )
