"""Addresses. A side is a namespace: `side/region` or `side/diagram/zone`."""

from __future__ import annotations


def region_address(side: str, region_id: str) -> str:
    return f"{side}/{region_id}"


def zone_address(side: str, diagram_id: str, zone_id: str) -> str:
    return f"{side}/{diagram_id}/{zone_id}"


def group_address(side: str, group_id: str) -> str:
    return f"{side}/{group_id}"
