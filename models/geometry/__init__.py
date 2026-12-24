# -*- coding: utf-8 -*-
"""Geometry branch: building mask -> polygons -> anchor x* -> ring-sector Lebesgue integrals.

Sub-modules (import what you need; only ``building_segmentation`` and ``lebesgue_descriptor``
need torch, everything else is NumPy / OpenCV / Shapely so it also runs on a CPU-only box):

    lebesgue_core         raster integral (NumPy), polygon integral (Shapely), analytic references
    lebesgue_descriptor   batched torch raster integral + ``LebesgueBuildingDescriptor`` (nn.Module)
    polygon_extraction    binary mask -> building polygons (cv2.findContours + approxPolyDP)
    anchor_selection      x*: image_center | nearest_vertex | multi_anchor  (+ fallback)
    rotation_alignment    circular-shift / interpolated matching along the angular axis
    quality               blur / mask-confidence heuristics -> geometry reliability in [0, 1]
    geometric_matching    descriptor similarity for (query, gallery) pairs incl. multi-anchor
    building_segmentation ``BuildingSegmenter`` (SegFormer / custom checkpoint / cache / heuristic)
    pipeline              image -> mask -> polygons -> anchors -> descriptors, with caching
"""
