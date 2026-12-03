from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path as MplPath

ROI_KINDS = ("lasso", "rect")


@dataclass
class PhasorRoi:
    """A closed polygon in phasor (G, S) space.

    Rectangles are stored as their 4 corners, so every ROI is a polygon.

    Args:
        roi_id: Label id painted for this ROI (> 0, unique per session).
        kind: "lasso" or "rect" (only used for display).
        vertices: (N, 2) array of (G, S) points, N >= 3.
    """

    roi_id: int
    kind: str
    vertices: np.ndarray = field(repr=False)

    def __post_init__(self):
        if self.kind not in ROI_KINDS:
            raise ValueError(f"Unknown ROI kind {self.kind!r}")
        v = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 2)
        if len(v) < 3:
            raise ValueError("An ROI needs at least 3 vertices")
        self.vertices = v

    @classmethod
    def rectangle(cls, roi_id: int, g0, s0, g1, s1) -> "PhasorRoi":
        """ROI from two opposite corners."""
        verts = [(g0, s0), (g1, s0), (g1, s1), (g0, s1)]
        return cls(roi_id, "rect", np.array(verts, dtype=np.float64))


def roi_contains(roi: PhasorRoi, g, s) -> np.ndarray:
    """Boolean mask (shape of *g*) of the points inside *roi*.

    NaN points are never inside.
    """
    g = np.asarray(g, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    out = np.zeros(g.shape, dtype=bool)
    finite = np.isfinite(g) & np.isfinite(s)
    if not finite.any():
        return out
    # Bounding-box pre-filter keeps the polygon test to candidate points
    (gmin, smin), (gmax, smax) = roi.vertices.min(0), roi.vertices.max(0)
    cand = finite & (g >= gmin) & (g <= gmax) & (s >= smin) & (s <= smax)
    if cand.any():
        pts = np.column_stack([g[cand], s[cand]])
        out[cand] = MplPath(roi.vertices).contains_points(pts)
    return out


def assign_rois(rois, g, s) -> np.ndarray:
    """ROI id per point (0 = no ROI), shape of *g*.

    ROIs are applied in list order, so a later ROI wins where they overlap.
    """
    ids = np.zeros(np.shape(g), dtype=np.int32)
    for roi in rois:
        ids[roi_contains(roi, g, s)] = roi.roi_id
    return ids


def roi_label_image(rois, g_2d, s_2d, valid_2d=None) -> np.ndarray:
    """Per-pixel label image: each pixel gets the id of the ROI its phasor
    falls into (0 elsewhere, and where *valid_2d* is False).
    """
    labels = assign_rois(rois, g_2d, s_2d)
    if valid_2d is not None:
        labels[~np.asarray(valid_2d, dtype=bool)] = 0
    return labels


def object_label_image(
    rois, g_obj, s_obj, obj_ids, mask_2d, shape_2d
) -> np.ndarray:
    """Per-object label image: every pixel of an object whose centroid lies
    in an ROI gets that ROI's id.

    Args:
        g_obj, s_obj: Centroid of each object.
        obj_ids: Mask label of each object (NaN for the whole-image centroid).
        mask_2d: Object label image, or None when the whole image is one
            object.
        shape_2d: Output shape, used when *mask_2d* is None.
    """
    roi_per_obj = assign_rois(rois, g_obj, s_obj)
    out = np.zeros(shape_2d, dtype=np.int32)
    if mask_2d is None:
        hit = roi_per_obj[roi_per_obj > 0]
        if hit.size:
            out[:] = hit[-1]
        return out
    mask_2d = np.asarray(mask_2d)
    obj_ids = np.asarray(obj_ids, dtype=np.float64)
    lut_ids, lut_roi = [], []
    for oid, rid in zip(obj_ids, roi_per_obj, strict=True):
        if rid > 0 and np.isfinite(oid):
            lut_ids.append(int(oid))
            lut_roi.append(int(rid))
    if not lut_ids:
        return out
    # Lookup table from object id to ROI id, applied to the whole image
    lut = np.zeros(int(max(mask_2d.max(), max(lut_ids))) + 1, dtype=np.int32)
    lut[lut_ids] = lut_roi
    m = mask_2d.astype(np.int64)
    inside = (m >= 0) & (m < len(lut))
    out[inside] = lut[m[inside]]
    return out


def roi_counts(labels: np.ndarray, rois) -> dict:
    """Number of pixels (or points) assigned to each ROI id."""
    ids, counts = np.unique(labels, return_counts=True)
    found = dict(zip(ids.tolist(), counts.tolist(), strict=True))
    return {roi.roi_id: int(found.get(roi.roi_id, 0)) for roi in rois}
