import numpy as np
import pytest

from napari_flopa.core.processing.phasor_roi import (
    PhasorRoi,
    assign_rois,
    object_label_image,
    roi_contains,
    roi_counts,
    roi_label_image,
)


def _square(roi_id, g0, s0, g1, s1):
    return PhasorRoi.rectangle(roi_id, g0, s0, g1, s1)


def test_rect_contains_and_nan():
    roi = _square(1, 0.2, 0.2, 0.4, 0.4)
    g = np.array([0.3, 0.5, np.nan, 0.3])
    s = np.array([0.3, 0.3, 0.3, np.nan])
    assert roi_contains(roi, g, s).tolist() == [True, False, False, False]


def test_lasso_triangle():
    roi = PhasorRoi(1, "lasso", [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    inside = roi_contains(roi, [0.2, 0.8], [0.2, 0.8])
    assert inside.tolist() == [True, False]


def test_invalid_roi():
    with pytest.raises(ValueError):
        PhasorRoi(1, "lasso", [(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        PhasorRoi(1, "circle", [(0, 0), (1, 0), (0, 1)])


def test_newest_roi_wins():
    a = _square(1, 0.0, 0.0, 0.5, 0.5)
    b = _square(2, 0.25, 0.25, 0.75, 0.75)
    ids = assign_rois([a, b], [0.1, 0.3, 0.6, 0.9], [0.1, 0.3, 0.6, 0.9])
    assert ids.tolist() == [1, 2, 2, 0]


def test_pixel_label_image_respects_valid():
    g = np.array([[0.3, 0.3], [0.9, 0.3]])
    s = np.array([[0.3, 0.3], [0.9, 0.3]])
    valid = np.array([[True, False], [True, True]])
    labels = roi_label_image([_square(5, 0.2, 0.2, 0.4, 0.4)], g, s, valid)
    assert labels.tolist() == [[5, 0], [0, 5]]
    assert roi_counts(labels, [_square(5, 0, 0, 1, 1)]) == {5: 2}


def test_object_label_image_with_mask():
    mask = np.array([[1, 1, 0], [2, 2, 3]])
    labels = object_label_image(
        [_square(7, 0.2, 0.2, 0.4, 0.4)],
        g_obj=[0.3, 0.9, 0.3],
        s_obj=[0.3, 0.9, 0.3],
        obj_ids=[1, 2, 3],
        mask_2d=mask,
        shape_2d=mask.shape,
    )
    assert labels.tolist() == [[7, 7, 0], [0, 0, 7]]


def test_object_label_image_whole_image():
    labels = object_label_image(
        [_square(3, 0.2, 0.2, 0.4, 0.4)],
        g_obj=[0.3],
        s_obj=[0.3],
        obj_ids=[np.nan],
        mask_2d=None,
        shape_2d=(2, 3),
    )
    assert (labels == 3).all()
