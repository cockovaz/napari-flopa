"""The tttrkit wrappers on the bundled demo: reconstruction, trace, alignment."""

import warnings

import numpy as np
import pytest
import xarray as xr

from napari_flopa.core import demo
from napari_flopa.core.io.config import ScanSettings
from napari_flopa.core.io.loader import read_ptu_file
from napari_flopa.core.logger import ProgressLogger

requires_demo = pytest.mark.skipif(
    demo.demo_params_path() is None,
    reason="no demo data available (see src/napari_flopa/core/demo.py)",
)

pytestmark = requires_demo


@pytest.fixture(scope="module")
def demo_data():
    params, ptu = demo.load_demo()
    data = read_ptu_file(
        str(ptu), header=False, logger=ProgressLogger("collect")
    )
    return params, ptu, data


def _settings(params, **changes):
    return ScanSettings.from_json_dict(params).replace(**changes)


def test_reconstruction_reports_progress_and_line_duration(demo_data):
    from napari_flopa.core.processing.reconstruction import (
        reconstruct_ptu_to_dataset,
    )

    params, _, data = demo_data
    rate = data["constants"]["repetition_rate"]
    calls = []
    ds = reconstruct_ptu_to_dataset(
        data,
        _settings(params).to_scan_config(rate),
        outputs=["photon_count"],
        chunk_size=100_000,
        progress_callback=lambda done, total: calls.append((done, total)),
        logger=ProgressLogger("collect"),
    )
    assert calls and calls[-1][0] <= calls[-1][1]
    assert ds.attrs["line_duration_source"] == "measured"
    assert ds.attrs["line_duration_s"] == pytest.approx(
        ds.attrs["line_duration"] / rate
    )
    assert ds.attrs["reconstruction_warnings"] == []


def test_reconstruction_warnings_are_returned(demo_data):
    """tttrkit's warnings land in the dataset, for the panels to log."""
    from napari_flopa.core.processing.reconstruction import (
        reconstruct_ptu_to_dataset,
    )

    params, _, data = demo_data
    rate = data["constants"]["repetition_rate"]
    # The demo holds one frame; asking for three is reported
    ds = reconstruct_ptu_to_dataset(
        data,
        _settings(params, frames=3).to_scan_config(rate),
        outputs=["photon_count"],
        logger=ProgressLogger("collect"),
    )
    assert any(
        "line start markers" in w for w in ds.attrs["reconstruction_warnings"]
    )


def test_trace_in_seconds(demo_data):
    """tttrkit bins in sync counts; the wrapper hands the UI seconds."""
    from napari_flopa.core.processing.trace import (
        MARKER_TIME_VARS,
        reconstruct_trace,
    )

    _, ptu, data = demo_data
    rate = data["constants"]["repetition_rate"]
    stop = float(data["constants"]["acquisition_time"] or 1.0)
    ds = reconstruct_trace(
        ptu,
        start_time=0.0,
        stop_time=stop,
        max_detector=2,
        bin_width_s=stop / 100,
        logger=ProgressLogger("collect"),
    )
    # The bin width is rounded to whole sync periods; the bins still
    # cover the window
    times = ds["time"].values
    width = round(stop / 100 * rate) / rate
    np.testing.assert_allclose(np.diff(times), width)
    assert times[0] == pytest.approx(width / 2)
    assert times[-1] + width / 2 >= stop
    assert ds.sizes["time"] in (100, 101)
    for var in MARKER_TIME_VARS.values():
        assert var in ds
    # The demo's 500 lines, each with a start and a stop marker
    assert ds[MARKER_TIME_VARS["line_start"]].size == 500
    assert ds[MARKER_TIME_VARS["line_stop"]].size == 500
    line_starts = ds[MARKER_TIME_VARS["line_start"]].values
    assert 0 < line_starts[0] < line_starts[-1] < stop


def test_alignment_wrappers_return_seconds(demo_data):
    """tttrkit aligns in sync counts; the wrappers hand the UI seconds."""
    from tttrkit.ptuio import estimate_bidirectional_shift

    from napari_flopa.core.processing.alignment import (
        optimize_shift,
        prealign,
        segment_profiles,
    )

    params, _, data = demo_data
    rate = data["constants"]["repetition_rate"]
    config = _settings(params, bidirectional=True).to_scan_config(rate)
    kwargs = dict(chunk_records=500_000, skip_chunks=0)

    forward, backward, time_axis, line_duration_s = segment_profiles(
        data, config, **kwargs
    )
    assert forward.shape == backward.shape == time_axis.shape == (500,)
    # Pixel centres span the line, which lasts milliseconds, not syncs
    assert 0 < time_axis[0] < time_axis[-1] < line_duration_s < 0.1
    assert np.all(np.diff(time_axis) > 0)

    pre = prealign(data, config, **kwargs)
    durations = pre["durations_s"].values
    assert np.median(durations) == pytest.approx(line_duration_s, rel=1e-3)
    assert abs(pre["time_shift"].item()) < line_duration_s
    assert pre["time_axis"].values[-1] < 2 * line_duration_s

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the wrapper reports through flags
        opt = optimize_shift(data, config, max_shift_s=5e-6, steps=5, **kwargs)
    with pytest.warns(UserWarning, match="edge of the tested range"):
        raw = estimate_bidirectional_shift(
            data["reader"],
            config,
            max_shift=200,  # 5 µs at 40 MHz
            steps=5,
            chunk_size=500_000,
            verbose=False,
        )
    assert opt["best_shift"].item() == pytest.approx(
        raw["best_shift"].item() / rate
    )
    np.testing.assert_allclose(
        opt["test_shift"].values, raw["test_shift"] / rate
    )
    np.testing.assert_allclose(
        opt["fit_shift"].values, raw["fit_shift"] / rate
    )
    assert np.max(np.abs(opt["test_shift"].values)) == pytest.approx(
        5e-6, abs=1 / rate
    )
    for flag in ("fit_converged", "fit_used", "peak_at_edge"):
        assert opt[flag].item() == raw[flag].item()
    # The demo is not a bidirectional scan: its scores rise across the whole
    # range, the fitted peak lies beyond it, and the highest score, at the
    # edge, is used instead
    assert not opt["fit_used"].item()
    assert opt["peak_at_edge"].item()
    assert opt["best_shift"].item() == pytest.approx(5e-6, abs=1 / rate)


def _shift_result(best_s, *, converged, fit_used, at_edge):
    shifts = np.linspace(-5e-6, 5e-6, 5)
    fit = np.linspace(0.0, 1.0, 5) if converged else np.full(5, np.nan)
    return xr.Dataset(
        {
            "best_shift": ((), best_s),
            "scores": (("test_shift",), np.linspace(1.0, 2.0, 5)),
            "fit": (("fit_shift",), fit),
            "fit_converged": ((), converged),
            "fit_used": ((), fit_used),
            "peak_at_edge": ((), at_edge),
        },
        coords={"test_shift": shifts, "fit_shift": shifts},
    )


@pytest.mark.parametrize(
    "converged, fit_used, at_edge, note",
    [
        (True, True, False, None),
        (True, False, True, "no peak inside the range"),
        (False, False, False, "fit did not converge"),
    ],
)
def test_wizard_reports_how_the_shift_was_chosen(
    qtbot, converged, fit_used, at_edge, note
):
    from napari_flopa.ui.widgets.alignment_wizard import AlignmentWizard
    from napari_flopa.ui.widgets.status_label import WARN_PREFIX

    wizard = AlignmentWizard(
        {"constants": {"repetition_rate": 40e6}},
        ScanSettings(bidirectional=True),
    )
    qtbot.addWidget(wizard)
    stop_before = wizard._stop_spin.value()
    wizard._on_optimize_result(
        _shift_result(
            5e-6, converged=converged, fit_used=fit_used, at_edge=at_edge
        )
    )
    # The shift is applied whichever way it was chosen
    assert wizard._stop_spin.value() == pytest.approx(stop_before + 5.0)
    text = wizard._status.text()
    assert text.startswith(WARN_PREFIX) is at_edge
    assert ("increase Max shift" in text) is at_edge
    assert ("highest score" in text) is (not fit_used)
    if note:
        assert note in text
