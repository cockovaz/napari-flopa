"""Bidirectional alignment — tttrkit's procedures, in seconds.

tttrkit takes and returns sync counts (nsync); these wrappers convert at the
boundary, so the UI deals in seconds only.
"""

import warnings

import numpy as np
import xarray as xr
from tttrkit.ptuio import (
    bidirectional_profiles,
    estimate_bidirectional_prealign,
    estimate_bidirectional_shift,
)

from napari_flopa.core.io.config import seconds_to_nsync

DEFAULT_CHUNK_RECORDS = 500_000


def _sync_rate(ptu_data: dict) -> float:
    return float(ptu_data["reader"].header.sync_rate)


def prealign(
    ptu_data: dict,
    config,
    *,
    chunk_records: int = DEFAULT_CHUNK_RECORDS,
    skip_chunks: int = 0,
) -> xr.Dataset:
    """Coarse forward/backward alignment of a bidirectional scan.

    The marker delays on *config* are ignored: tttrkit probes with its own
    symmetric margin window and reports the offset it measures against that.

    Returns the tttrkit dataset in seconds: ``forward`` / ``backward`` /
    ``backward_aligned`` over ``pixel``, the scalars ``pixel_shift`` and
    ``time_shift``, ``durations_s`` (start to stop marker, per paired line)
    and a ``time_axis`` coordinate covering the probed window.
    """
    sync_rate = _sync_rate(ptu_data)
    try:
        result = estimate_bidirectional_prealign(
            ptu_data["reader"],
            config,
            chunk_size=int(chunk_records),
            skip_chunks=int(skip_chunks),
            verbose=False,
        )
    except ValueError as e:
        raise RuntimeError(
            f"Pre-alignment failed on this region: {e}\n"
            "Try a larger chunk size or skipping more chunks."
        ) from e
    return result.assign(
        time_shift=float(result["time_shift"].item()) / sync_rate,
        durations_s=result["durations"] / sync_rate,
    ).assign_coords(time_axis=result["time_axis"].values / sync_rate)


def optimize_shift(
    ptu_data: dict,
    config,
    *,
    max_shift_s: float = 5e-6,
    steps: int = 11,
    chunk_records: int = DEFAULT_CHUNK_RECORDS,
    skip_chunks: int = 0,
) -> xr.Dataset:
    """Refine the marker delays of *config* by correlating forward vs backward.

    ``best_shift`` in the result is **relative** to the delays already on
    *config* — add it to both of them rather than assigning it.

    Returned in seconds: ``best_shift`` and the ``test_shift`` /
    ``fit_shift`` coordinates. ``fit_converged`` says whether the Gaussian
    fit converged (``fit`` is NaN otherwise), ``fit_used`` whether
    ``best_shift`` is its peak (otherwise the test shift with the highest
    score: the fit failed, or its peak lies outside the tested range), and
    ``peak_at_edge`` whether the highest score is at an end of the range,
    so the best shift may lie beyond it.
    """
    sync_rate = _sync_rate(ptu_data)
    with warnings.catch_warnings():
        # Reported through peak_at_edge, which the wizard shows
        warnings.filterwarnings("ignore", "The highest score is at the edge")
        result = estimate_bidirectional_shift(
            ptu_data["reader"],
            config,
            max_shift=seconds_to_nsync(max_shift_s, sync_rate),
            steps=int(steps),
            chunk_size=int(chunk_records),
            skip_chunks=int(skip_chunks),
            verbose=False,
        )
    return result.assign(
        best_shift=float(result["best_shift"].item()) / sync_rate
    ).assign_coords(
        test_shift=result["test_shift"].values / sync_rate,
        fit_shift=result["fit_shift"].values / sync_rate,
    )


def segment_profiles(
    ptu_data: dict,
    config,
    *,
    chunk_records: int = DEFAULT_CHUNK_RECORDS,
    skip_chunks: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Forward and backward line profiles at the delays set on *config*.

    Returns ``(forward, backward, time_axis, line_duration_s)``. The time axis
    holds the centre of each pixel's acceptance window in seconds from the
    line start marker — the same reference the pre-alignment plot uses — and
    describes the forward sweep; the backward one runs the other way through
    the same window. *line_duration_s* is the undelayed start-to-stop marker
    time, i.e. where the stop marker really is; unless set, it is the one
    image reconstruction uses (estimated from the first frame).
    """
    sync_rate = _sync_rate(ptu_data)
    try:
        result = bidirectional_profiles(
            ptu_data["reader"],
            config,
            chunk_size=int(chunk_records),
            skip_chunks=int(skip_chunks),
        )
    except ValueError as e:
        raise RuntimeError(
            f"{e}\nTry a larger chunk size or skipping fewer chunks."
        ) from e
    return (
        result["forward"].values.astype(float),
        result["backward"].values.astype(float),
        result["time_axis"].values / sync_rate,
        float(result["line_duration"].item()) / sync_rate,
    )
