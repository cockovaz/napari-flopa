import math
from collections.abc import Callable
from os import PathLike

import xarray as xr
from tttrkit.ptuio import TTTRReader
from tttrkit.ptuio import reconstruct_trace as _reconstruct_trace

from napari_flopa.core.io.config import SCAN_DEFAULTS
from napari_flopa.core.logger import ProgressLogger
from napari_flopa.core.processing.reconstruction import DEFAULT_CHUNK_SIZE

#: Marker time variables of the trace dataset, by marker role.
MARKER_TIME_VARS = {
    "line_start": "line_start_marker_times_s",
    "line_stop": "line_stop_marker_times_s",
    "frame_start": "frame_start_marker_times_s",
}


def reconstruct_trace(
    ptu_path: str | PathLike,
    *,
    start_time: float,
    stop_time: float,
    max_detector: int,
    bin_width_s: float,
    frame_start_marker: int = SCAN_DEFAULTS.frame_start_marker,
    line_start_marker: int = SCAN_DEFAULTS.line_start_marker,
    line_stop_marker: int = SCAN_DEFAULTS.line_stop_marker,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    logger: ProgressLogger | None = None,
    progress_callback: Callable[[int], None] | None = None,
) -> xr.Dataset:
    """Bin photons into a time trace over ``[start_time, stop_time]`` seconds.

    Unlike image reconstruction this ignores scan geometry: every photon of
    the window goes into fixed-width bins per detector, together with the
    marker times inside the same window. Reading stops past the window, so a
    short window out of a long acquisition costs only a few chunks.

    Args:
        ptu_path: Path to the .ptu file.
        start_time: Window start in seconds.
        stop_time: Window end in seconds, reading stops past it.
        max_detector: Number of detector channels to bin.
        bin_width_s: Time bin width in **seconds**, rounded to whole sync
            periods for tttrkit (which bins in nsync).
        frame_start_marker, line_start_marker, line_stop_marker: Marker
            input bits, as in the scan config.
        chunk_size: TTTR records per iteration — throughput only.
        logger: Optional ProgressLogger.
        progress_callback: Optional ``callable(done_chunks)`` after each chunk.

    Returns:
        xr.Dataset with ``photon_count`` (time, channel), its ``time``
        coordinate the bin centres in seconds, and the marker times in
        seconds (see MARKER_TIME_VARS).

    Raises:
        ValueError: If the window is empty, or the header lacks the
            repetition rate.
    """
    if logger is None:
        logger = ProgressLogger(mode="print")
    chunk_size = int(chunk_size or DEFAULT_CHUNK_SIZE)

    def _progress(records: int, _total: int) -> None:
        chunk_num = -(-records // chunk_size)
        logger.log(f"Processed chunk {chunk_num}...")
        if progress_callback is not None:
            progress_callback(chunk_num)

    reader = TTTRReader(str(ptu_path))
    sync_rate = float(reader.header.sync_rate)
    # tttrkit takes whole sync periods: the window rounded outwards
    start_nsync = max(0, math.floor(start_time * sync_rate))
    stop_nsync = math.ceil(stop_time * sync_rate)
    bin_width_nsync = max(1, round(bin_width_s * sync_rate))
    dataset = _reconstruct_trace(
        reader,
        start_nsync=start_nsync,
        stop_nsync=stop_nsync,
        bin_width_nsync=bin_width_nsync,
        max_detector_channels=max_detector,
        outputs=["photon_count", "markers"],
        frame_start_marker_channel=frame_start_marker,
        line_start_marker_channel=line_start_marker,
        line_stop_marker_channel=line_stop_marker,
        chunk_size=chunk_size,
        progress=_progress,
    )
    logger.log("Trace finished.")
    return _to_seconds(dataset, sync_rate)


def _to_seconds(dataset: xr.Dataset, sync_rate: float) -> xr.Dataset:
    """tttrkit's trace (times in nsync) with its times in seconds."""
    time_s = dataset["time"].values / sync_rate
    dataset = dataset.assign_coords(time=("time", time_s, {"units": "s"}))
    for role, var in MARKER_TIME_VARS.items():
        nsync_var = f"{role}_marker_nsync"
        if nsync_var in dataset:
            dataset[var] = dataset[nsync_var] / sync_rate
            dataset = dataset.drop_vars(nsync_var)
    dataset.attrs["sync_rate"] = sync_rate
    return dataset
