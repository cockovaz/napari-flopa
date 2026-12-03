import warnings
from collections.abc import Callable

import numpy as np
import xarray as xr
from tttrkit.ptuio import ScanConfig, reconstruct_image

from napari_flopa.core.io.config import DEFAULT_SYNC_PERIODS
from napari_flopa.core.logger import ProgressLogger

#: TTTR records read per iteration — memory/throughput trade-off only, it does
#: not affect the result. Only a lower bound is imposed (very small chunks just
#: add per-iteration overhead); there is no upper limit.
DEFAULT_CHUNK_SIZE = 1_000_000
MIN_CHUNK_SIZE = 100_000

#: How the line duration was obtained (tttrkit's line_duration_source), as
#: shown in the log.
LINE_DURATION_SOURCES = {
    "config": "set",
    "stop_markers": "measured",
    "line_period": "guessed from the line period, no stop markers",
}


def reconstruct_ptu_to_dataset(
    ptu_data: dict,
    scan_config: ScanConfig,
    outputs: list | None = None,
    sync_periods: float = DEFAULT_SYNC_PERIODS,
    logger: ProgressLogger | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    roi_mask: np.ndarray | None = None,
) -> xr.Dataset:
    """
    Full pipeline: reconstruct from already-loaded PTU data → xarray Dataset.

    Runs tttrkit's ``reconstruct_image``, which takes the repetition rate and
    the TCSPC resolution from the file header, estimates the line duration
    from the first frame when *scan_config* leaves it unset, and stops
    reading after the configured frames.

    Args:
        ptu_data: Dict returned by read_ptu_file() with keys 'reader', 'header', 'constants'.
        scan_config: ScanConfig with scan parameters.
        outputs: List of outputs to compute, e.g. ['photon_count', 'mean_arrival_time'].
                 If None, all outputs are computed.
        sync_periods: Laser periods covered by the TCSPC histogram (photons
            with a later TCSPC channel are discarded).
        logger: Optional ProgressLogger.
        progress_callback: Optional ``callable(done_chunks, total_chunks)`` invoked
            after each chunk.
        chunk_size: TTTR records read per iteration. Affects memory use and
            progress granularity only, not the reconstructed data.
        roi_mask: Optional 2D ``(lines, pixels)`` mask; photons outside it
            are discarded in every frame, sequence and detector.

    Returns:
        xr.Dataset with dimensions (frame, sequence, line, pixel, channel).
        Its attrs add, to tttrkit's, ``line_duration_s``,
        ``line_duration_source`` (see LINE_DURATION_SOURCES) and
        ``reconstruction_warnings``: the messages of the warnings tttrkit
        issued (configuration and data quality), for the caller to show.

    Raises:
        RuntimeError: If no photons were assigned (likely wrong scan parameters).
    """
    if logger is None:
        logger = ProgressLogger(mode="print")

    reader = ptu_data["reader"]
    sync_rate = float(reader.header.sync_rate)

    if outputs is None or outputs == ["all"]:
        requested_outputs = None  # tttrkit default = all
    elif outputs == ["mean_arrival_time"]:
        requested_outputs = ["photon_count", "mean_arrival_time"]
    else:
        requested_outputs = outputs

    chunk_size = int(chunk_size or DEFAULT_CHUNK_SIZE)

    def _progress(records: int, total_records: int) -> None:
        chunk_num = -(-records // chunk_size)  # ceil division
        logger.log(f"Processed chunk {chunk_num}...")
        if progress_callback is not None:
            progress_callback(chunk_num, -(-total_records // chunk_size))

    # tttrkit reports problems as warnings. In a worker thread they would only
    # reach stderr, so collect them for the caller. (catch_warnings swaps
    # process-wide state; reconstructions do not run concurrently.)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = reconstruct_image(
            reader,
            scan_config,
            roi_mask=roi_mask,
            outputs=requested_outputs,
            sync_periods=sync_periods,
            chunk_size=chunk_size,
            progress=_progress,
        )
    messages = list(dict.fromkeys(str(w.message) for w in caught))
    for message in messages:
        logger.log(f"Warning: {message}")

    if not ds.attrs.get("photons_in_lines"):
        raise RuntimeError(
            "No photons were assigned to any image segment.\n"
            "Check scan parameters: marker channels, lines, pixels, frames.\n"
            "Use 'Marker Stats' to inspect the file's marker distribution."
            + "".join(f"\n\n{m}" for m in messages)
        )

    ds.attrs["line_duration_s"] = float(ds.attrs["line_duration"] / sync_rate)
    source = ds.attrs.get("line_duration_source")
    ds.attrs["line_duration_source"] = LINE_DURATION_SOURCES.get(
        source, str(source)
    )
    ds.attrs["reconstruction_warnings"] = messages
    return ds
