import numpy as np
from tttrkit.ptuio import TTTRReader

from napari_flopa.core import provenance
from napari_flopa.core.io.ptu_params import TAG_PARAMS
from napari_flopa.core.logger import ProgressLogger


def format_ptu_header(
    header_tags: dict,
    constants: dict,
    full_header: bool = False,
    constants_source: dict = None,
) -> str:
    """
    Generates a formatted string summary of PTU header and constants.

    Args:
        header_tags: The dictionary of header tags from the PTU file.
        constants: The dictionary of calculated constants.
        full_header: If True, appends the entire raw header dump.
        constants_source: Optional {name: 'metadata'|'default'|'user'|'estimated'} map. When
            given, each key parameter is annotated with an [M]/[D]/[U]/[E] letter.

    Returns:
        A formatted, multi-line string with the summary.
    """
    lines = []

    def _tag(name: str) -> str:
        if constants_source and name in constants_source:
            return f"  [{provenance.letter(constants_source[name])}]"
        return ""

    measurement_sub_mode = header_tags.get("Measurement_SubMode")
    if measurement_sub_mode is not None and measurement_sub_mode < 1:
        lines.append("* WARNING: Not an image. Configure scanning settings.")

    lines += [
        "--- Key Parameters ---",
        f"Repetition Rate:   {constants['repetition_rate']:.2e} Hz{_tag('repetition_rate')}",
        f"TCSPC Resolution:  {constants['tcspc_resolution_ns']:.2e} ns{_tag('tcspc_resolution')}",
        f"Sync Period:       {constants['sync_period_channels']:.0f} channels{_tag('sync_period_channels')}",
        f"Omega:             {constants['omega']:.4e} rad/channel{_tag('omega')}",
        "",
        "--- Image Header ---",
        f"Pixels X:          {constants.get('pixels_x') or 'N/A'}{_tag('pixels_x')}",
        f"Pixels Y:          {constants.get('pixels_y') or 'N/A'}{_tag('pixels_y')}",
        f"Frame Count:       {constants.get('frames') or 'N/A'}{_tag('frames')}",
    ]

    if full_header:
        lines += ["", "--- Full Header ---"]
        for key, value in header_tags.items():
            lines.append(f"{key}: {value}")

    return "\n".join(lines)


def read_ptu_file(
    path: str, header: bool = True, logger: ProgressLogger | None = None
) -> dict:
    """
    Reads a PTU file and creates a standardized dictionary of instrument constants.

    Args:
        path: Path to the .ptu file.
        header: If True, includes the full raw header in the log output.
        logger: Optional ProgressLogger. Defaults to print mode.

    Returns:
        dict with keys: 'reader', 'header', 'constants', 'constants_source'
        (the {name: provenance} map for the constants; see ptu_params.py).

    Raises:
        ValueError: If the file's records cannot be decoded (not T3), or its
            header lacks the repetition rate or the TCSPC resolution.
    """
    if logger is None:
        logger = ProgressLogger(mode="print")

    logger.log(f"Reading PTU file: {path}")
    reader = TTTRReader(path)
    header_tags = reader.header.tags

    # Required: reconstruction, phasor and lifetimes all rest on them.
    try:
        repetition_rate = reader.header.sync_rate
        tcspc_resolution = reader.header.tcspc_resolution
    except ValueError as e:
        raise ValueError(
            f"{e}.\nThe laser repetition rate (TTResult_SyncRate) and the "
            "TCSPC resolution (MeasDesc_Resolution) must be in the header."
        ) from e
    constants = {
        "repetition_rate": repetition_rate,
        "tcspc_resolution": tcspc_resolution,
    }
    constants_source = dict.fromkeys(constants, provenance.METADATA)

    # Optional tag params → value + provenance (see ptu_params.py).
    for p in TAG_PARAMS:
        present = p.tag in header_tags
        constants[p.name] = (
            p.transform(header_tags[p.tag]) if present else p.default
        )
        constants_source[p.name] = (
            provenance.METADATA if present else provenance.DEFAULT
        )

    # Derived constants, all from the two required ones.
    derived = {
        # MeasDesc_Resolution is in seconds
        "tcspc_resolution_ns": tcspc_resolution * 1e9,
        # Lifetimes are in ns; "ch" (channels) was used when the header
        # lacked the resolution, which no longer loads.
        "resolution_unit": "ns",
        "omega": 2 * np.pi * repetition_rate * tcspc_resolution,
        # TCSPC channels in one laser period ('Sync periods' sets the
        # histogram length in these)
        "sync_period_channels": 1 / (repetition_rate * tcspc_resolution),
    }
    constants.update(derived)
    constants_source.update(dict.fromkeys(derived, provenance.METADATA))

    summary_text = format_ptu_header(
        header_tags,
        constants,
        full_header=header,
        constants_source=constants_source,
    )
    logger.log(summary_text)

    return {
        "reader": reader,
        "header": header_tags,
        "constants": constants,
        "constants_source": constants_source,
    }
