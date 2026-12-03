from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TagParam:
    """One instrument constant read directly from a PTU header tag."""

    name: str  # key in the constants dict
    tag: str  # PTU header tag to read
    default: Any = None  # value used when the tag is absent
    transform: Callable[[Any], Any] = lambda v: v  # applied to the raw tag


#: Optional header values. The repetition rate and the TCSPC resolution are
#: not among them: they are required, and read through tttrkit's Header,
#: which raises when the file lacks them (see loader.read_ptu_file).
TAG_PARAMS: list[TagParam] = [
    TagParam("pixels_x", "ImgHdr_PixX", None, int),
    TagParam("pixels_y", "ImgHdr_PixY", None, int),
    TagParam("frames", "ImgHdr_NumberOfFrames", None, int),
    # Elapsed time when acquisition stopped, in ms. Unlike
    # MeasDesc_AcquisitionTime (the *requested* time) this matches the
    # records, so it bounds how far a trace can run.
    TagParam(
        "acquisition_time", "TTResult_StopAfter", None, lambda v: v / 1e3
    ),
]

PARAMS_BY_NAME: dict[str, TagParam] = {p.name: p for p in TAG_PARAMS}


def read_tag(header_tags: dict, name: str) -> Any:
    """Return a single param's value from *header_tags* (value only)."""
    p = PARAMS_BY_NAME[name]
    if p.tag in header_tags:
        return p.transform(header_tags[p.tag])
    return p.default
