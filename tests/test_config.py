"""ScanSettings ↔ tttrkit ScanConfig, the JSON config, and the header."""

import struct

import pytest

from napari_flopa.core.io.config import (
    DEFAULT_SYNC_PERIODS,
    MS,
    US,
    ScanSettings,
    legacy_notes,
)
from napari_flopa.core.io.loader import read_ptu_file
from napari_flopa.core.logger import ProgressLogger

SYNC_RATE = 40e6


def test_scan_config_takes_tttrkit_names_and_sync_counts():
    cfg = ScanSettings(
        lines=100,
        pixels=50,
        max_detector=3,
        accumulations=(1, 2),
        line_start_marker_delay=-1 * US,
        line_stop_marker_delay=2 * US,
        line_duration=0.5 * MS,
    ).to_scan_config(SYNC_RATE)
    assert cfg.max_detector_channels == 3
    assert cfg.line_accumulations == (1, 2)
    assert cfg.line_start_marker_delay == -40
    assert cfg.line_stop_marker_delay == 80
    assert cfg.line_duration == 20_000
    assert cfg.scan_duty is None  # only with harmonic_scan


def test_scan_duty_only_with_harmonic_scan():
    settings = ScanSettings(laser_duty=0.7)
    assert settings.to_scan_config(SYNC_RATE).scan_duty is None
    harmonic = settings.replace(harmonic_scan=True).to_scan_config(SYNC_RATE)
    assert harmonic.scan_duty == 0.7


def test_sync_periods_round_trip():
    settings = ScanSettings(sync_periods=2.1)
    cfg = settings.to_json_dict()
    assert cfg["scan"]["sync_periods"] == 2.1
    assert ScanSettings.from_json_dict(cfg).sync_periods == 2.1
    assert ScanSettings.from_json_dict({}).sync_periods == DEFAULT_SYNC_PERIODS


def test_legacy_tcspc_bins_is_ignored_and_reported():
    cfg = {"scan": {"lines": 10, "tcspc_bins": 4096}}
    assert (
        ScanSettings.from_json_dict(cfg).sync_periods == DEFAULT_SYNC_PERIODS
    )
    notes = legacy_notes(cfg)
    assert len(notes) == 1 and "tcspc_bins" in notes[0]
    assert legacy_notes({"scan": {"lines": 10}}) == []


# A minimal T3 .ptu: tags (name: (type, value)), then no records.
_INT, _FLOAT, _EMPTY = 0x10000008, 0x20000008, 0xFFFF0008
_T3_TAGS = {
    "TTResultFormat_TTTRRecType": (_INT, 0x01010304),  # HydraHarp2 T3
    "TTResultFormat_BitsPerRecord": (_INT, 32),
    "TTResult_SyncRate": (_INT, 80_000_000),
    "MeasDesc_Resolution": (_FLOAT, 16e-12),
}


def _write_ptu(path, tags):
    with open(path, "wb") as f:
        f.write(b"PQTTTR\0\0" + b"1.0\0\0\0\0\0")
        for name, (typecode, value) in tags.items():
            f.write(struct.pack("<32siI", name.encode(), -1, typecode))
            f.write(struct.pack("d" if typecode == _FLOAT else "q", value))
        f.write(struct.pack("<32siI", b"Header_End", -1, _EMPTY))
        f.write(struct.pack("q", 0))
    return str(path)


def test_constants_from_the_header(tmp_path):
    data = read_ptu_file(
        _write_ptu(tmp_path / "ok.ptu", _T3_TAGS),
        logger=ProgressLogger("collect"),
    )
    c = data["constants"]
    assert c["repetition_rate"] == 80e6
    assert c["tcspc_resolution_ns"] == pytest.approx(0.016)
    assert c["resolution_unit"] == "ns"
    assert c["sync_period_channels"] == pytest.approx(1 / (80e6 * 16e-12))
    assert c["pixels_x"] is None  # optional tags may be missing


@pytest.mark.parametrize("tag", ["TTResult_SyncRate", "MeasDesc_Resolution"])
def test_missing_rate_or_resolution_fails(tmp_path, tag):
    tags = {k: v for k, v in _T3_TAGS.items() if k != tag}
    with pytest.raises(ValueError, match=tag):
        read_ptu_file(
            _write_ptu(tmp_path / "missing.ptu", tags),
            logger=ProgressLogger("collect"),
        )
