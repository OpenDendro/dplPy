import os
import warnings

import numpy as np
import pandas as pd
import pytest

import dplpy as dpl

FH = os.path.join(os.path.dirname(__file__), "..", "data", "fh")


def _q(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ------------------------------------------- block format (Tree) + padding ---

def test_tree_block_format_and_padding_removal():
    # Stradivari CX/MV are raw Tree series in block format (fixed 6-char fields,
    # 10 per row, the last row zero-padded). The padding zeros must not become
    # real rings.
    df = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    assert df.attrs["kind"] == "rwl"
    assert df.index.name == "Year" and np.issubdtype(df.index.dtype, np.integer)
    # CX: DateEnd=1586, Length=72 -> 1515..1586; raw 53 -> 0.53; 8 padding zeros
    cx = df["CX"].dropna()
    assert (int(cx.index.min()), int(cx.index.max())) == (1515, 1586)
    assert len(cx) == 72 and cx.iloc[0] == pytest.approx(0.53)
    # MV: DateEnd=1624, Length=157 -> 1468..1624; 3 padding zeros; last raw 100
    mv = df["MV"].dropna()
    assert len(mv) == 157 and mv.iloc[-1] == pytest.approx(1.0)


# -------------------------------------------------------------- chrono mix ---

def test_chrono_and_tree_mix():
    df = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    assert list(df.columns) == ["RX", "CX", "LX", "MV"]
    assert df.attrs["dplpy_fh_type"] == {"RX": "Chrono", "CX": "Tree",
                                         "LX": "Chrono", "MV": "Tree"}
    # RX Chrono: DateEnd=1624, Length=51 -> 1574..1624; first mean width 102 -> 1.02
    rx = df["RX"].dropna()
    assert (int(rx.index.min()), int(rx.index.max())) == (1574, 1624)
    assert len(rx) == 51 and rx.iloc[0] == pytest.approx(1.02)


def test_chrono_sample_depth_kept():
    df = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    sd = df.attrs["dplpy_fh_sampledepth"]["RX"]
    assert list(sd.columns) == ["depth", "up", "down"]
    # first three rings: depth 1,1,2 ; the 2nd ring has one sample increasing
    assert list(sd["depth"].iloc[:3]) == [1, 1, 2]
    assert int(sd["up"].iloc[1]) == 1 and int(sd["down"].iloc[1]) == 0
    # raw Tree series carry no sample depth
    assert "CX" not in df.attrs["dplpy_fh_sampledepth"]


def test_metadata_on_chrono_file():
    # arbitrary header fields are kept verbatim per series
    df = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    meta = df.attrs["dplpy_fh_metadata"]
    assert meta["RX"]["Species"] == "PCAB"
    assert meta["CX"]["Location"] == "Stradivari harp central part"


# --------------------------------------------- column format, units, scaling ---

def test_column_format_and_unit_scaling():
    df = _q(dpl.read_fh, os.path.join(FH, "synthetic.fh"), verbose=False)
    # A: column format, Unit=1/1000mm -> /1000; B: ';' comment + default /100
    assert list(df["A"].dropna().round(3)) == [1.0, 2.0, 1.5, 2.5]
    assert list(df["B"].dropna().round(3)) == [1.2, 1.3, 1.4]
    assert df.attrs["dplpy_precision"]["A"] == 0.001
    assert df.attrs["dplpy_precision"]["B"] == 0.01
    assert df.attrs["dplpy_mixed_precision"] is True


def test_full_metadata_on_attrs():
    df = _q(dpl.read_fh, os.path.join(FH, "synthetic.fh"), verbose=False)
    meta = df.attrs["dplpy_fh_metadata"]["A"]
    assert meta["Latitude"] == "42.79289" and meta["Longitude"] == "0.03138"
    assert meta["Species"] == "Abies alba Mill." and meta["Elev"] == "1270"
    assert meta["Pith"] == "OK" and meta["WaldKante"] == "WKE"
    # the supported raw/chrono kinds are recorded per series
    assert df.attrs["dplpy_fh_type"]["A"] == "Tree"


def test_pith_offsets_and_ids():
    df = _q(dpl.read_fh, os.path.join(FH, "synthetic.fh"), verbose=False)
    po = df.attrs["po"].set_index("series")["pith_offset"]
    assert po.loc["A"] == 4 and np.isnan(po.loc["B"])   # MissingRingsBefore 3 -> 4
    ids = df.attrs["ids"]
    assert list(ids.loc["A"]) == [1.0, 1.0, "SX"]
    assert ids.loc["B", "tree"] == 2


def test_unsupported_data_block_skipped_with_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = dpl.read_fh(os.path.join(FH, "synthetic.fh"), verbose=False)
    assert "C" not in df.columns                       # the DATA:Quadro block
    assert any("Quadro" in str(x.message) for x in w)


# --------------------------------------------------------------- BC dates ---

def test_bc_correction():
    # synthetic BC1 is a wholly-BC series -5..-1; BC_correction shifts both ends
    # +1 so the axis skips the non-existent year 0 (dplR behaviour)
    off = _q(dpl.read_fh, os.path.join(FH, "synthetic.fh"), verbose=False)["BC1"].dropna()
    on = _q(dpl.read_fh, os.path.join(FH, "synthetic.fh"), BC_correction=True,
            verbose=False)["BC1"].dropna()
    assert (int(off.index.min()), int(off.index.max())) == (-5, -1)
    assert (int(on.index.min()), int(on.index.max())) == (-4, 0)


# ------------------------------------------------- readers() integration ---

def test_readers_dispatches_fh_by_suffix():
    a = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    b = _q(dpl.readers, os.path.join(FH, "stradivari.fh"), verbose=False)
    assert a.equals(b) and b.attrs["kind"] == "rwl"


def test_readers_format_override_and_sniff(tmp_path):
    src = os.path.join(FH, "stradivari.fh")
    # format= forces fh regardless of suffix
    txt = tmp_path / "strad.txt"
    txt.write_text(open(src).read())
    forced = _q(dpl.readers, str(txt), format="fh", verbose=False)
    assert list(forced.columns) == ["RX", "CX", "LX", "MV"]
    # and content-sniffing recognises the HEADER: block for an unknown suffix
    sniffed = _q(dpl.readers, str(txt), verbose=False)
    assert list(sniffed.columns) == ["RX", "CX", "LX", "MV"]


def test_fh_frame_flows_into_detrend_and_chron():
    df = _q(dpl.read_fh, os.path.join(FH, "stradivari.fh"), verbose=False)
    sub = df[["CX", "MV"]]
    det = _q(dpl.detrend, sub, fit="spline", plot=False)
    crn = _q(dpl.chron, det, plot=False)
    assert "std" in crn.columns and len(crn) > 0


# ------------------------------------------------------------- error cases ---

def test_not_an_fh_file_raises(tmp_path):
    p = tmp_path / "x.fh"
    p.write_text("just some text\nno header here\n")
    with pytest.raises(ValueError, match="HEADER"):
        dpl.read_fh(str(p), verbose=False)


def test_missing_required_field_raises(tmp_path):
    p = tmp_path / "bad.fh"
    p.write_text("HEADER:\nKeyCode=Z\nLength=3\nDATA:Tree\n100\n110\n120\n")
    with pytest.raises(ValueError, match="DateEnd"):
        dpl.read_fh(str(p), verbose=False)


def test_too_many_values_raises(tmp_path):
    p = tmp_path / "long.fh"
    p.write_text("HEADER:\nKeyCode=Z\nLength=2\nDateEnd=2000\nDATA:Tree\n"
                 "100\n110\n120\n")
    with pytest.raises(ValueError, match="too many values"):
        dpl.read_fh(str(p), verbose=False)
