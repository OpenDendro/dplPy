__copyright__ = """
   dplPy for tree ring width time series analyses
   Copyright (C) 2024  OpenDendro

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
__license__ = "GNU GPLv3"

# Title: read_fh.py
# Project: OpenDendro dplPy
# Description: Read Heidelberg-format (.fh) ring-width files, as written by
#              TSAP-Win / CDendro and favoured in European dendroarchaeology.
#              A port of dplR's read.fh (Bunn et al.), extended to also parse
#              Chrono blocks (mean width + sample depth) and to keep the full
#              per-series header metadata (coordinates, species, pith, sapwood,
#              bark, location) that the format carries. A .fh file is a sequence
#              of HEADER: blocks (key=value metadata) each followed by one DATA:
#              block; DATA:Tree / DATA:Single are raw ring widths, DATA:Chrono /
#              DATA:HalfChrono are a built chronology with per-year sample depth.

import os

import numpy as np
import pandas as pd

from ._validate import _warn, _require_year_index


# Header fields with dedicated handling; everything else is kept verbatim in the
# per-series metadata dict on df.attrs["dplpy_fh_metadata"].
_SUPPORTED_DATA = ("Tree", "Single", "Chrono", "HalfChrono")
_RAW_DATA = ("Tree", "Single")          # raw ring widths
_CHRONO_DATA = ("Chrono", "HalfChrono")  # mean width + sample depth (+ up/down)


def _parse_unit(unit_str, keycode):
    """Return (multiplier, divisor) from a ``Unit=`` value. Default scaling is a
    divisor of 100 (raw hundredths of a mm -> mm), matching dplR. ``Unit=1/1000mm``
    gives (1, 1000); ``Unit=10`` gives (10, 1)."""
    u = unit_str.replace("mm", "").strip()
    if "/" in u:
        num, den = u.split("/", 1)
        mult, div = float(num), float(den)
    else:
        mult, div = float(u), 1.0
    if not np.isfinite(mult) or not np.isfinite(div) or div == 0:
        raise ValueError("in series %s: cannot interpret 'Unit' line %r"
                         % (keycode, unit_str))
    return mult, div


def _parse_header(block_lines):
    """Parse a HEADER block's ``key=value`` lines into a dict. Keys keep their
    original spelling except ``Keycode`` is normalised to ``KeyCode``."""
    meta = {}
    for ln in block_lines:
        if "=" not in ln:
            continue
        key, _, val = ln.partition("=")
        key = key.strip()
        if key.lower() == "keycode":
            key = "KeyCode"
        meta[key] = val.strip()
    return meta


def _ints_from(region_lines):
    """All whitespace-separated integers in a data region, ``;`` comments removed."""
    out = []
    for ln in region_lines:
        ln = ln.split(";", 1)[0]
        for tok in ln.split():
            out.append(int(float(tok)))
    return out


def _parse_raw_data(region_lines, keycode):
    """Ring widths from a Tree/Single DATA block, as integers before unit scaling.

    dplR's heuristic picks the layout from the first data line: a short line
    (< 60 chars) or one carrying a ``;`` comment is column format (one value per
    line); anything else is block format (fixed 6-char fields, 10 per row, the
    last row zero-padded). Trailing padding zeros are dropped in block format
    only -- a column-format file has exactly one line per ring."""
    first = region_lines[0] if region_lines else ""
    column_format = len(first) < 60 or (";" in first)
    if column_format:
        data = []
        for ln in region_lines:
            ln = ln.split(";", 1)[0].strip()
            if ln == "":
                continue
            data.append(int(float(ln)))
        return data
    # block format: fixed 6-char fields, 10 per row
    data = []
    for ln in region_lines:
        if ln.strip() == "":
            continue
        row = [ln[i:i + 6] for i in range(0, 60, 6)]
        for field in row:
            field = field.strip()
            data.append(int(float(field)) if field != "" else 0)
    # drop trailing padding zeros (keep any interior zeros)
    last_nonzero = -1
    for i, v in enumerate(data):
        if v != 0:
            last_nonzero = i
    return data[:last_nonzero + 1]


def _parse_chrono_data(region_lines, keycode):
    """A Chrono/HalfChrono DATA block as (widths, depth, up, down) integer lists.

    Each ring is four values -- mean ring width, sample depth (number of
    radii), and the count of samples increasing / decreasing versus the previous
    ring (the ingredients of the Gleichlaeufigkeit). Values are whitespace
    separated; the last row is zero-padded to fill the line, so trailing
    all-zero groups are dropped."""
    nums = _ints_from(region_lines)
    if len(nums) % 4 != 0:
        raise ValueError("in series %s: Chrono data length %d is not a multiple "
                         "of 4" % (keycode, len(nums)))
    groups = [tuple(nums[i:i + 4]) for i in range(0, len(nums), 4)]
    # drop trailing all-zero (padding) groups
    last = -1
    for i, g in enumerate(groups):
        if any(g):
            last = i
    groups = groups[:last + 1]
    widths = [g[0] for g in groups]
    depth = [g[1] for g in groups]
    up = [g[2] for g in groups]
    down = [g[3] for g in groups]
    return widths, depth, up, down


def read_fh(fname, BC_correction=False, encoding=None, verbose=True):
    """Read a Heidelberg-format (.fh) ring-width file into a pandas DataFrame.

    The Heidelberg (TSAP-Win / CDendro) format is a sequence of ``HEADER:``
    metadata blocks, each followed by one ``DATA:`` block. ``DATA:Tree`` and
    ``DATA:Single`` hold raw ring widths; ``DATA:Chrono`` and ``DATA:HalfChrono``
    hold a built chronology (mean ring width with a per-year sample depth). All
    series are returned as columns of one year-indexed ring-width frame, exactly
    as ``dpl.readers`` returns a Tucson file, so the result flows straight into
    ``detrend``/``chron``. A port of dplR's ``read.fh``, extended to also read
    Chrono blocks and to keep the full header metadata the format carries.

    Parameters
    ----------
    fname : str or path-like
        a ``.fh`` file. A local path or an http(s) URL.
    BC_correction : bool, default False
        the .fh format allows a year 0 but the rwl year axis does not. When a
        series spans BC to AD (or is wholly BC), ``True`` shifts the BC part by
        +1 so the returned years have no year 0. Matches dplR's ``BC_correction``.
    encoding : str or None, default None
        character encoding. ``None`` reads as UTF-8 and falls back to latin1 with
        a warning (the free-text German/Czech/Polish header fields are a common
        source of non-UTF-8 bytes). The encoding used is recorded on
        ``df.attrs["dplpy_encoding"]``.
    verbose : bool, default True
        print the one-line summary and the per-series table (id, span, scaling).

    Returns
    -------
    pandas.DataFrame
        year-indexed ring widths (``df.attrs["kind"] == "rwl"``), one column per
        series in file order. Metadata is attached to ``df.attrs``:

        - ``dplpy_fh_metadata`` : ``{series: {header field: value}}`` -- every
          header line kept verbatim (coordinates, species, pith, sapwood, bark
          (WaldKante), location, operator, ...).
        - ``dplpy_fh_type`` : ``{series: "Tree"|"Single"|"Chrono"|"HalfChrono"}``.
        - ``dplpy_fh_sampledepth`` : ``{series: DataFrame}`` -- for each Chrono
          series, a year-indexed frame of ``depth`` (radii), ``up`` and ``down``.
        - ``dplpy_precision`` : ``{series: mm}`` -- the measurement resolution
          from each series' unit (default 0.01 mm).
        - ``po`` : ``DataFrame[series, pith_offset]`` -- present when any series
          carries ``MissingRingsBefore`` (the rings-to-pith count + 1).
        - ``ids`` : ``DataFrame`` of tree/core/site IDs -- present when every
          series has a known tree and core number.

    Notes
    -----
    A chronology (Chrono/HalfChrono) and raw series (Tree/Single) can coexist in
    one file and are returned together as columns of the same frame; the
    ``dplpy_fh_type`` attribute records which is which, and the per-year sample
    depth of each chronology is kept on ``dplpy_fh_sampledepth``.

    References
    ----------
    .. [1] https://opendendro.github.io/dplPy/reference/io/#read_fh
    """
    fname = os.fspath(fname)
    from .readers import _read_source
    text, enc, enc_assumed = _read_source(fname, encoding)
    lines = [ln.rstrip("\r") for ln in text.split("\n")]

    header_idx = [i for i, ln in enumerate(lines) if ln.strip() == "HEADER:"]
    data_idx = [i for i, ln in enumerate(lines) if ln.strip().startswith("DATA:")]
    if not header_idx or not data_idx:
        raise ValueError("%s is not a Heidelberg (.fh) file: no HEADER:/DATA: "
                         "blocks found." % os.path.basename(fname))

    data_set = sorted(data_idx)
    series = []           # list of dicts, one per usable block
    skipped_types = {}    # unsupported DATA: types -> count

    for k, h in enumerate(header_idx):
        h_next = header_idx[k + 1] if k + 1 < len(header_idx) else len(lines)
        # the DATA: line belonging to this header
        d = next((j for j in data_set if h < j < h_next), None)
        if d is None:
            _warn("HEADER block at line %d has no DATA block; skipped." % (h + 1))
            continue
        dtype = lines[d].strip()[len("DATA:"):].strip()
        header_lines = lines[h + 1:d]
        region = lines[d + 1:h_next]
        meta = _parse_header(header_lines)
        keycode = meta.get("KeyCode")
        if not keycode:
            _warn("a HEADER block near line %d has no KeyCode; skipped." % (h + 1))
            continue
        if dtype not in _SUPPORTED_DATA:
            skipped_types[dtype] = skipped_types.get(dtype, 0) + 1
            continue

        if "Length" not in meta:
            raise ValueError("in series %s: no 'Length' line" % keycode)
        if "DateEnd" not in meta:
            raise ValueError("in series %s: no 'DateEnd' line" % keycode)
        length = int(float(meta["Length"]))
        end_year = int(float(meta["DateEnd"]))
        if "DateBegin" in meta:
            start_year = int(float(meta["DateBegin"]))
        else:
            start_year = end_year - length + 1
        # BC/AD: the .fh format permits year 0; the rwl axis does not. Shift the
        # BC part by +1 so the returned axis skips year 0 (dplR BC_correction).
        if BC_correction:
            if start_year < 0 and end_year > 0:
                start_year += 1
            elif start_year < 0 and end_year < 0:
                start_year += 1
                end_year += 1

        mult, div = 1.0, 100.0
        if "Unit" in meta:
            mult, div = _parse_unit(meta["Unit"], keycode)

        if dtype in _RAW_DATA:
            raw = _parse_raw_data(region, keycode)
            depth = up = down = None
        else:
            raw, depth, up, down = _parse_chrono_data(region, keycode)

        n_expected = end_year - start_year + 1
        if n_expected < 0:
            raise ValueError("series %s has an end date before the start date"
                             % keycode)
        n_true = len(raw)
        if n_true < n_expected:
            raise ValueError("in series %s: too few values (expected %d, got %d)"
                             % (keycode, n_expected, n_true))
        if n_true > n_expected:
            raise ValueError("in series %s: too many values (expected %d, got %d)"
                             % (keycode, n_expected, n_true))

        widths = np.array(raw, dtype=float) * mult / div
        series.append({
            "keycode": keycode, "type": dtype, "meta": meta,
            "start": start_year, "end": end_year,
            "precision": mult / div,
            "widths": widths,
            "depth": depth, "up": up, "down": down,
        })

    if skipped_types:
        for t, c in skipped_types.items():
            _warn("%d DATA:%s block(s) are an unsupported Heidelberg data type "
                  "and were skipped." % (c, t))
    if not series:
        raise ValueError("%s has no series in a supported DATA format (Tree, "
                         "Single, Chrono, HalfChrono)." % os.path.basename(fname))

    # duplicate keycodes: keep all, warn (rwl needs unique columns)
    seen = {}
    for s in series:
        kc = s["keycode"]
        if kc in seen:
            seen[kc] += 1
            new = "%s_%d" % (kc, seen[kc])
            _warn("duplicate KeyCode %r; the later series is kept as %r."
                  % (kc, new))
            s["keycode"] = new
        else:
            seen[kc] = 1

    min_year = min(s["start"] for s in series)
    max_year = max(s["end"] for s in series)
    span = np.arange(min_year, max_year + 1)
    # build every column up front and construct the frame once (avoids the
    # fragmentation of inserting columns one at a time)
    cols = {}
    meta_all, type_all, prec_all, depth_all = {}, {}, {}, {}
    po_rows, id_rows = [], []
    for s in series:
        kc = s["keycode"]
        arr = np.full(len(span), np.nan)
        i0 = s["start"] - min_year
        arr[i0:i0 + len(s["widths"])] = s["widths"]
        cols[kc] = arr
        meta_all[kc] = s["meta"]
        type_all[kc] = s["type"]
        prec_all[kc] = s["precision"]
        if s["depth"] is not None:
            depth_all[kc] = pd.DataFrame(
                {"depth": s["depth"], "up": s["up"], "down": s["down"]},
                index=pd.Index(np.arange(s["start"], s["end"] + 1), name="Year"))
        # pith offset from MissingRingsBefore (rings to pith; +1 as dplR)
        m = s["meta"]
        po = np.nan
        if "MissingRingsBefore" in m:
            try:
                v = float(m["MissingRingsBefore"])
                if v >= 0 and v == round(v):
                    po = int(v) + 1
            except ValueError:
                pass
        po_rows.append((kc, po))
        id_rows.append((kc, _num_or_nan(m.get("TreeNo")),
                        _num_or_nan(m.get("CoreNo")), m.get("SiteCode")))

    frame = pd.DataFrame(cols, index=pd.Index(span, name="Year"))
    frame = _require_year_index(frame, "data")

    attrs = {
        "kind": "rwl",
        "dplpy_fh_metadata": meta_all,
        "dplpy_fh_type": type_all,
        "dplpy_fh_sampledepth": depth_all,
        "dplpy_precision": prec_all,
        "dplpy_mixed_precision": len(set(prec_all.values())) > 1,
        "dplpy_encoding": enc,
        "dplpy_encoding_assumed": enc_assumed,
    }
    # pith offsets: attach as dplR-style table when any are known
    if any(not _isnan(po) for _, po in po_rows):
        attrs["po"] = pd.DataFrame(
            {"series": [kc for kc, _ in po_rows],
             "pith_offset": [po for _, po in po_rows]})
    # tree/core/site IDs: attach when every series has tree and core numbers
    trees = [t for _, t, _, _ in id_rows]
    cores = [c for _, _, c, _ in id_rows]
    if trees and not any(_isnan(t) for t in trees) and not any(_isnan(c) for c in cores):
        ids = pd.DataFrame({"tree": trees, "core": cores},
                           index=[kc for kc, *_ in id_rows])
        sites = [s for _, _, _, s in id_rows]
        if any(s is not None for s in sites):
            ids["site"] = sites
        attrs["ids"] = ids

    frame.attrs.update(attrs)

    if enc_assumed:
        _warn("%s is not valid UTF-8; read as latin1. Non-ASCII header text "
              "(accented names) may be approximate -- pass encoding= to silence "
              "this." % os.path.basename(fname))

    if verbose:
        n = len(series)
        print("There %s %d series" % ("is" if n == 1 else "are", n))
        for s in series:
            print("%-10s %6d %6d  %s" % (s["keycode"], s["start"], s["end"],
                                         s["type"]))

    return frame


def _num_or_nan(x):
    if x is None:
        return np.nan
    try:
        v = float(x)
        return v if v == round(v) else np.nan
    except ValueError:
        return np.nan


def _isnan(x):
    try:
        return np.isnan(x)
    except TypeError:
        return x is None


def read_fh_single(fname, BC_correction=False, encoding=None, verbose=True):
    """``read_fh`` wrapper used by ``dpl.readers`` -- returns the ring-width frame."""
    return read_fh(fname, BC_correction=BC_correction, encoding=encoding,
                   verbose=verbose)
