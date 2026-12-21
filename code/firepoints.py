#!/usr/bin/env python3
"""Active-fire points from the yearly MODIS / VIIRS CSVs under the directory of paths.FIRES (MISR_FIRES), for given dates.

Columns of the CSVs: latitude, longitude, brightness, scan, track, acq_date, acq_time (HHMM UTC),
satellite (Terra / Aqua / N / ...), instrument, confidence, version, bright_t31, frp, daynight, type.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd

FIRE = PATHS.FIRES
COLS = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "frp", "confidence", "daynight"]
_CACHE = {}


def fires(year, dates, source="MODIS"):
    """Fires of one year on the given dates (list of 'YYYY-MM-DD'): DataFrame with lat, lon (deg),
    tmin (minutes since 00:00 UTC of acq_date), date, sat, frp, conf.  Cached per (source, year, dates)."""
    dates = tuple(sorted(set(dates)))
    key = (source, int(year), dates)
    if key not in _CACHE:
        df = pd.read_csv(FIRE / source / f"{year}.csv", usecols=COLS)
        df = df[df["acq_date"].astype(str).isin(dates)]
        hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
        out = pd.DataFrame(dict(lat=df["latitude"].to_numpy(float), lon=df["longitude"].to_numpy(float),
                                tmin=hhmm.str[:2].astype(int).to_numpy() * 60 + hhmm.str[2:4].astype(int).to_numpy(),
                                date=df["acq_date"].astype(str).to_numpy(), sat=df["satellite"].astype(str).to_numpy(),
                                frp=df["frp"].to_numpy(float), conf=df["confidence"].to_numpy()))
        _CACHE[key] = out
    return _CACHE[key]


def block_affine(res):
    """Affine lon/lat <-> (samp, line) of a block from official result rows (res columns: 1 lon, 2 lat, 4 samp, 5 line).
    Returns (A, b) with [lon, lat] = A @ [samp, line] + b."""
    M = np.stack([res[:, 4], res[:, 5], np.ones(len(res))], 1)
    cx, *_ = np.linalg.lstsq(M, res[:, 1], rcond=None)
    cy, *_ = np.linalg.lstsq(M, res[:, 2], rcond=None)
    return np.array([[cx[0], cx[1]], [cy[0], cy[1]]]), np.array([cx[2], cy[2]])


def to_block(lon, lat, A, b):
    """lon/lat arrays -> (samp, line) at 275 m through the inverse affine."""
    sl = np.linalg.solve(A, np.stack([np.asarray(lon, float) - b[0], np.asarray(lat, float) - b[1]]))
    return sl[0], sl[1]


def misr_time_minutes(header, med_line):
    """UTC minutes since midnight of a plume: block start time (header) + line / 512 * 20.7 s."""
    h, m, s = (int(v) for v in header.split(":"))
    return h * 60 + m + s / 60 + float(med_line) / 512 * 20.7 / 60


def load_for_dates(dates, source="MODIS", pad_days=1):
    """Fires of the given dates and their +-pad_days neighbours (for time-difference windows), all years
    concatenated, with a datetime column `t` (minutes since 1970-01-01 UTC)."""
    import datetime as dt
    days = sorted({(dt.date.fromisoformat(d) + dt.timedelta(days=k)).isoformat() for d in dates for k in range(-pad_days, pad_days + 1)})
    parts = []
    for y in sorted({d[:4] for d in days}):
        f = fires(y, [d for d in days if d[:4] == y], source)
        if len(f):
            parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    epoch = dt.date(1970, 1, 1)
    day = np.array([(dt.date.fromisoformat(d) - epoch).days for d in f["date"]], float)
    f["t"] = day * 1440.0 + f["tmin"].to_numpy(float)
    return f


def near(f, lon, lat, radius_deg):
    """Fires within a square of half-width radius_deg around a point."""
    return f[(np.abs(f["lat"].to_numpy() - lat) <= radius_deg) & (np.abs(f["lon"].to_numpy() - lon) <= radius_deg)]


def plume_fire_stats(poly, direc, res, header, f, sat=None):
    """Fire statistics of one official plume against the fires `f` (from load_for_dates): fires inside the
    digitised polygon within +-1 h and +-24 h of the MISR overpass, the nearest fire to the first polygon
    point (MINX's fire location) and its time offset.  Optional satellite filter (e.g. 'Terra')."""
    import cv2
    if sat is not None:
        f = f[f["sat"].str.contains(sat)]
    if len(res) == 0 or len(f) == 0:
        return dict(n_in_1h=0, n_in_24h=0, nearest_km=None, nearest_dt_min=None)
    A, b = block_affine(res)
    lon0, lat0 = float(np.mean(res[:, 1])), float(np.mean(res[:, 2]))
    sub = near(f, lon0, lat0, 3.0)                                  # ~300 km box
    if len(sub) == 0:
        return dict(n_in_1h=0, n_in_24h=0, nearest_km=None, nearest_dt_min=None)
    s, l = to_block(sub["lon"].to_numpy(), sub["lat"].to_numpy(), A, b)
    import datetime as dtm
    d = dtm.date.fromisoformat(header["Date acquired"].strip())
    t_misr = (d - dtm.date(1970, 1, 1)).days * 1440.0 + misr_time_minutes(header["UTC time"].strip(), np.median(res[:, 5]))
    dtm_min = sub["t"].to_numpy() - t_misr
    contour = poly[:, [3, 4]].astype(np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(contour, (float(a), float(c)), False) >= 0 for a, c in zip(s, l)])
    p1 = poly[0]
    dist_km = np.hypot(s - p1[3], l - p1[4]) * 0.275
    j = int(np.argmin(dist_km))
    return dict(n_in_1h=int((inside & (np.abs(dtm_min) <= 60)).sum()), n_in_24h=int((inside & (np.abs(dtm_min) <= 1440)).sum()),
                n_near_block_1h=int((np.abs(dtm_min) <= 60).sum()), nearest_km=round(float(dist_km[j]), 1),
                nearest_dt_min=round(float(dtm_min[j]), 0), nearest_sat=str(sub["sat"].to_numpy()[j]), nearest_frp=round(float(sub["frp"].to_numpy()[j]), 1))


ORBIT_A, ORBIT_P, ORBIT_C = 15758424.939, 16 * 1440 / 233, 0.3458     # block start time: minutes since epoch


def orbit_time_min(orbit, blk):
    """UTC time (minutes since the epoch) of the start of a MISR block, from the 233-orbit / 16-day repeat
    cycle, fitted on 9,850 official file headers 2008-2018 (residual p99 1.1 min)."""
    return ORBIT_A + ORBIT_P * int(orbit) + ORBIT_C * int(blk)


def date_of(t_min):
    import datetime as dt
    return (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=float(t_min))).strftime("%Y-%m-%d")
