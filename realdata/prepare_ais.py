"""Prepare the recorded AIS traffic of the AIS-driven world.

Source: AIS records of cargo and tanker vessels in Danish waters, January to March
2019, from the Danish Maritime Authority, as pre-processed and resampled at 10-min
intervals for TrAISformer (Nguyen and Fablet, IEEE Access 12, 2024;
https://github.com/CIA-Oceanix/TrAISformer, files data/ct_dma/ct_dma_valid.pkl and
data/ct_dma/ct_dma_test.pkl).

Steps
  1. convert every track to local metric coordinates;
  2. compute the speed over ground between consecutive 10-min samples;
  3. split the vessels 70/30 by MMSI into training and test vessels;
  4. estimate the merchant mapping (transit at >= 3 kn, loiter below) from the
     training vessels.

Usage: python realdata/prepare_ais.py      (downloads the two files to data/raw if missing)
"""
import os, pickle, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "data", "ais_pool.pkl")
URL = "https://raw.githubusercontent.com/CIA-Oceanix/TrAISformer/main/data/ct_dma/"
FILES = ("ct_dma_valid.pkl", "ct_dma_test.pkl")
KN = 0.514444
V_LOITER = 3.0                      # kn: transit at or above, loiter below


def fetch():
    os.makedirs(RAW, exist_ok=True)
    for f in FILES:
        p = os.path.join(RAW, f)
        if not os.path.exists(p):
            print("downloading", f)
            urllib.request.urlretrieve(URL + f, p)


def convert(a):
    """TrAISformer rows [lat, lon, sog, cog, t, mmsi], lat/lon scaled to the ROI."""
    lat, lon, t = 55.5 + a[:, 0] * 2.5, 10.3 + a[:, 1] * 2.7, a[:, 4].astype(float)
    lat0, lon0 = lat.mean(), lon.mean()
    x = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110540.0
    dt = np.diff(t)
    ok = np.r_[True, dt > 0]
    x, y, t = x[ok], y[ok], t[ok]
    v = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1.0) / KN
    sog = np.r_[v, v[-1:]] if len(v) else np.zeros(1)
    return x, y, sog


def main():
    fetch()
    tracks = []
    for f in FILES:
        for tr in pickle.load(open(os.path.join(RAW, f), "rb")):
            a = np.asarray(tr["traj"])
            if len(a) < 7:
                continue
            x, y, sog = convert(a)
            tracks.append(dict(mmsi=int(tr["mmsi"]), x=x.astype(np.float32), y=y.astype(np.float32),
                               sog=sog.astype(np.float32)))
    vessels = sorted({t["mmsi"] for t in tracks})
    rng = np.random.default_rng(7)
    test_ids = set(rng.choice(vessels, size=int(round(0.3 * len(vessels))), replace=False).tolist())
    pool = {"train": [t for t in tracks if t["mmsi"] not in test_ids],
            "test": [t for t in tracks if t["mmsi"] in test_ids]}
    v_tr = np.concatenate([t["sog"] for t in pool["train"]])
    transit = float((v_tr >= V_LOITER).mean())
    pool["stats"] = dict(n_vessels_train=len(vessels) - len(test_ids), n_vessels_test=len(test_ids),
                         n_tracks_train=len(pool["train"]), n_tracks_test=len(pool["test"]),
                         psi_merchant_train=(transit, 1 - transit))
    pickle.dump(pool, open(OUT, "wb"))
    print(pool["stats"])


if __name__ == "__main__":
    main()
