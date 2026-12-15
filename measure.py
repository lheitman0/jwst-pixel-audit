"""Measure at fixed catalog sky coordinates. Detector (x, y) is one-based throughout."""
import csv
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from archive import BANDS, IDS, OUT, PAIR, PINS, SAMPLE

STEP = .015  # arcsec
HALF = 114
y, x = np.mgrid[-HALF:HALF+1, -HALF:HALF+1]
GRID = np.stack([x.ravel(), y.ravel()]) * STEP  # east, north
PER_PIXEL = (STEP * np.pi / 648000)**2 * 1e15  # MJy/sr to nJy
shift = np.mgrid[-3:4, -3:4].reshape(2, -1).T * 24
radius = np.linalg.norm(shift, axis=1) * STEP
shift = np.vstack([[0, 0], shift[(radius >= .62) & (radius <= 1.10)]])


def indices(lo, hi):
    yy, xx = np.mgrid[-42:43, -42:43]
    rad = np.hypot(yy, xx) * STEP
    sel = (rad > lo) & (rad < hi)
    return ((yy[sel] + HALF + shift[:, 0, None]) * (2*HALF+1)
            + xx[sel] + HALF + shift[:, 1, None])


CORE = indices(-1, .060001)
DISK = indices(-1, .25)
SKY = indices(.37, .58)


def save(name, records):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def project(frame, wcs, cat):
    xy = frame['xy']
    centers = np.rint(xy).astype(int)
    frac = xy - centers
    rd = cat['rd'][np.searchsorted(IDS, frame['ids'])]
    delta = np.zeros((len(rd), 2, 2))
    delta[:, 0, 0] = 1 / (3600*np.cos(np.deg2rad(rd[:, 1])))
    delta[:, 1, 1] = 1/3600
    ref = wcs.all_world2pix((rd[:, None, :]+delta).reshape(-1, 2), 1, tolerance=1e-6, quiet=True)
    jac = (ref.reshape(-1, 2, 2)-xy[:, None, :]).transpose(0, 2, 1)
    assert np.all((abs(np.linalg.det(jac)) > 220) & (abs(np.linalg.det(jac)) < 285))
    v, u = np.mgrid[-30:31, -30:31]
    for j, i in enumerate(frame['ids']):
        cx, cy = centers[j]-1
        dq = frame['dq'][j] | cat['dq0076'][cy+v, cx+u]
        science = frame['sci'][j]
        clean = np.isfinite(science) & ((dq & 1) == 0)
        r = np.hypot(u-frac[j, 0], v-frac[j, 1])
        sky = clean & (r > 7) & (r <= 13)
        assert sky.sum() > 50
        data = np.where(clean, science - np.median(science[sky]), np.nan)
        yield int(i), (data, jac[j], frac[j], float(frame['seconds']))


def stack(images):
    total = np.zeros(GRID.shape[1])
    weight = np.zeros_like(total)
    for data, jac, offset, duration in images:
        xy = np.rint(jac @ GRID + offset[:, None]).astype(int) + 30
        ii = np.flatnonzero((xy.min(0) >= 0) & (xy.max(0) < len(data)))
        values = data[xy[1, ii], xy[0, ii]]
        ok = np.isfinite(values)
        total[ii[ok]] += values[ok] * duration
        weight[ii[ok]] += duration
    return np.divide(total, weight, out=np.full_like(total, np.nan), where=weight > 0)


def aperture(image):
    flux = image * PER_PIXEL
    annulus = flux[SKY]
    disk = flux[DISK]
    coverage = np.mean(np.isfinite(disk), axis=1)
    good = (coverage >= .98) & np.isfinite(flux[CORE]).all(1) & (np.isfinite(annulus).mean(1) > .9)
    sums = np.nansum(disk - np.nanmedian(annulus, axis=1)[:, None], axis=1)
    offsets = sums[1:][good[1:]]
    if not good[0] or len(offsets) < 12:
        return None, None, coverage[0]
    sigma = 1.4826 * np.median(abs(offsets - np.median(offsets)))
    assert sigma > 0
    return sums[0], sigma, coverage[0]


def photometry(cat, frames, data, model):
    values, pictures, entries = {}, {}, []
    for band in BANDS:
        groups = defaultdict(list)
        for name, (b, wcs) in frames.items():
            if band == b:
                for i, row in project(data[name], wcs, cat):
                    groups[i].append(row)
        for k, i in enumerate(IDS):
            assert len(groups[i]) >= 2
            im = stack(groups[i])
            f, err, coverage = aperture(im)
            old = model[band][k]
            entries.append(dict(id=i, band=band, released_aperture_nJy=old,
                                recovered_nJy=f, local_scatter_nJy=err, coverage=coverage))
            values[i, band] = (f, err)
            if i in PAIR and band == 'f277w':
                pictures[i] = im.reshape(x.shape)[:, ::-1]  # east left
    save('photometry.csv', entries)
    return values, pictures


def raw(cat, data):
    assert cat['dq0063'][808, 1668] == 0 and cat['dq0076'][808, 1668] & 1
    records = []
    dy, dx = np.mgrid[-4:5, -4:5]
    r = np.maximum(abs(dy), abs(dx))
    for name in PINS['raw']:
        f = data[name]
        rates = np.diff(f['reads'].astype(float), axis=0) / (np.diff(f['groups']) * f['tgroup'])[:, None, None, None]
        rates -= np.median(rates[:, :, r == 2], axis=-1)[:, :, None, None]
        for pos, xy in enumerate(f['xy']):
            z = rates[:, pos]
            records.append(dict(file=name, utc=str(f['utc']), position=('pixel', *PAIR)[pos],
                                x=xy[0], y=xy[1], first=z[0, 4, 4], last=z[1, 4, 4],
                                max_neighbor=z.mean(0)[r == 1].max(), peak_3x3=z.mean(0)[r <= 1].max()))
    save('raw.csv', records)
    return records


def twins(values, model):
    by_pixel = defaultdict(list)
    losses = {}
    for k, i in enumerate(IDS):
        f, _ = values[i, 'f277w']
        if i in SAMPLE and SAMPLE[i]['program'] == '2514' and f is not None:
            row = SAMPLE[i]
            by_pixel[row['x'], row['y']].append(i)
            losses[i] = model['f277w'][k]-f
    pairs = []
    for (cx, cy), members in by_pixel.items():
        for a, b in combinations(members, 2):
            if SAMPLE[a]['first_frame'] == SAMPLE[b]['first_frame']:
                continue
            pairs.append(dict(x=cx, y=cy, id_a=a, id_b=b, loss_a=losses[a], loss_b=losses[b]))
    save('pairs.csv', pairs)
    assert PAIR in [(r['id_a'], r['id_b']) for r in pairs]
    u, v = (np.array([r[k] for r in pairs]) for k in ('loss_a', 'loss_b'))
    crossed = np.abs(u[:, None] - v[None, :])[~np.eye(len(u), dtype=bool)]
    return losses, dict(n=len(pairs), median_difference=np.median(abs(u-v)),
                        crossed_difference=np.median(crossed), rho=spearmanr(u, v).statistic)
