"""Run the independent audit offline: python check.py (numpy, scipy, astropy).

No permission or account needed. Outputs measurements.json in this directory.
The distributed windows, calibration rows and input slices suffice.
Coordinates are zero-based (x,y), arrays indexed [y,x].
"""
import csv
from hashlib import sha256
import io
import json

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from footprint import model
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = (37611, 37617)
BANDS = ('F277W', 'F356W', 'F444W')


def camera(row):
    h = fits.Header()
    for k, v in row.items():
        if k in ('ctype1', 'ctype2', 'cunit1', 'cunit2'):
            h[k] = v
        elif k.startswith(('crpix', 'crval', 'cd1_', 'cd2_', 'a_', 'b_')):
            h[k] = int(v) if k.endswith('order') else float(v)
    return WCS(h)


def load(name):
    return json.loads((HERE / name).read_text())


def native_increments(key, metadata, windows):
    """Same-row common-mode rejection per adjacent *stored* group interval.
    A real step in one interval does not set the seven-interval median.
    """
    m = metadata[key]
    reads = windows[key]
    assert sha256(reads.astype('<u2', copy=False).tobytes()).hexdigest() == m['sha256']
    dt = np.diff(m['groups_one_based']) * m['group_seconds']
    diff = np.diff(reads.astype(float), axis=1)
    diff -= np.median(diff, axis=-1, keepdims=True)
    return diff / dt[None, :, None, None]


def covered(inputs):
    all_rows, inventory, headers = {}, {}, {}
    for band in BANDS:
        hdr = fits.Header.fromfile(io.BytesIO(inputs['hdr_' + band].tobytes()))
        headers[band] = hdr
        rows = list(csv.DictReader(io.StringIO(inputs['csv_' + band].tobytes().decode())))
        names = {row['file'] for row in rows}
        assert len(names) == len(rows) == hdr['NDRIZIM']
        assert names == {v for k, v in hdr.items() if k.startswith('FLT0')}
        hits = {}
        for row in rows:
            w = camera(row)
            xy = w.all_world2pix(inputs['rd'], 0, quiet=True)
            if ((xy.min(axis=1) >= 0) & (xy.max(axis=1) <= 2047)).any():
                hits[row['file']] = xy
                all_rows[row['file']] = w
        inventory[band] = dict(listed=len(names), geometric_coverage=hits,
                               header_context=hdr.get('CRDS_CTX'), drizzle_pixfrac=hdr['PIXFRAC'])
    return all_rows, inventory, headers


def field_controls(inputs, key, w, site):
    """Optical field check, using isolated non-target catalog sources only."""
    rd = inputs[key + '_reference_rd']
    ids = inputs[key + '_reference_ids']
    pos = w.all_world2pix(rd, 0)
    centers = inputs[key + '_reference_centers']
    assert np.array_equal(np.rint(pos).astype(int), centers)
    a = inputs[key + '_reference_SCI'].astype(float)
    q = inputs[key + '_reference_DQ']
    dy, dx = np.mgrid[-6:7, -6:7]
    radius = np.hypot(dx, dy)
    annulus = (radius >= 4) & (radius < 6)
    a -= np.nanmedian(a[:, annulus], axis=1)[:, None, None]
    noise = 1.4826 * np.nanmedian(abs(a[:, annulus]), axis=1)
    core = radius <= 2
    valid = ((np.max(np.nan_to_num(a[:, core]), axis=1) > noise * 8) &
             (q[:, core] == 0).all(1) & np.isfinite(a[:, radius <= 3]).all(1))
    a = np.nan_to_num(a[valid])
    centers, pos = centers[valid], pos[valid]
    sx, sy = (pos - centers).T
    for _ in range(6):
        r2 = (dx - sx[:, None, None])**2 + (dy - sy[:, None, None])**2
        values = np.exp(-r2 / (2 * 1.45**2)) * a
        norm = values.sum(axis=(1, 2))
        sx = (values * dx).sum(axis=(1, 2)) / norm
        sy = (values * dy).sum(axis=(1, 2)) / norm
    shifts = np.column_stack((sx, sy)) + centers - pos
    peak = a[:, 4:9, 4:9].reshape(len(a), 25).argmax(1)
    y, x = np.divmod(peak, 5)
    y, x, i = y + 4, x + 4, np.arange(len(y))
    wing = a[i, y-1, x] + a[i, y+1, x] + a[i, y, x-1] + a[i, y, x+1]
    return dict(n_candidates=len(rd), n_kept=len(pos), ids=ids[valid],
                median_offset_xy=np.median(shifts, axis=0),
                radial_offset_q50_q68_q95=np.quantile(np.linalg.norm(shifts, axis=1), [.5, .68, .95]),
                within_600_pixels=int((np.linalg.norm(pos - site, axis=1) < 600).sum()),
                wing_over_peak_min_q10_median=np.quantile(wing / a[i, y, x], [0., .1, .5]))


def mask_and_calibration(inputs, key, site, xy):
    raw = io.BytesIO(inputs[key + '_hdr'].tobytes())
    header = fits.Header.fromfile(raw)
    sci_header = fits.Header.fromfile(raw)
    assert header['FILENAME'] == f'jw{key}_nrcalong_cal.fits'
    assert (header['FASTAXIS'], header['SLOWAXIS']) == (-1, 2)
    native = WCS(sci_header, fix=False).all_world2pix(inputs['rd'], 0)
    centers = inputs[key + '_centers']
    assert np.array_equal(np.rint(xy).astype(int), centers)
    # One 61x61 stamp per frame so the overlapping two targets don't double
    # the per-frame mask tally. These are not independent trials.
    science = inputs[key + '_SCI'][1]
    dq = inputs[key + '_DQ'][1]
    mask = inputs['mask_0076']
    px, py = centers[1] - inputs['mask_origin']
    y, x = np.mgrid[-30:31, -30:31]
    invalid = (dq & 1) != 0
    errors = {}
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            bad = (mask[py + y + oy, px + x + ox] & 1) != 0
            errors[f'{ox},{oy}'] = int((bad != invalid).sum())
    ix, iy = site - centers[1] + 30
    return dict(context=header['CRDS_CTX'], version=header['CAL_VER'], mask=header['R_MASK'],
                dark=header['R_DARK'], photmjsr=sci_header['PHOTMJSR'],
                native_cal_sip_xy=native, native_distance=np.linalg.norm(native - site, axis=1),
                central_dq=int(dq[iy, ix]), central_sci_finite=np.isfinite(science[iy, ix]),
                near_dq=dq[iy-1:iy+2, ix-1:ix+2], n_dnu=invalid.sum(),
                dnu_mismatches_by_xy_shift=errors)


def mask_at(inputs, meta, pt):
    x, y = pt - inputs['mask_origin']
    values = {n: int(inputs['mask_' + n][y, x]) for n in ('0063', '0076')}
    return {name: dict(value=q, decoded=[v for b, v in meta['bits'].items() if int(b) & q])
            for name, q in values.items()}


def reference_delta(site, group_seconds):
    result = {}
    for version, r in load('references.json').items():
        assert np.array_equal(r['center_xy_zero_based'], site)
        groups = np.array(r['rapid_groups_one_based']).reshape(2, 8)
        assert np.array_equal(groups, np.arange(1, 9)[None, :] + np.array([[0], [70]]))
        rows = np.array(r['rows']).reshape(2, 8, 17)
        rates = {}
        for n in (2, 8):
            means = rows[:, :n].mean(axis=1)
            slope = (means[1] - means[0]) / (7 * group_seconds)
            rates['MEDIUM' + str(n)] = dict(center_dn_s=slope[8],
                above_row_dn_s=slope[8] - np.median(slope))
        result[version] = dict(dq=r['row_dq'][8], pedigree=r['pedigree'], rates=rates)
    return result


def audit(inputs, windows):
    m = load('ranges.json')
    meta = load('sources.json')
    SCIENCE = [k for k in m if m[k]['filter'] in BANDS]
    DARKS = [k for k in m if m[k]['filter'] == 'N/A']
    assert len(SCIENCE) == len(DARKS) == 7
    camera_map, inventory, headers = covered(inputs)
    names = [f'jw{key}_nrcalong_rate.fits' for key in SCIENCE]
    sky = np.stack([camera_map[name].all_world2pix(inputs['rd'], 0) for name in names])
    steps = np.stack([native_increments(k, m, windows)[0] for k in SCIENCE])
    orig = np.array(m[SCIENCE[0]]['origin_xy'])
    assert all(m[k]['origin_xy'] == orig.tolist() for k in SCIENCE)
    # Search ALL pixels in the box without any mask. Keep every site with a
    # strictly positive same-row excess in all 49 consecutive-group intervals.
    floor = steps.min(axis=(0, 1))
    sites = np.column_stack(np.nonzero(floor > 0))[:, ::-1] + orig
    # Select by proximity to *both* rows, allowing a different exposure for
    # each. No dark, CRDS, or mosaic flux information is used for this choice.
    distances = np.linalg.norm(sky[None, ...] - sites[:, None, None, :], axis=-1)
    site = sites[distances.min(1).max(1).argmin()]
    x, y = site - orig
    report = dict(ids=IDS, rd_deg=inputs['rd'], search_origin_xy=orig, n_sites=floor.size,
                  positive_all_intervals=[], site_xy=site, inventory=inventory, exposures=[],
                  darks=[], reference_counterfactual=reference_delta(site, m[SCIENCE[0]]['group_seconds']))
    for pt, dist in zip(sites, distances):
        ix, iy = pt - orig
        rate = steps[:, :, iy, ix]
        report['positive_all_intervals'].append(dict(xy=pt, min_distance_per_id=dist.min(0),
            interval_min_median_max=np.quantile(rate, [0., .5, 1.]), mask=mask_at(inputs, meta, pt)))
    report['best_other_minimum_dn_s'] = np.max(floor[floor <= 0])
    report['masks'] = meta['masks']
    calibrated, rates = {}, {}
    for key, name, xy, delta in zip(SCIENCE, names, sky, steps):
        raw = windows[key][0].astype(float)
        # Check the independently assembled original subset, including neighbors.
        sample = raw[[0, 4, 7], y-2:y+3, x-2:x+3]
        assert np.array_equal(sample, inputs[key + '_sample'])
        cal = mask_and_calibration(inputs, key, site, xy)
        calibrated[name] = cal['photmjsr']
        med = np.median(delta, axis=0)
        center = delta[:, y, x]
        rates[name] = med[y, x]
        full_bg = np.diff(raw, axis=0) / m[key]['group_seconds']
        whole = full_bg[:, y, x] - np.median(full_bg, axis=(1, 2))
        wing = med[y-1, x] + med[y+1, x] + med[y, x-1] + med[y, x+1]
        nearest = []
        for ix, iy in np.rint(xy).astype(int) - orig:
            patch = med[iy-2:iy+3, ix-2:ix+3]
            nearest.append(dict(nearest_xy=[ix + orig[0], iy + orig[1]], rate_dn_s=med[iy, ix],
                                max_within_5x5_dn_s=patch.max()))
        neighbors = delta[:, y-1:y+2, x-1:x+2].reshape(len(delta), 9)
        report['exposures'].append(dict(key=key, band=m[key]['filter'], mode=m[key]['mode'],
            group_seconds=m[key]['group_seconds'], raw_group_dn=raw[:, y, x],
            site_interval_dn_s=center, median_dn_s=med[y, x], alternative_box_median_dn_s=np.median(whole),
            fraction_after_removing_largest=1 - center.max()/center.sum(),
            max_adjacent_interval_dn_s=np.delete(neighbors, 4, axis=1).max(),
            wing_over_peak=wing / med[y, x], site_3x3_medians=med[y-1:y+2, x-1:x+2],
            survey_xy=xy, site_to_sky_distance_pix=np.linalg.norm(xy - site, axis=1),
            projected_site_deg=camera_map[name].all_pix2world([site], 0)[0],
            sky_cells=nearest, cal=cal, controls=field_controls(inputs, key, camera_map[name], site)))
    for key in DARKS:
        z = native_increments(key, m, windows)
        ix, iy = site - m[key]['origin_xy']
        signal = z[:, :, iy, ix]
        level = np.median(signal)
        report['darks'].append(dict(key=key, date=m[key]['date'], mode=m[key]['mode'],
            groups=m[key]['groups_one_based'], by_integration_dn_s=signal, pooled_median_dn_s=level,
            rank_of_289=int(1 + np.sum(np.median(z, axis=(0, 1)) > level))))
    hdr = headers['F277W']
    w = WCS(hdr, fix=False)
    np.testing.assert_allclose(w.all_world2pix(inputs['rd'], 0), inputs['survey_xy'], atol=1.e-5, rtol=0)
    frames = [(n, camera_map[n]) for n in inventory['F277W']['geometric_coverage']]
    report['f277w'] = {str(sid): model(pos, site, frames, rates, calibrated, w, hdr,
        inputs['mosaic'], inputs['mosaic_origin']) for sid, pos in zip(IDS, inputs['rd'])}
    return report


if __name__ == '__main__':
    for name, digest in load('sources.json')['sha256'].items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    with np.load(HERE / 'inputs.npz') as inputs, np.load(HERE / 'windows.npz') as windows:
        result = audit(inputs, windows)
    (HERE / 'measurements.json').write_text(json.dumps(result, indent=2, allow_nan=False,
        default=lambda item: item.tolist()) + '\n')
    for sid, r in result['f277w'].items():
        print(sid, 'fixed detector R2', round(r['fixed_detector_r2'], 4),
              'variable point source R2', round(r['optical']['variable_r2'], 4))
