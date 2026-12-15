"""Forward model of the two F277W sky patches; no fit to the detector position.

With the mosaic header's square drop, build an overlap/normalization matrix
from the two covering rate WCSes. The per-frame WHT cards are *proxies* for
local weights. No historical per-pixel blot flags or weights are available.
"""
import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import j1


def overlap(corners, center):
    """Area of a convex drop clipped against one unit output pixel."""
    points = list(corners - center)
    for axis in (0, 1):
        for sign in (-1, 1):
            if not points:
                return 0.
            clipped = []
            a = points[-1]
            for b in points:
                da, db = sign * a[axis] - .5, sign * b[axis] - .5
                if (da > 0) != (db > 0):
                    clipped.append(a + da / (da - db) * (b - a))
                if db <= 0:
                    clipped.append(b)
                a = b
            points = clipped
    return .5 * abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(points, points[1:] + points[:1])))


def matrix(w, mosaic_wcs, rd, output, pixfrac):
    source = w.all_world2pix([rd], 0)[0]
    xy = np.rint(source).astype(int) + np.mgrid[-5:6, -5:6][::-1].reshape(2, -1).T
    square = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * pixfrac / 2
    corners = (xy[:, None, :] + square).reshape(-1, 2)
    sky = w.all_pix2world(corners, 0)
    polygons = mosaic_wcs.all_world2pix(sky, 0).reshape(len(xy), 4, 2)
    mat = np.zeros((len(output), len(xy)))
    for j, poly in enumerate(polygons):
        near = np.all((output > poly.min(0) - .5) & (output < poly.max(0) + .5), axis=1)
        for i in np.flatnonzero(near):
            mat[i, j] = overlap(poly, output[i])
    # Omit native samples with no overlap before doing any PSF integrations.
    keep = mat.max(0) > 0
    return mat[:, keep], xy[keep], xy[keep] - source


def fit(y, profile):
    """Non-negative amplitude and free constant. Descriptive, not a chi-square."""
    p, v = profile - profile.mean(), y - y.mean()
    alpha = max(0., p @ v / (p @ p)) if p.any() else 0.
    residual = v - alpha * p
    return dict(r2=1 - residual @ residual / (v @ v), amplitude=alpha,
                rms_njy=np.sqrt(np.mean(residual**2)))


def optical(y, weights, delta):
    """Generous optical alternative: variable sky amplitudes in the two frames,
    continuous common shift, and adjustable diffraction scale. Dithers have nearly
    identical scale/orientation locally; the same offset in native pixels is used.
    """
    axis = (np.arange(12) + .5) / 12 - .5
    dx, dy = np.meshgrid(axis, axis)
    samples = [(d[:, 0, None] + dx.ravel(), d[:, 1, None] + dy.ravel()) for d in delta]
    v = y - y.mean()

    def evaluate(params):
        sx, sy, lam = params
        scale = np.pi * 6.5 * .063 * np.pi / 648000 * 1e6 / lam
        profiles = []
        for mat, (x, y0) in zip(weights, samples):
            arg = np.hypot(x - sx, y0 - sy) * scale
            airy = np.divide(2 * j1(arg), arg, out=np.ones_like(arg), where=arg > 0)**2
            profiles.append(mat @ np.mean(airy, axis=1))
        prediction = np.column_stack(profiles)
        design = prediction - prediction.mean(0)
        amplitudes = nnls(design, v)[0]
        return v - design @ amplitudes, amplitudes, prediction

    # At the native sampling a PSF can be sensitive to pixel phase. Start
    # from each side as well as the catalog center. Do not require steady flux.
    solutions = [least_squares(lambda p: evaluate(p)[0], [x, y0, 2.77],
                               bounds=([-1, -1, 2.3], [1, 1, 3.2]), max_nfev=60)
                 for x, y0 in ((0, 0), (.5, .5), (-.5, -.5), (.5, -.5), (-.5, .5))]
    best = min(solutions, key=lambda s: s.cost)
    residual, coef, profiles = evaluate(best.x)
    steady = fit(y, evaluate([0, 0, 2.77])[2].sum(1))
    return dict(fixed_position_steady=steady, variable_r2=1 - residual @ residual / (v @ v),
                variable_rms_njy=np.sqrt(np.mean(residual**2)), shift_native_xy=best.x[:2],
                wavelength_microns=best.x[2], variable_coefficients=coef,
                best_variable_model_njy=(profiles @ coef).reshape(9, 9))


def model(rd, site, frames, rates, photmjsr, mosaic_wcs, header, cut, origin):
    assert header['KERNEL'] == 'square' and header['PIXFRAC'] == header['DRIZPIXF']
    assert header['BUNIT'] == '10.0*nanoJansky' and len(frames) == 2
    sky_xy = mosaic_wcs.all_world2pix([rd], 0)[0]
    offset = np.mgrid[-4:5, -4:5][::-1].reshape(2, -1).T
    output = offset + np.rint(sky_xy).astype(int)
    index = output - origin
    assert (index >= 0).all() and (index < cut.shape[0]).all()
    y = cut[index[:, 1], index[:, 0]].astype(float) * 10
    sky = np.median(y[np.hypot(*offset.T) >= 3])
    flux = y - sky
    variance = np.sum((y - y.mean())**2)
    weight_map = {v: header['WHT' + k[3:]] for k, v in header.items() if k.startswith('FLT0')}
    blocks, pixels, delta = [], [], []
    for name, w in frames:
        mat, pix, d = matrix(w, mosaic_wcs, rd, output, header['PIXFRAC'])
        blocks.append(weight_map[name] * mat)
        pixels.append(pix)
        delta.append(d)
    hits = [(i, int(j)) for i, p in enumerate(pixels) for j in np.flatnonzero((p == site).all(1))]
    (frame_index, pixel_index), = hits
    name, w = frames[frame_index]
    center = mosaic_wcs.all_world2pix(w.all_pix2world([site], 0), 0)[0]
    # Proxy surface brightness: row-relative raw DN/s times the later CAL
    # PHOTMJSR, integrated over one output pixel. No source flux adjustment.
    area = abs(np.linalg.det(mosaic_wcs.pixel_scale_matrix)) * (np.pi / 180)**2
    amplitude = rates[name] * photmjsr[name] * 1e15 * area
    denominator = sum(block.sum(axis=1) for block in blocks)
    assert np.all(denominator > 0)
    normalized = [block / denominator[:, None] for block in blocks]
    impulse = normalized[frame_index][:, pixel_index]
    predicted = impulse * amplitude
    support = impulse > 0
    top = np.argsort(y)[-support.sum():]
    shifted = {}
    for j, pt in enumerate(pixels[frame_index]):
        if np.max(abs(pt - site)) == 1:
            shifted[','.join(map(str, pt - site))] = fit(y, normalized[frame_index][:, j])['r2']
    strata = {}
    for scale in (.5, 1., 2.):
        ratio = scale * impulse / (1 + (scale - 1) * blocks[frame_index].sum(1) / denominator)
        strata[str(scale)] = fit(y, ratio)['r2']
    alt = optical(y, normalized, delta)
    return dict(exposure=name, mosaic_site_xy=center, catalog_xy=sky_xy,
                header_weights={name: weight_map[name] for name, _ in frames},
                sky_njy_per_pixel=sky, raw_rate_dn_s=rates[name], cal_photmjsr=photmjsr[name],
                support_size=support.sum(), top_pixels_in_support=support[top].sum(),
                observed_on_support_njy=flux[support].sum(), predicted_njy=predicted.sum(),
                fixed_detector_r2=1 - np.sum((flux - predicted)**2) / variance,
                fixed_detector_rms_njy=np.sqrt(np.mean((flux - predicted)**2)),
                detector_shape_only=fit(y, impulse), one_native_pixel_shift_fitted_r2=shifted,
                relative_frame_weight_fitted_r2=strata, optical=alt,
                observed_njy=flux.reshape(9, 9), predicted_njy_grid=predicted.reshape(9, 9))
