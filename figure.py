"""Real images; display smoothing and contrast stretching are not used for photometry."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from archive import IDS, PAIR, PINS, OUT
from measure import HALF, STEP
import visits


def stamp(image, cx, cy, pixel, field=.9, n=210, smooth=.03):
    # Inputs have north in the direction of increasing row, east to the left.
    y, x = (np.indices((n, n))-(n-1)/2) * field/n
    assert min(cx, cy, image.shape[1]-1-cx, image.shape[0]-1-cy)*pixel > field/2 - field/(2*n)
    a = map_coordinates(image, [cy-y/pixel, cx+x/pixel], order=0)
    r = np.hypot(x, y)/field
    a = a - np.nanmedian(a[(r > .38) & (r < .49)])
    valid = np.isfinite(a)
    if smooth:
        width = smooth*n/field
        den = gaussian_filter(valid.astype(float), width)
        a = gaussian_filter(np.where(valid, a, 0.), width)/np.maximum(den, .0001)
        valid = den > .5
    v = np.clip(.135 + .79*np.arcsinh(a/.009)/np.arcsinh(.066/.009), 0, 1)
    rgb = (np.stack([v**1.1, v, v**.91], -1)*255)
    rgb[~valid] = [56, 60, 63]
    return Image.fromarray(rgb.astype(np.uint8))


def render(mosaic, cat, masked, flux, model, visit_keys):
    hdr = fits.Header.fromstring(str(mosaic['header']))
    wcs = WCS(hdr)
    scale = hdr['CD2_2']*3600
    area = (scale/206264.806)**2
    canvas = Image.new('RGB', (1250, 797), '#0b1724')
    pen = ImageDraw.Draw(canvas)
    def label(x, y, text, size, color='#f1f7fc', anchor='la'):
        font = ImageFont.load_default(size=size)
        box = pen.textbbox((x, y), text, font=font, anchor=anchor)
        assert 0 <= box[0] and box[2] < canvas.width and box[3] < canvas.height, text
        pen.text((x, y), text, fill=color, font=font, anchor=anchor)
    muted = '#acc4d8'
    label(38, 24, 'One detector pixel, two sky positions', 43)
    label(40, 84, 'JWST / GOODS-S     |     NRCALONG (1669, 809)     |     F277W exposures 18 minutes apart', 23, muted)
    columns = [356, 600, 844, 1088]
    for col, name, band in zip(columns, ['DAWN v7.2', 'Remeasured', 'Other visit A', 'Other visit B'],
                               ['F277W', 'F277W', 'F335M', 'F335M']):
        label(col, 146, name, 26, anchor='ma')
        label(col, 181, band, 21, muted, 'ma')
    for row, i in enumerate(PAIR):
        k = np.searchsorted(IDS, i)
        spec = next(q for q in PINS['images']['rows'] if q['id'] == i)
        cx, cy = wcs.all_world2pix(cat['rd'][[k]], 0)[0] - [spec['x0'], spec['y0']]
        dja = mosaic[str(i)] * hdr['PHOTFNU'] * 1e-6/area
        if i == 37617:
            stamp(dja, cx, cy, scale, field=1.8, n=512, smooth=0).save(OUT/'cutout.webp', quality=91)
        panels = [stamp(dja, cx, cy, scale), stamp(masked[i], HALF, HALF, STEP)]
        panels.extend(stamp(*visits.stamp(key, i)) for key in visit_keys)
        y = 226 + row*238
        pen.line((39, y-13, 1200, y-13), fill='#405468', width=1)
        label(40, y+20, f'DJA {i}', 31)
        label(40, y+65, f'Fit z = {model["released"][k]:.2f}', 23, muted)
        label(40, y+116, 'F277W (nJy)', 20, muted)
        f, e = flux[i, 'f277w']
        label(40, y+148, f'{model["f277w"][k]:.1f} to {f:.1f} +/- {e:.1f}', 21, '#89ebd3')
        for col, panel in zip(columns, panels):
            canvas.paste(panel, (col-105, y))
            for s in (-1, 1):
                pen.line((col, y+105+s*37, col, y+105+s*52), fill='#ffc782', width=2)
                pen.line((col+s*37, y+105, col+s*52, y+105), fill='#ffc782', width=2)
    label(40, 710, '0.90 arcsec squares. North up, east left. Identical stretch; Gaussian smoothing (sigma 0.03 arcsec) for display.', 20, muted)
    label(40, 749, 'F277W: 0.50 arcsec diameter. Other visits: JADES GTO 1180, module B. Crosshairs: fixed DAWN positions.', 20, muted)
    canvas.save(OUT/'pair.webp', quality=91, method=6)
