"""Small crops from public files. Never extract paths or run code from an archive."""
import csv
import gzip
import hashlib
import io
import json
import os
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('JWST_CACHE', '.cache'))
OUT = Path('output')
G = 'gds-grizli-v7.2'
MAST = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
BANDS = ('f277w', 'f356w', 'f444w')
PAIR = (37611, 37617)
PINS = json.loads((ROOT / 'inputs.json').read_text())
with (ROOT / 'sample.csv').open(newline='') as stream:
    SAMPLE = {int(r['dja_id']): r for r in csv.DictReader(stream)}
PROGRAM = {int(r[key]): int(r['program']) for r in SAMPLE.values()
           for key in ('dja_id', 'control_id') if r[key]}
IDS = np.array(sorted(PROGRAM))
assert len(IDS) == 615 and len(SAMPLE) == 312


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(url, sha256, start=None, size=None):
    headers = {'Accept-Encoding': 'identity'}
    if start is not None:
        span = f'{start}-{start+size-1}'
        headers['Range'] = 'bytes=' + span
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        if start is not None:
            assert response.status == 206 and response.headers['Content-Range'].startswith('bytes ' + span + '/')
        raw = response.read() if size is None else response.read(size + 1)
    if digest(raw) != sha256:
        raise ValueError(f'Published bytes changed: {url} starting at {start}. Check archive version.')
    return raw


def cached(tag, build):
    """Keep reduced arrays, never the gigabyte-scale archive. Refuse corrupt caches."""
    path = CACHE / (tag + '.npz')
    checksum = path.with_suffix('.sha256')
    if not checksum.exists():
        print('Acquiring', tag, flush=True)
        arrays = build()
        np.savez_compressed(path, **arrays)
        checksum.write_text(digest(path.read_bytes()))
        return arrays
    assert digest(path.read_bytes()) == checksum.read_text()
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def catalog():
    data = fits.getdata(io.BytesIO(download(**PINS['public'][G + '-ir.cat.fits'])))
    assert np.array_equal(data['NUMBER'][IDS-1], IDS)
    rd = np.column_stack([data[key][IDS-1] for key in ('RA', 'DEC')])
    result = {'ids': IDS, 'rd': rd}
    for version in ['0063', '0076']:
        raw = download(**PINS['public'][f'jwst_nircam_mask_{version}.fits'])
        result['dq' + version] = fits.getdata(io.BytesIO(raw), 'DQ')
    for b in BANDS:
        result[b] = np.array(download(**PINS['public'][f'{G}-{b}-clear_wcs.csv']).decode())
    return result


def historical_mask():
    """A flagged address at the matching Grizli revision is NOT proof of applied weights."""
    raw = download(
        'https://raw.githubusercontent.com/gbrammer/grizli/1f14ac1a9c1702400f42ea5555c7dad277d31437/'
        'grizli/data/nrc_badpix_231206_NRCALONG.fits.gz',
        'e52c35dab33401c1a752c16eee8d865a43b924d20e8984718e79db387e57944c')
    mask = fits.getdata(io.BytesIO(gzip.decompress(raw)), 0)
    assert mask.shape == (2048, 2048)
    return dict(value=int(mask[808, 1668]))


def transforms(cat):
    frames = {}
    for band in BANDS:
        for row in csv.DictReader(io.StringIO(str(cat[band]))):
            name = row['file'].replace('_rate.', '_cal.')
            if name not in PINS['cal']:
                continue
            keys = 'crval1 crval2 crpix1 crpix2 cd1_1 cd2_2 cd1_2 cd2_1 ctype1 ctype2'.split()
            keys.extend(k for k in row if k.startswith(('a_', 'b_')))
            w = WCS({k.upper(): row[k] if k.startswith('ctype') else
                     int(row[k]) if k.endswith('order') else float(row[k]) for k in keys})
            frames[name] = (band, w)
    assert frames.keys() == PINS['cal'].keys()
    return frames


def calibrated(name, band, wcs, rd):
    idx = np.array([k for k, i in enumerate(IDS) if PROGRAM[i] == int(name[2:7])])
    xy = wcs.all_world2pix(rd[idx], 1, tolerance=1e-6, quiet=True)
    centers = np.rint(xy)
    ok = (centers.min(1) > 30) & (centers.max(1) <= 2018)
    centers = centers[ok].astype(int) - 1
    v, u = np.mgrid[-30:31, -30:31]
    ix = (centers[:, 1, None, None] + v, centers[:, 0, None, None] + u)
    hdr, sci, dq = PINS['cal'][name]
    f = io.BytesIO(download(MAST + name, **hdr))
    p, h = fits.Header.fromfile(f), fits.Header.fromfile(f)
    assert p['FILENAME'] == name and p['DETECTOR'] == 'NRCALONG' and p['FILTER'].lower() == band
    assert p['R_MASK'].endswith('_0076.fits') and h['BUNIT'] == 'MJy/sr' and f.tell() == sci['start']
    # DQ extension is signed big-endian int32 with the FITS unsigned convention, BZERO=2^31.
    def crop(spec, dtype):
        return np.frombuffer(download(MAST + name, **spec), dtype).reshape(2048, 2048)[ix]
    return dict(ids=IDS[idx[ok]], xy=xy[ok], sci=crop(sci, '>f4').astype('f4'),
                dq=crop(dq, '>i4').astype('u4') ^ np.uint32(2147483648),
                seconds=p['EFFEXPTM'], area=h['PIXAR_SR'], photmjsr=h['PHOTMJSR'])


def ramps(name, transforms, rd):
    hdr, *planes = PINS['raw'][name]
    f = io.BytesIO(download(MAST + name, **hdr))
    p, h = fits.Header.fromfile(f), fits.Header.fromfile(f)
    assert p['DETECTOR'] == 'NRCALONG' and p['FILENAME'] == name and h['BZERO'] == 32768
    assert h['NAXIS1'] == h['NAXIS2'] == 2048 and h['BITPIX'] == 16
    groups = [(q['start'] - f.tell()) // (2048 * 2048 * 2) for q in planes]
    assert groups == ([0, 74, 149] if p['EXP_TYPE'] == 'NRC_DARK' else [0, p['NGROUPS']//2, p['NGROUPS']-1])
    centers = [[1669., 809.]]
    if p['EXP_TYPE'] != 'NRC_DARK':
        wcs = transforms[name.replace('_uncal.', '_cal.')][1]
        centers.extend(wcs.all_world2pix(rd[np.searchsorted(IDS, PAIR)], 1, tolerance=1e-6))
    xy = np.rint(centers).astype(int) - 1
    dy, dx = np.mgrid[-4:5, -4:5]
    sel = xy[:, 1, None, None]+dy, xy[:, 0, None, None]+dx
    # Constant BZERO cancels when differing groups. First integration only.
    windows = [np.frombuffer(download(MAST + name, **q), '>i2').reshape(2048, 2048)[sel] for q in planes]
    return dict(xy=np.asarray(centers), groups=groups, tgroup=p['TGROUP'],
                reads=np.stack(windows), utc=np.array(p['DATE-BEG']))


class HashStream:
    def __init__(self, response):
        self.response = response
        self.hash = hashlib.sha256()

    def read(self, n):
        data = self.response.read(n)
        self.hash.update(data)
        return data


def photoz():
    spec = PINS['public'][G + '-fix.photoz.tar.gz']
    out = {'ids': IDS}
    ix = IDS - 1
    with urllib.request.urlopen(spec['url'], timeout=150) as response:
        reader = HashStream(response)
        with tarfile.open(fileobj=reader, mode='r|gz', bufsize=524288) as archive:
            for item in archive:
                if item.name == G + '-fix.eazypy.h5':
                    with h5py.File(io.BytesIO(archive.extractfile(item).read()), 'r') as f:
                        attr = f['fit'].attrs
                        assert np.array_equal(f['cat/id'][:][ix], IDS)
                        assert attr['TEMP_ERR_A2'] == 0 and np.isclose(attr['SYS_ERR'], .05)
                        assert abs(f['cat'].attrs['ASEC_1']-.5) < .0001
                        out['names'] = np.array([s.decode().replace('_tot_1', '') for s in f['cat/flux_columns'][:]])
                        out['grid'] = np.expm1(np.arange(np.log1p(attr['Z_MIN']), np.log1p(attr['Z_MAX']), attr['Z_STEP']))
                        out['templates'] = f['fit/tempfilt'][:] * f['fit/tempfilt_scale'][:][None, :, None]
                        for key in ['cat/fnu', 'cat/efnu_orig', 'cat/ok_data', 'fit/chi2_fit', 'fit/zbest']:
                            out[key.split('/')[1]] = f[key][:][ix]
                        out['zp'] = f['cat/zp'][:] * f['cat/ext_redden'][:]
                elif item.name == G + '-fix.eazypy.zout.fits':
                    data = fits.getdata(io.BytesIO(archive.extractfile(item).read()))
                    assert np.array_equal(data['id'][ix], IDS)
                    out['released'] = data['z_phot'][ix]
                    out['released_chi2'] = data['z_phot_chi2'][ix]
                elif item.name == G + '-fix_phot_apcorr.fits':
                    f = archive.extractfile(item)
                    fits.Header.fromfile(f)
                    h = fits.Header.fromfile(f)
                    cols = [fits.Column(name=h[f'TTYPE{i}'], format=h[f'TFORM{i}']) for i in range(1, h['TFIELDS']+1)]
                    dtype = fits.ColDefs(cols).dtype.newbyteorder('>')
                    assert dtype.itemsize == h['NAXIS1']
                    parts = []
                    for j in range(0, h['NAXIS2'], 1024):
                        block = f.read(min(1024, h['NAXIS2']-j) * dtype.itemsize)
                        sel = ix[(ix >= j) & (ix < j+1024)] - j
                        if len(sel):
                            parts.append(np.frombuffer(block, dtype=dtype)[sel])
                    a = np.concatenate(parts)
                    assert np.array_equal(a['number'], IDS)
                    for band in BANDS:
                        out[band] = a[band + '_flux_aper_1'] * 1000
        while reader.read(1048576):
            pass
        assert reader.hash.hexdigest() == spec['sha256']
    assert np.allclose(out['released'], out['zbest']) and out['templates'].shape == (294, 15, 40)
    return out


def mosaic():
    spec = PINS['images']
    crops = {}
    start = min(r['offset'] for r in spec['rows'])
    with urllib.request.urlopen(spec['url'], timeout=120) as response, gzip.GzipFile(fileobj=response) as f:
        h = fits.Header.fromfile(f)
        assert np.isclose(h['PHOTFNU'] * 1e9, 10.)
        f.seek(start)
        strip = f.read(49 * 57344)
        for r in spec['rows']:
            name = str(r['id'])
            off = r['offset'] - start
            raw = b''.join(strip[off+j*r['stride']:off+j*r['stride']+4*r['n']] for j in range(r['n']))
            assert digest(raw) == r['sha256']
            crops[name] = np.frombuffer(raw, '>f4').reshape(r['n'], r['n'])
        crops['header'] = np.array(h.tostring())
    return crops


def acquire():
    if not __debug__:
        raise RuntimeError('Run without -O; verification requires assertions.')
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    cat = cached('catalog', catalog)
    cat['build_mask'] = int(cached('historical-mask', historical_mask)['value'])
    assert np.array_equal(cat['ids'], IDS)
    frames = transforms(cat)
    def frame(name):
        if name in frames:
            return cached(name, lambda: calibrated(name, *frames[name], cat['rd']))
        return cached(name, lambda: ramps(name, frames, cat['rd']))
    with ThreadPoolExecutor(3) as pool:
        tasks = {n: pool.submit(frame, n) for n in [*frames, *PINS['raw']]}
        model = cached('eazy-release', photoz)
        image = cached('mosaic', mosaic)
        arrays = {n: task.result() for n, task in tasks.items()}
    assert np.array_equal(model['ids'], IDS)
    return cat, frames, arrays, model, image
