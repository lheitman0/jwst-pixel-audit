"""Held-out JADES PID 1180 photometry at two fixed DAWN gds-grizli-v7.2 positions.

Source: JADES team, GOODS-S DR5 v5.0, https://doi.org/10.17909/8tdj-8n28
(CC BY 4.0). Read only small ranges of the public UCSC submosaics and catalog.
Long-wave products are module B; the short-wave products say MULTIPLE, not B.
These are drizzled visit groups, not individual exposures. The DR5 catalog can
share their pixels and supplies a photometric comparison, not a spectrum.

Run `python visits.py` to populate $JWST_CACHE/visits (default .cache/visits),
then `python visits.py --offline` to replay with no network. visits.json pins
SHA-256 of the concatenated FITS slices in retrieval order, not whole files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from email.parser import BytesHeaderParser
from functools import lru_cache
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import ssl
import tempfile

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS


_HOST = "slate.ucsc.edu"
_ROOT = "/~brant/jades-dr5/GOODS-S/hlsp/"
_LEAF_SHA256 = "259184846aeaf4728110e0776f68fd30a862388cc2a7c3c65e7cbefadf2c024a"
_SHA = json.loads(Path(__file__).with_suffix(".json").read_text())
_POSITIONS = {  # ICRS degrees, DAWN row IDs, not positions fitted on these images
    37617: (53.09923244914819, -27.803233253003377),
    37611: (53.098903172062364, -27.80323888371644),
}
_HALF = 52  # 105 x 105 pixels around each nearest pixel


class _Mirror(http.client.HTTPSConnection):
    """Pin the exact DER leaf before any GET, including on reconnect.

    The release mirror's certificate is expired. This authenticates the pinned
    certificate instead of using CA validation; a replacement fails closed.
    """

    def __init__(self):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        super().__init__(_HOST, timeout=30, context=context)

    def connect(self):
        super().connect()
        if hashlib.sha256(self.sock.getpeercert(binary_form=True)).hexdigest() != _LEAF_SHA256:
            self.close()
            raise ssl.SSLError("UCSC leaf certificate changed; review the release mirror")


def _get(connection, path, spans):
    """Bound each GET to at most 15 (byte offset, length) ranges; verify each part."""
    blocks = []
    for start in range(0, len(spans), 15):
        batch = spans[start:start + 15]
        ranges = [f"{a}-{a + n - 1}" for a, n in batch]
        connection.request("GET", path, headers={"Range": "bytes=" + ",".join(ranges)})
        with connection.getresponse() as response:
            bound = sum(n for _, n in batch) + 4096  # allow multipart framing only
            if response.status != 206 or not 0 < int(response.headers.get("Content-Length", 0)) <= bound:
                raise OSError(f"Expected bounded HTTP 206 for {path}, got {response.status}")
            data = response.read()
            if len(batch) == 1:
                parts = [(response.headers, data)]
            else:
                boundary = response.headers.get_boundary()
                if not boundary:
                    raise OSError(f"Missing byte-range boundary: {path}")
                parts = []
                for part in data.split(b"--" + boundary.encode())[1:-1]:
                    head, body = part.split(b"\r\n\r\n", 1)
                    headers = BytesHeaderParser().parsebytes(head.lstrip(b"\r\n"))
                    parts.append((headers, body.removesuffix(b"\r\n")))
            for (headers, block), span, (_, n) in zip(parts, ranges, batch, strict=True):
                if len(block) != n or not headers.get("Content-Range", "").startswith(f"bytes {span}/"):
                    raise OSError(f"Unexpected byte range for {path}: wanted {span}")
                blocks.append(block)
    return b"".join(blocks)


@contextmanager
def _product(relative, digest, offline):
    """Supply a range reader, caching a product only once all slices verify."""
    directory = Path(os.environ.get("JWST_CACHE", ".cache")) / "visits"
    cache = directory / (Path(relative).name + ".bin")

    def verify(data):
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {cache.name}")

    if cache.is_file():
        data = cache.read_bytes()
        verify(data)
        stream = io.BytesIO(data)
        yield lambda spans: stream.read(sum(n for _, n in spans))
        return
    if offline:
        raise FileNotFoundError(f"Not cached for offline use: {cache}")

    chunks = []
    with closing(_Mirror()) as connection:
        def read(spans):
            data = _get(connection, _ROOT + relative, spans)
            chunks.append(data)
            return data

        yield read
    data = b"".join(chunks)
    verify(data)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / cache.name
        partial.write_bytes(data)
        partial.replace(cache)


def _image(visit_key, band, source, offline):
    """Decode a common SCI/WHT rectangle for both sources and both central NIM values."""
    index = tuple(_POSITIONS).index(source)
    digest = _SHA["images"][visit_key][band]
    long_wave = int(band[1:4]) > 240
    label = band + ("b" if long_wave else "")
    name = f"images/submosaics/hlsp_jades_jwst_nircam_{visit_key}_{label}_v5.0_drz.fits"
    with _product(name, digest, offline) as read:
        # These DR5 files have six FITS blocks through SCI's header, then two
        # per extension. WHT is not in the same HDU in the two visit groups.
        fp = io.BytesIO(read([(0, 6 * 2880)]))
        primary = fits.Header.fromfile(fp)
        sci = fits.Header.fromfile(fp)
        expected = {"PROGRAM": "01180", "FILTER": band.upper(), "HLSPTARG": "GOODS-S",
                    "MODULE": "B" if long_wave else "MULTIPLE", "INSTRUME": "NIRCAM"}
        if any(primary[k] != v for k, v in expected.items()) or sci["BUNIT"] != "MJy/sr":
            raise ValueError(f"Unexpected image metadata: {name}")
        offsets = {"SCI": fp.tell()}
        step = sci.data_size_padded + 2 * 2880
        headers = [(fp.tell() + i * step - 2 * 2880, 2 * 2880) for i in range(1, 5)]
        planes = io.BytesIO(read(headers))
        for start, size in headers:
            h = fits.Header.fromfile(planes)
            if h["BITPIX"] != -32 or h["NAXIS1"] != sci["NAXIS1"] or h["NAXIS2"] != sci["NAXIS2"]:
                raise ValueError(f"Unexpected plane layout: {name}")
            offsets[h["EXTNAME"]] = start + size

        wcs = WCS(sci)
        pixel = sci["CDELT2"]
        if not np.allclose(wcs.pixel_scale_matrix, np.diag([-pixel, pixel]), rtol=0, atol=1e-12):
            raise ValueError(f"Expected a north-up east-left grid: {name}")
        xy = wcs.all_world2pix(list(_POSITIONS.values()), 0)
        centers = np.rint(xy).astype(int)
        x0, y0 = centers.min(axis=0) - _HALF
        width, height = np.ptp(centers, axis=0) + 2 * _HALF + 1
        nx = sci["NAXIS1"]
        spans = [(offsets[plane] + 4 * (y * nx + x0), 4 * width)
                 for plane in ("SCI", "WHT") for y in range(y0, y0 + height)]
        spans.extend((offsets["NIM"] + 4 * (y * nx + x), 4) for x, y in centers)
        raw = read(spans)

    values = np.frombuffer(raw, dtype=">f4")
    nim = values[-len(centers):]
    if not nim[index] >= 2:
        raise ValueError(f"Insufficient exposure coverage for {source}: {name}")
    images = values[:-len(centers)].reshape(2, height, width)
    x, y = centers[index] - [x0, y0] - _HALF
    side = 2 * _HALF + 1
    image, weight = images[:, y:y + side, x:x + side]
    cx, cy = xy[index] - centers[index] + _HALF
    return image, weight, float(cx), float(cy), pixel * 3600, sci["PIXAR_SR"] * 1e15


def stamp(visit_key, id, *, offline=False):
    """Return F335M (SCI in MJy/sr, cx, cy, arcsec/pixel) for DAWN 37617 or 37611.

    The 105 x 105 array is the unresampled DR5 cutout, not sky-subtracted here.
    Zero-based x increases west, y (array row) north; display with origin='lower'.
    """
    image, _, cx, cy, pixel, _ = _image(visit_key, "f335m", id, offline)
    return image, cx, cy, pixel


@lru_cache(maxsize=2)
def _apertures(cx, cy, pixel):
    """Translate the same subpixel aperture and annulus to 36 surrounding sites."""
    y, x = np.indices((2 * _HALF + 1,) * 2)
    r = np.hypot(x - cx, y - cy) * pixel
    shifts = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if i*i + j*j > 4]
    dx, dy = round(0.3 / pixel) * np.array([(0, 0)] + shifts).T

    def translated(mask):
        row, col = np.nonzero(mask)
        return row + dy[:, None], col + dx[:, None]

    disk = r < 0.125 + pixel
    sy, sx = np.mgrid[-4:5, -4:5].reshape(2, -1) / 9
    distance2 = (x[disk, None] - cx + sx)**2 + (y[disk, None] - cy + sy)**2
    fractions = np.mean(distance2 < (0.125 / pixel)**2, axis=1)
    return translated(r <= 0.62), translated((r > 0.37) & (r < 0.58)), translated(disk), fractions


def _flux(visit, band, source, offline):
    image, weight, cx, cy, pixel, factor = _image(visit, band, source, offline)
    valid, sky, disk, fractions = _apertures(_HALF + round(cx - _HALF, 7),
                                             _HALF + round(cy - _HALF, 7), pixel)
    good = np.isfinite(image) & np.isfinite(weight) & (weight > 0)
    if not good[valid].all():
        raise ValueError(f"Incomplete aperture or controls: {source} {visit} {band}")
    background = np.median(image[sky], axis=1)
    flux = ((image[disk] - background[:, None]) @ fractions) * factor
    offsets = flux[1:]
    sigma = 1.4826 * np.median(np.abs(offsets - np.median(offsets)))
    return float(flux[0]), float(sigma)


def measure(id=37617, *, offline=False):
    """Return {visit: {lowercase_filter: (aperture_nJy, local_sigma_nJy)}}.

    Use a 0.125 arcsec radius, 9 x 9 subpixel integration and a local median
    sky annulus from 0.37 to 0.58 arcsec. No recentering, aperture correction
    or subtraction of the control median from the reported aperture flux.
    Sigma is 1.4826 x MAD of the 36 translated sky-subtracted apertures; WHT
    is a coverage check only. The controls overlap in their sky annuli and
    may include real neighbors. This is not a calibrated Gaussian likelihood.
    """
    result = {visit: {} for visit in _SHA["images"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {(v, b): pool.submit(_flux, v, b, id, offline)
                for v, bands in _SHA["images"].items() for b in bands}
        for (v, b), job in jobs.items():
            result[v][b] = job.result()
    return result


def catalog(*, offline=False):
    """Read JADES DR5 ID 320129 and its separations, not a catalog-wide search.

    The zero-based v5.0 row is a range index only. Verify its ID separately
    in SIZE, PHOTOZ and PHOTOZ_KRON, and decode fields from each FITS header.
    """
    # Extension start, header length, row width (bytes) in the v5.0 catalog.
    layout = {"SIZE": (259367040, 8640, 140), "PHOTOZ": (5824097280, 11520, 576),
              "PHOTOZ_KRON": (5999425920, 11520, 576)}
    spans = []
    for start, size, width in layout.values():
        spans.extend([(start, size), (start + size + 102803 * width, width)])
    name = "catalogs/hlsp_jades_jwst_nircam_goods-s_photometry_v5.0_catalog.fits"
    with _product(name, _SHA["catalog"], offline) as read:
        data = io.BytesIO(read(spans))
    result = {}
    for ext, (_, size, width) in layout.items():
        header = fits.Header.fromstring(data.read(size))
        cols = [fits.Column(name=header[f"TTYPE{i}"], format=header[f"TFORM{i}"])
                for i in range(1, header["TFIELDS"] + 1)]
        dtype = fits.ColDefs(cols).dtype.newbyteorder(">")
        if header["EXTNAME"] != ext or dtype.itemsize != width or header["NAXIS1"] != width:
            raise ValueError(f"Unexpected JADES table: {ext}")
        row = np.frombuffer(data.read(width), dtype=dtype)[0]
        if row["ID"] != 320129:
            raise ValueError(f"JADES ID mismatch in {ext}")
        result[ext] = {k: row[k].item() for k in dtype.names if row[k].ndim == 0}
    size = result["SIZE"]
    pos = SkyCoord(size["RA"], size["DEC"], unit="deg")
    result["separation_arcsec"] = {i: float(pos.separation(SkyCoord(*xy, unit="deg")).arcsec)
                                    for i, xy in _POSITIONS.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description="Reproduce JADES PID 1180 fixed-aperture photometry and the DR5 match.")
    parser.add_argument("--offline", action="store_true", help="Require previously cached slices; no network")
    args = parser.parse_args()
    print("DAWN   visit                   filter   flux_nJy  sigma_nJy")
    for visit, bands in measure(offline=args.offline).items():
        for band, (flux, noise) in bands.items():
            print(f"37617  {visit:23} {band:6} {flux:10.6f} {noise:10.6f}")
        flux, noise = _flux(visit, "f335m", 37611, args.offline)
        print(f"37611  {visit:23} f335m  {flux:10.6f} {noise:10.6f}")
    data = catalog(offline=args.offline)
    print(f"JADES DR5 {data['SIZE']['ID']} separation (arcsec):", data["separation_arcsec"])
    for ext in ("PHOTOZ", "PHOTOZ_KRON"):
        row = data[ext]
        print(ext, " ".join(f"{k}={row[k]:.8g}" for k in ("z_a", "z_peak", "z025", "z500", "z975", "nfilt", "z_spec")))
    print("z_spec=-9999 denotes no spectroscopic redshift in these rows.")


if __name__ == "__main__":
    main()
