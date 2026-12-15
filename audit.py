"""Run with Python 3.14 and the dependencies in requirements.txt. See README.md."""
import datetime as dt
import json

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from archive import acquire, IDS, OUT, PAIR, SAMPLE
from fit import Grid
from measure import photometry, raw, twins


def run():
    cat, frames, arrays, model, image = acquire()
    records = raw(cat, arrays)
    grid = Grid(model)
    flux, masked = photometry(cat, frames, arrays, model)
    losses, pair_stats = twins(flux, model)
    header = fits.Header.fromstring(str(image['header']))
    assert '1f14ac1' in header['GRIZLIV'] and cat['build_mask'] != 0
    coord = cat['rd'][np.searchsorted(IDS, PAIR)]
    dates = [dt.datetime.fromisoformat(str(arrays[SAMPLE[i]['first_frame']]['utc'])) for i in PAIR]
    pair = {}
    for i in PAIR:
        f, e = flux[i, 'f277w']
        k = np.searchsorted(IDS, i)
        pos = next(r for r in records if r['file'] == SAMPLE[i]['first_frame'] and r['position'] == i)
        assert abs(pos['x']-1669) <= .5 and abs(pos['y']-809) <= .5
        pair[str(i)] = dict(ra=cat['rd'][k, 0], dec=cat['rd'][k, 1], released_z=model['released'][k],
                            released_nJy=model['f277w'][k], clean_nJy=f, scatter_nJy=e, loss_nJy=losses[i])
    p = SkyCoord(*coord.T, unit='deg')
    stats = dict(pair=pair, elapsed_seconds=abs((dates[1]-dates[0]).total_seconds()),
                 separation_arcsec=p[0].separation(p[1]).arcsec,
                 mask_DQ={s: int(cat['dq'+s][808, 1668]) for s in ['0063', '0076']},
                 mosaic_grizli=header['GRIZLIV'], historical_mask=cat['build_mask'],
                 pair_statistics=pair_stats, sample=grid.classify(flux),
                 validation=grid.reproduce(), intervention=grid.interventions(flux, losses, records, arrays))
    assert sum(stats['sample']['flag'].values()) == sum(stats['sample']['comparison'].values()) == 158
    return stats, (image, cat, masked, flux, model), grid


def main():
    stats, panels, grid = run()
    import visits
    from figure import render
    measurements = visits.measure()
    assert len(measurements) == 2
    stats['held_out'] = grid.other_visits(measurements)
    comparison = visits.measure(PAIR[0])
    stats['comparison_apertures'] = comparison
    stats['jades'] = visits.catalog()
    assert stats['jades']['separation_arcsec'][PAIR[1]] < .02
    assert all(stats['held_out'][key]['all']['delta'] > 0 for key in measurements)
    render(*panels, list(measurements))
    text = json.dumps(stats, default=lambda x: x.item(), allow_nan=False, indent=2)
    (OUT/'audit.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
