"""Profile likelihoods, not spectroscopic redshifts or calibrated posterior probabilities."""
from collections import Counter
import numpy as np
from scipy.optimize import brentq, nnls
from archive import IDS, SAMPLE, PAIR, BANDS
from measure import save


class Grid:
    def __init__(self, model):
        self.z = model['grid']
        self.cube = model['templates'].transpose(0, 2, 1)
        self.names = list(model['names'])
        self.bands = [self.names.index(b) for b in BANDS]
        self.model = model

    def inputs(self, k):
        m = self.model
        # EAZY sets the released mask after forming variance from signed input errors.
        return (m['fnu'][k].astype(float), abs(m['efnu_orig'][k].astype(float)),
                m['ok_data'][k].copy(), m['zp'])

    def curve(self, f, e, ok, zp):
        assert ok.sum() >= 5 and (e[ok] > 0).all()
        rms = np.hypot(e[ok], .05*np.maximum(f[ok], 0))*zp[ok]
        y = f[ok]*zp[ok]/rms
        a = self.cube[:, ok, :]/rms[None, :, None]
        norm = np.linalg.norm(a, axis=1)
        norm[norm == 0] = 1
        a /= norm[:, None, :]
        return np.array([nnls(mat, y, maxiter=500)[1]**2 for mat in a])

    def score(self, chi):
        k = int(chi.argmin())
        z = self.z[k] if k else -1.  # EAZY first-bin sentinel
        if 0 < k < len(chi)-1:
            left, right = self.z[k-1]-z, self.z[k+1]-z
            u, v = (chi[k-1]-chi[k])/left, (chi[k+1]-chi[k])/right
            b = (v-u)/(right-left)
            if b > 0:
                z -= (u-left*b)/(2*b)
        high = self.z > 14
        return dict(z=z, chi_grid=chi[k], delta=chi[high].min()-chi[~high].min())

    def reproduce(self):
        out = []
        for k, i in enumerate(IDS):
            chi = self.curve(*self.inputs(k))
            published = self.model['chi2_fit'][k]
            result = self.score(chi)
            assert chi.argmin() == published.argmin(), i
            out.append(dict(id=i, z_release=self.model['released'][k], z_replayed=result['z'],
                            z_difference=abs(result['z']-self.model['released'][k]),
                            max_scaled_error=np.max(abs(chi-published)/np.maximum(1, published))))
        save('baseline.csv', out)
        error = max(r['max_scaled_error'] for r in out)
        assert error < 1e-5 and max(r['z_difference'] for r in out) < .01
        return dict(matched_grid_minima=len(out), max_scaled_error=error)

    def classify(self, values):
        out = []
        for i, row in SAMPLE.items():
            k = np.searchsorted(IDS, i)
            if not (self.model['released'][k] > 14 and self.model['released_chi2'][k] >= 0):
                continue
            for role, target in [('flag', i), ('comparison', int(row['control_id']))]:
                f, e, ok, _ = self.inputs(np.searchsorted(IDS, target))
                ok[self.bands] = False
                other = np.max(f[ok]/e[ok])
                sn = [v/s for b in BANDS for v, s in [values[target, b]] if s is not None]
                if len(sn) < 3:
                    label = 'incomplete'
                elif max(sn) >= 5 or sum(x >= 3 for x in sn) >= 2:
                    label = 'red support'
                elif max(sn) < 3 and other < 5:
                    label = 'no repeat detection'
                elif other >= 5:
                    label = 'other band detected'
                else:
                    label = 'marginal'
                out.append(dict(flagged_id=i, id=target, role=role, result=label, other_max=other))
        save('comparison.csv', out)
        return {role: dict(Counter(r['result'] for r in out if r['role'] == role))
                for role in ('flag', 'comparison')}

    def interventions(self, phot, losses, raw, arrays):
        i = PAIR[1]
        k = np.searchsorted(IDS, i)
        f, e, ok, zp = self.inputs(k)
        j = self.bands[0]
        assert ok[j] and int(ok.sum()) == 17
        gain = f[j]/self.model['f277w'][k]  # archive total in microJy per aperture nJy
        def trial(remove):
            adjusted = f.copy()
            adjusted[j] -= remove*gain
            return self.score(self.curve(adjusted, e, ok, zp))
        first = SAMPLE[i]['first_frame']
        cal = arrays[first.replace('_uncal.', '_cal.')]
        conversion = float(cal['photmjsr'])*float(cal['area'])*1e15/2
        def estimate(entry):
            return min(entry['first'], entry['last'])*conversion
        scenarios = {'unchanged': 0., 'other_position': losses[PAIR[0]], 'measured': losses[i]}
        for r in raw:
            if r['position'] == 'pixel':
                if r['file'] == first:
                    scenarios['raw_rate'] = estimate(r)
                elif r['file'].startswith('jw04442'):
                    scenarios['dark_rate'] = estimate(r)
        tests = {tag: dict(subtract_nJy=amount, **trial(amount)) for tag, amount in scenarios.items()}
        root = brentq(lambda a: trial(a)['delta'], 0, losses[i])
        sweep = [dict(remove_nJy=x, **trial(x)) for x in np.linspace(0, self.model['f277w'][k], 83)]
        save('sweep.csv', sweep)
        for mode in ['clean', 'unit_scale', 'original_errors', 'omit']:
            flux, err, use, scale = self.inputs(k)
            for col, b in zip(self.bands, BANDS):
                if mode == 'omit':
                    use[col] = False
                    continue
                value, uncertainty = phot[i, b]
                factor = .001 if mode == 'unit_scale' else f[col]/self.model[b][k]
                assert factor > 0
                flux[col] = value*factor
                if mode != 'original_errors':
                    err[col] = uncertainty*factor
            tests[mode] = self.score(self.curve(flux, err, use, scale))
        return dict(crossing_nJy=root, visits=tests)

    def other_visits(self, observations):
        results, table = {}, []
        for name, record in observations.items():
            assert len(record) == 9
            f, e = np.zeros(40), np.zeros(40)
            for b, (value, sigma) in record.items():
                col = self.names.index(b)
                f[col], e[col] = value, sigma
                table.append(dict(visit=name, band=b, flux_nJy=value, error_nJy=sigma))
            for mode in ['all', 'double_errors', 'no_medium', *record]:
                use = e > 0
                if mode == 'no_medium':
                    use &= np.array([not b.endswith('m') for b in self.names])
                elif mode in record:
                    use[self.names.index(mode)] = False
                # No DAWN-specific zeropoint factors for the other survey.
                chi = self.curve(f, 2*e if mode == 'double_errors' else e, use, np.ones_like(e))
                results.setdefault(name, {})[mode] = self.score(chi)
        save('visits.csv', table)
        return results
