"""Run from the article directory with python -m unittest test_predictions."""
import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data import assign_maintenance_group
from src.model import (
    RoadEncoder,
    build_deterioration_model,
    forecast_anchored,
    predict_unseen_segments,
)


class CohortPredictionTests(unittest.TestCase):
    def setUp(self):
        # The first and last segments share a cohort across batch boundaries.
        self.df = pd.DataFrame({
            'tee_number': 12, 'kataasta': 2016, 'iriaasta': 2026,
            'soidutee_nr': 1, 'alguskm': [0., .1, .2, .3], 'loppkm': [.1, .2, .3, .4],
            'family': 'asphalt_concrete', 'age_at_survey': 10.,
            'regioon_nimi': ['Ida-Eesti', 'Lääne-Eesti', 'Ida-Eesti', 'Ida-Eesti'],
            'road_class': ['main', 'main', 'local', 'main'],
            'heavy_aadt': np.expm1([0., 2., 2., 4.]), 'frost': [0, 0, 0, 1],
            'iri': [2., 3., 4., 3.], 'iri_crit': 3., 'kal': 1000., 'pikkus': 100.,
            'share_sapa': 1., 'share_vaab': 0., 'share_ar': 0., 'repair_fresh_iri': 1.,
        })
        self.enc = RoadEncoder.fit(self.df)
        self.enc.heavy_mean = 1.
        self.enc.heavy_std = 1.
        self.draws = {
            'r0': np.zeros(2), 'iri0': np.ones((2, 5)), 'r_fam': np.zeros((2, 5)),
            'u_reg': np.tile([0., .3, 0., 0.], (2, 1)),
            'u_cls': np.tile([0., 0., -.2], (2, 1)),
            'b_heavy': np.full(2, .4), 'b_frost': np.full(2, .1),
            'b_size': np.zeros(2), 'rho': np.full(2, .5),
            'gamma': np.ones(2), 'sigma': np.full((2, 5), .2), 's_eta': np.full(2, .3),
        }

    def test_wave_uses_fitted_traffic_and_frost_without_readings(self):
        model = build_deterioration_model(self.df, self.enc)
        group = model['str_idx'].get_value()
        # Mean after clipping = (-1 + 2.5) / 2, not z(mean traffic).
        np.testing.assert_allclose(model['str_hz'].get_value()[group], [.75, 1, 1, .75])
        pred = predict_unseen_segments(self.df.drop(columns='iri'), self.enc, self.draws)
        median = (1 + np.exp([.3, .7, .2, .3])) * np.exp([0, 0, 0, .1])
        np.testing.assert_allclose(pred['pred_median'], median)
        np.testing.assert_allclose(pred['p_crit'], norm.sf(np.log(3 / median) / np.hypot(.2, .3)))

    def test_conditional_crossing_and_equality_at_cutoff(self):
        fc = forecast_anchored(self.df, self.enc, self.draws, batch_size=1, n_chains=2)
        var = 1 / (1 / .3**2 + 2 / .2**2)
        offset = var * (np.log(2 * 3) - 2 * np.log1p(np.exp(.3)) - .1) / .2**2
        median_delta = .5 * np.exp(.3 + offset)
        self.assertAlmostEqual(fc['iri_target_med'][0], 2 + median_delta)
        self.assertAlmostEqual(fc['iri_target_med'][3], 3 + median_delta * np.exp(.1))
        expected = [norm.sf(-np.log(median_delta) / np.sqrt(var)), 1, 1, 1]
        np.testing.assert_allclose(fc['p_crit_target'], expected)
        np.testing.assert_allclose(fc['p_crit_by_chain'], [expected, expected])
        # Reordering segments must not change the result, even if a cohort spans batches.
        rev = forecast_anchored(self.df.iloc[::-1], self.enc, self.draws, batch_size=3)
        for col in ['p_crit_target', 'iri_target_q10', 'iri_target_q90', 'exp_avoided_ruc_5yr']:
            np.testing.assert_allclose(fc[col], rev[col][::-1])

    def test_size_and_correlated_runs_match_dense_normal_update(self):
        # Three neighbours, a gap, and a second carriageway at the same address.
        df = self.df.iloc[[0] * 5].reset_index(drop=True).assign(
            soidutee_nr=[1, 1, 1, 1, 2], alguskm=[.2, 0, .1, .5, .3],
            loppkm=[.3, .1, .2, .6, .4], frost=[0, 1, 1, 0, 0], iri=[2., 4., 3., 1., 2.],
        )
        self.draws['b_size'][:] = -.2
        scale = np.exp(-.2 * np.log(5 / 10))
        base = (1 + np.exp(-.4)) * scale
        pred = predict_unseen_segments(df.drop(columns='iri'), self.enc, self.draws)
        np.testing.assert_allclose(pred['pred_median'], base * np.exp(.1 * df.frost))

        correlation = np.eye(5)
        correlation[:3, :3] = [[1, .25, .5], [.25, 1, .5], [.5, .5, 1]]
        weights = np.linalg.solve(.2**2 * correlation, np.ones(5))
        var = 1 / (1 / .3**2 + weights.sum())
        mean = var * weights @ (np.log(df.iri / base) - .1 * df.frost)
        delta = .5 * scale * np.exp(-.4 + mean + .1 * df.frost)
        fc = forecast_anchored(df, self.enc, self.draws, horizon_years=0)
        np.testing.assert_allclose(fc['iri_target_med'], df.iri + delta)
        np.testing.assert_allclose(fc['iri_target_q90'], df.iri + delta * np.exp(norm.ppf(.9) * np.sqrt(var)))

    def test_rural_proxy_boundaries(self):
        aadt = [500, 501, 3000, 3001, 6000, 6001]
        self.assertEqual([assign_maintenance_group('main', a) for a in aadt],
                         ['C3', 'C2', 'C2', 'C1', 'C1', 'C1'])
        self.assertEqual([assign_maintenance_group('local', a) for a in aadt],
                         ['C4', 'C3', 'C3', 'C2', 'C2', 'C1'])
