"""Test pricing, simulation metrics and statistical helpers."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simulation import (
    MarketConfig, black_scholes_call, call_greeks, calibrate_from_course_data,
    leland_sigma, simulate_market,
)
from src.run_analysis import holm_adjust


class PricingTests(unittest.TestCase):
    def test_black_scholes_course_benchmark(self):
        price = black_scholes_call(100.0, 100.0, 0.05, 0.2, 1.0)
        self.assertAlmostEqual(price, 10.450583572185565, places=10)

    def test_greeks_match_finite_differences(self):
        args = (100.0, 100.0, 0.05, 0.2, 1.0)
        delta, gamma, vega = call_greeks(*args)
        h = 1e-4
        up = black_scholes_call(100.0 + h, *args[1:])
        down = black_scholes_call(100.0 - h, *args[1:])
        mid = black_scholes_call(*args)
        self.assertAlmostEqual(delta, (up - down) / (2 * h), places=7)
        self.assertAlmostEqual(gamma, (up - 2 * mid + down) / h**2, places=5)
        self.assertAlmostEqual(vega, 37.52403469169379, places=9)

    def test_leland_raises_seller_volatility(self):
        adjusted = leland_sigma(0.2, 0.01, 1 / 252)
        self.assertAlmostEqual(adjusted, 0.2556013487324911, places=12)
        self.assertGreater(adjusted, 0.2)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.config = MarketConfig(strategy="delta", seed=123, n_agents=120,
                                   dealer_share=1/3, n_steps=1250, burn_in=250)

    def test_short_run_is_finite_and_has_all_agent_types(self):
        result, path = simulate_market(self.config, keep_path=True)
        self.assertEqual(result["n_dealers"], 40)
        self.assertEqual(result["n_fundamentalists"], 40)
        self.assertEqual(result["n_momentum"], 40)
        self.assertEqual(result["analysed_steps"], 1000)
        self.assertTrue(np.isfinite(path["price"]).all())
        self.assertTrue((path["price"] > 0).all())
        self.assertTrue(np.isfinite(result["realised_volatility"]))
        self.assertGreater(result["dealer_turnover_shares_per_day"], 0)

    def test_market_makers_quote_valid_two_sided_prices(self):
        _, path = simulate_market(self.config, keep_path=True)
        self.assertTrue((path["bid"] > 0).all())
        self.assertTrue((path["bid"] <= path["ask"]).all())
        self.assertTrue((path["spread_bps"] >= 0).all())

    def test_no_hedge_still_quotes_but_has_zero_dealer_stock_turnover(self):
        self.config.strategy = "none"
        result, path = simulate_market(self.config, keep_path=True)
        self.assertEqual(result["dealer_turnover_shares_per_day"], 0.0)
        self.assertGreater(result["mean_quoted_spread_bps"], 0.0)
        self.assertTrue((path["bid"] <= path["ask"]).all())

    def test_same_seed_reproduces_same_metrics(self):
        first, _ = simulate_market(self.config, keep_path=True)
        second, _ = simulate_market(self.config, keep_path=True)
        self.assertEqual(first["final_price"], second["final_price"])
        self.assertEqual(first["mean_quoted_spread_bps"], second["mean_quoted_spread_bps"])

    def test_gross_turnover_and_auxiliary_metrics_exclude_burn_in(self):
        result, path = simulate_market(self.config, keep_path=True)
        analysed = path.iloc[self.config.burn_in + 1:]
        expected_gross = analysed["dealer_gross_turnover_shares"].mean()
        self.assertAlmostEqual(result["dealer_turnover_shares_per_day"], expected_gross)
        self.assertGreaterEqual(result["dealer_turnover_shares_per_day"],
                                result["dealer_net_order_abs_per_day"])
        self.assertEqual(result["min_price"], path.iloc[self.config.burn_in:]["price"].min())
        self.assertEqual(result["max_price"], path.iloc[self.config.burn_in:]["price"].max())
        self.assertGreater(result["option_rolls_analysed"], 0)

    def test_quote_skew_does_not_move_the_auction_price_twice(self):
        baseline = simulate_market(self.config)
        changed = MarketConfig(**{**self.config.__dict__, "quote_skew": 0.02})
        comparison = simulate_market(changed)
        self.assertEqual(baseline["final_price"], comparison["final_price"])
        self.assertEqual(baseline["realised_volatility"], comparison["realised_volatility"])

    def test_spread_components_align_with_quote_timing(self):
        result = simulate_market(self.config)
        expected = 20000 * (
            self.config.base_half_spread
            + self.config.volatility_half_spread * result["mean_hedge_volatility"]
            + self.config.inventory_half_spread * result["mean_dealer_inventory_ratio"]
        )
        self.assertAlmostEqual(result["mean_quoted_spread_bps"], expected, places=9)


class AnalysisTests(unittest.TestCase):
    def test_calibration_dimensions(self):
        calibration = calibrate_from_course_data()
        self.assertEqual(calibration["n_prices"], 2306)
        self.assertEqual(calibration["n_returns"], 2305)
        self.assertEqual(calibration["start"], "2007-01-03")
        self.assertEqual(calibration["end"], "2016-03-01")

    def test_holm_monotonicity(self):
        adjusted = holm_adjust([0.01, 0.02, 0.03])
        np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04])
        self.assertTrue(np.all(np.diff(adjusted) >= 0))


if __name__ == "__main__":
    unittest.main()
