"""Simulate an agent-based equity market with option market makers."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "stockdata.csv"


@dataclass
class MarketConfig:
    strategy: str = "delta"  # none, delta, leland
    seed: int = 0
    n_agents: int = 120
    dealer_share: float = 1.0 / 3.0
    n_steps: int = 1500
    burn_in: int = 250
    dt: float = 1.0 / 252.0
    s0: float = 100.0
    r: float = 0.02
    mu: float = 0.06
    v0: float = 0.04
    theta: float = 0.047
    kappa: float = 2.0
    xi: float = 0.5
    rho: float = -0.7
    option_maturity_days: int = 63
    contracts_per_dealer: float = 10.0
    price_impact: float = 0.02
    mispricing_persistence: float = 0.995
    fundamental_sensitivity: float = 12.0
    momentum_sensitivity: float = 100.0
    momentum_window: int = 5
    target_noise: float = 0.02
    max_directional_inventory: float = 4.0
    one_way_cost: float = 0.001
    volatility_window: int = 63
    volatility_floor: float = 0.05
    volatility_cap: float = 1.50
    base_half_spread: float = 0.0008
    volatility_half_spread: float = 0.0020
    inventory_half_spread: float = 0.0012
    quote_skew: float = 0.01

    def validate(self) -> None:
        if self.strategy not in {"none", "delta", "leland"}:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        if self.n_agents < 100:
            raise ValueError("Confirmatory runs require at least 100 agents")
        if self.n_steps <= self.burn_in:
            raise ValueError("burn_in must be smaller than n_steps")
        if self.n_steps - self.burn_in < 1000:
            raise ValueError("At least 1000 post-burn-in steps are required")
        if not 0.10 <= self.dealer_share <= 0.80:
            raise ValueError("Each of three agent types must retain at least 10%")
        if min(self.base_half_spread, self.volatility_half_spread,
               self.inventory_half_spread) < 0:
            raise ValueError("Spread parameters must be non-negative")


def black_scholes_call(S, K, r, sigma, tau):
    """Vectorised European call price; sigma and tau are strictly positive."""
    S, K, sigma, tau = map(np.asarray, (S, K, sigma, tau))
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    return S * ndtr(d1) - K * np.exp(-r * tau) * ndtr(d2)


def call_greeks(S, K, r, sigma, tau):
    """Black-Scholes call Delta, Gamma and Vega under Lecture 7 notation."""
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    tau = np.asarray(tau, dtype=float)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    density = np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
    delta = ndtr(d1)
    gamma = density / (S * sigma * sqrt_tau)
    vega = S * density * sqrt_tau
    return delta, gamma, vega


def leland_sigma(sigma, round_trip_cost, dt):
    """Seller's modified volatility from Lecture 10: sigma_hat^2=sigma^2(1+Le)."""
    le = math.sqrt(2.0 / math.pi) * round_trip_cost / (sigma * math.sqrt(dt))
    return sigma * math.sqrt(1.0 + le)


def calibrate_from_course_data(path: Path = DATA_PATH) -> dict:
    """Estimate calibration inputs from course S&P 500 data."""
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    sp500 = frame["GSPC"].dropna()
    log_returns = np.log(sp500).diff().dropna()
    theta = float(log_returns.var(ddof=1) * 252.0)
    initial_vol = float(log_returns.iloc[:63].std(ddof=1) * math.sqrt(252.0))
    mu = float(log_returns.mean() * 252.0 + 0.5 * theta)
    abs_returns = log_returns.abs()
    squared_returns = log_returns.pow(2)
    return {
        "instrument": "S&P 500 index (GSPC column in the course stockdata.csv)",
        "source_file": "data/stockdata.csv",
        "upstream_source": "https://raw.githubusercontent.com/plotly/datasets/master/stockdata.csv (as stated in FinMath_Seminar9.ipynb)",
        "start": str(sp500.index[0].date()),
        "end": str(sp500.index[-1].date()),
        "n_prices": int(len(sp500)),
        "n_returns": int(len(log_returns)),
        "first_price": float(sp500.iloc[0]),
        "last_price": float(sp500.iloc[-1]),
        "annual_log_drift": float(log_returns.mean() * 252.0),
        "mu_arithmetic": mu,
        "theta": theta,
        "annualised_historical_volatility": math.sqrt(theta),
        "v0": initial_vol**2,
        "initial_63d_volatility": initial_vol,
        "daily_volatility": float(log_returns.std(ddof=1)),
        "skewness": float(log_returns.skew()),
        "pearson_kurtosis": float(kurtosis(log_returns, fisher=False, bias=False)),
        "excess_kurtosis": float(kurtosis(log_returns, fisher=True, bias=False)),
        "acf_abs_1": float(abs_returns.autocorr(1)),
        "acf_abs_21": float(abs_returns.autocorr(21)),
        "acf_squared_1": float(squared_returns.autocorr(1)),
        "min_return": float(log_returns.min()),
        "min_return_date": str(log_returns.idxmin().date()),
        "max_return": float(log_returns.max()),
        "max_return_date": str(log_returns.idxmax().date()),
        "fixed_from_course": {
            "kappa": 2.0,
            "xi": 0.5,
            "rho": -0.7,
            "r": 0.02,
            "source": "FinMath_Homework4.ipynb Heston benchmark; r is the project's normalised modelling choice consistent with course examples",
        },
    }


def _expected_shortfall(losses: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    var = float(np.quantile(losses, level))
    tail = losses[losses >= var]
    return float(tail.mean()), var


def _max_drawdown(prices: np.ndarray) -> float:
    running_max = np.maximum.accumulate(prices)
    return float(np.max(1.0 - prices / running_max))


def simulate_market(config: MarketConfig, keep_path: bool = False):
    """Run one replication and return replication-level metrics and optional path."""
    config.validate()
    rng = np.random.default_rng(config.seed)
    n = config.n_agents
    n_dealers = int(round(n * config.dealer_share))
    remaining = n - n_dealers
    n_fund = remaining // 2
    n_mom = remaining - n_fund
    if min(n_dealers, n_fund, n_mom) < math.floor(0.10 * n):
        raise ValueError("An agent type falls below 10% of the population")

    # Common exogenous streams make strategy comparisons paired within a seed.
    z_price = rng.standard_normal(config.n_steps)
    z_var_independent = rng.standard_normal(config.n_steps)
    z_variance = config.rho * z_price + math.sqrt(1.0 - config.rho**2) * z_var_independent
    noise_fund = rng.standard_normal((config.n_steps, n_fund))
    noise_mom = rng.standard_normal((config.n_steps, n_mom))
    fund_sensitivity = config.fundamental_sensitivity * rng.uniform(0.75, 1.25, n_fund)
    mom_sensitivity = config.momentum_sensitivity * rng.uniform(0.75, 1.25, n_mom)

    log_fundamental = math.log(config.s0)
    log_spot = math.log(config.s0)
    mispricing = 0.0
    variance = config.v0
    prices = np.empty(config.n_steps + 1)
    fundamentals = np.empty(config.n_steps + 1)
    variances = np.empty(config.n_steps + 1)
    hedge_sigmas = np.empty(config.n_steps + 1)
    bids = np.empty(config.n_steps + 1)
    asks = np.empty(config.n_steps + 1)
    spreads_bps = np.empty(config.n_steps + 1)
    prices[0] = fundamentals[0] = config.s0
    bids[0] = asks[0] = config.s0
    spreads_bps[0] = 2.0 * config.base_half_spread * 10000.0
    variances[0] = variance
    hedge_sigmas[0] = math.sqrt(config.theta)
    returns = np.empty(config.n_steps)
    dealer_orders_path = np.zeros(config.n_steps)
    dealer_turnover_shares_path = np.zeros(config.n_steps)
    dealer_turnover_value = np.zeros(config.n_steps)
    total_turnover_value = np.zeros(config.n_steps)
    spread_execution_cost = np.zeros(config.n_steps)
    net_orders_path = np.zeros(config.n_steps)
    fund_inventory_path = np.zeros(config.n_steps + 1)
    mom_inventory_path = np.zeros(config.n_steps + 1)
    dealer_inventory_path = np.zeros(config.n_steps + 1)
    dealer_gross_abs_inventory_path = np.zeros(config.n_steps + 1)
    average_option_prices = []

    fund_inventory = np.zeros(n_fund)
    mom_inventory = np.zeros(n_mom)
    dealer_inventory = np.zeros(n_dealers)
    strikes = np.full(n_dealers, config.s0)
    option_age = np.zeros(n_dealers, dtype=int)
    moneyness_offsets = rng.uniform(math.log(0.90), math.log(1.10), n_dealers)

    for t in range(config.n_steps):
        sqrt_dt = math.sqrt(config.dt)
        v_plus = max(variance, 0.0)
        fundamental_increment = (
            (config.mu - 0.5 * v_plus) * config.dt
            + math.sqrt(v_plus * config.dt) * z_price[t]
        )
        log_fundamental += fundamental_increment
        # Full truncation retains the raw Euler variance for the next update,
        # but every square root and drift term uses only its positive part.
        variance = (
            variance
            + config.kappa * (config.theta - v_plus) * config.dt
            + config.xi * math.sqrt(v_plus * config.dt) * z_variance[t]
        )

        spot = math.exp(log_spot)
        if t >= config.volatility_window:
            sigma = float(np.std(returns[t-config.volatility_window:t], ddof=1) * math.sqrt(252.0))
            sigma = float(np.clip(sigma, config.volatility_floor, config.volatility_cap))
        else:
            sigma = math.sqrt(config.theta)
        hedge_sigmas[t + 1] = sigma

        # Rolling short-call books. Contracts are written at heterogeneous strikes.
        if t % config.option_maturity_days == 0:
            if t > 0:
                moneyness_offsets = rng.uniform(math.log(0.90), math.log(1.10), n_dealers)
            strikes = spot * np.exp(moneyness_offsets)
            option_age[:] = 0
            pricing_sigma = sigma
            if config.strategy == "leland":
                pricing_sigma = leland_sigma(sigma, 2.0 * config.one_way_cost, config.dt)
            premium = black_scholes_call(spot, strikes, config.r, pricing_sigma,
                                         config.option_maturity_days * config.dt)
            average_option_prices.append((t, float(np.mean(premium))))

        tau = np.maximum((config.option_maturity_days - option_age) * config.dt, config.dt / 2.0)
        delta, _, _ = call_greeks(spot, strikes, config.r, sigma, tau)
        if config.strategy == "none":
            target_dealer = np.zeros(n_dealers)
        elif config.strategy == "delta":
            target_dealer = config.contracts_per_dealer * delta
        else:
            adjusted_sigma = leland_sigma(sigma, 2.0 * config.one_way_cost, config.dt)
            adjusted_delta, _, _ = call_greeks(spot, strikes, config.r, adjusted_sigma, tau)
            target_dealer = config.contracts_per_dealer * adjusted_delta

        dealer_order = target_dealer - dealer_inventory
        if t >= config.momentum_window:
            recent_trend = float(np.mean(returns[t-config.momentum_window:t]))
        else:
            recent_trend = 0.0
        fund_target = np.clip(
            -fund_sensitivity * mispricing + config.target_noise * noise_fund[t],
            -config.max_directional_inventory, config.max_directional_inventory
        )
        mom_target = np.clip(
            mom_sensitivity * recent_trend + config.target_noise * noise_mom[t],
            -config.max_directional_inventory, config.max_directional_inventory
        )
        fund_order = fund_target - fund_inventory
        mom_order = mom_target - mom_inventory

        # Market makers quote both sides. Spread responds only to their current
        # inventory risk and measured volatility, never directly to a target macro effect.
        inventory_ratio = float(np.mean(np.abs(dealer_inventory))) / config.contracts_per_dealer
        half_spread = (
            config.base_half_spread
            + config.volatility_half_spread * sigma
            + config.inventory_half_spread * inventory_ratio
        )
        inventory_skew = config.quote_skew * float(np.mean(dealer_inventory)) / config.contracts_per_dealer

        net_order = float(fund_order.sum() + mom_order.sum() + dealer_order.sum())
        impact = config.price_impact * net_order / n
        mispricing = config.mispricing_persistence * mispricing + impact
        if not np.isfinite(mispricing) or abs(mispricing) > 5.0:
            raise FloatingPointError(f"Numerically unstable run: strategy={config.strategy}, seed={config.seed}, t={t}")
        # The auction clears at one market price. Inventory skew moves only the
        # market makers' executable quote midpoint, not that market price.
        log_spot = log_fundamental + mispricing
        new_spot = math.exp(log_spot)
        returns[t] = log_spot - math.log(spot)

        quote_mid = new_spot * math.exp(-inventory_skew)
        bid = quote_mid * (1.0 - half_spread)
        ask = quote_mid * (1.0 + half_spread)
        bids[t + 1] = bid
        asks[t + 1] = ask
        spreads_bps[t + 1] = 10000.0 * (ask - bid) / quote_mid

        fund_inventory += fund_order
        mom_inventory += mom_order
        dealer_inventory += dealer_order
        option_age += 1
        all_orders = np.concatenate([fund_order, mom_order, dealer_order])

        prices[t + 1] = new_spot
        fundamentals[t + 1] = math.exp(log_fundamental)
        variances[t + 1] = variance
        dealer_orders_path[t] = float(dealer_order.sum())
        dealer_turnover_shares_path[t] = float(np.abs(dealer_order).sum())
        dealer_turnover_value[t] = float(dealer_turnover_shares_path[t] * new_spot)
        total_turnover_value[t] = float(np.abs(all_orders).sum() * new_spot)
        spread_execution_cost[t] = float(np.abs(dealer_order).sum() * new_spot * half_spread)
        net_orders_path[t] = net_order
        fund_inventory_path[t + 1] = float(fund_inventory.sum())
        mom_inventory_path[t + 1] = float(mom_inventory.sum())
        dealer_inventory_path[t + 1] = float(dealer_inventory.sum())
        dealer_gross_abs_inventory_path[t + 1] = float(np.abs(dealer_inventory).sum())

    analysed_returns = returns[config.burn_in:]
    analysed_prices = prices[config.burn_in:]
    losses = -analysed_returns
    es95, var95 = _expected_shortfall(losses, 0.95)
    abs_series = pd.Series(np.abs(analysed_returns))
    turnover = total_turnover_value[config.burn_in:]
    amihud = np.abs(analysed_returns) / np.maximum(turnover, 1e-12)
    analysed_option_premiums = [p for t, p in average_option_prices if t >= config.burn_in]
    mean_abs_dealer_inventory = float(np.mean(dealer_gross_abs_inventory_path[config.burn_in + 1:]))
    mean_abs_net_dealer_inventory = float(np.mean(np.abs(dealer_inventory_path[config.burn_in + 1:])))
    # Quotes at analysed t+1 use inventory at the beginning of step t.
    mean_quote_abs_dealer_inventory = float(np.mean(dealer_gross_abs_inventory_path[config.burn_in:-1]))
    mean_inventory_ratio = mean_quote_abs_dealer_inventory / (n_dealers * config.contracts_per_dealer)
    metrics = {
        "strategy": config.strategy,
        "seed": config.seed,
        "n_agents": n,
        "dealer_share": n_dealers / n,
        "n_dealers": n_dealers,
        "n_fundamentalists": n_fund,
        "n_momentum": n_mom,
        "n_steps": config.n_steps,
        "burn_in": config.burn_in,
        "analysed_steps": len(analysed_returns),
        "realised_volatility": float(np.std(analysed_returns, ddof=1) * math.sqrt(252.0)),
        "es95": es95,
        "var95_loss": var95,
        "max_drawdown": _max_drawdown(analysed_prices),
        "excess_kurtosis": float(kurtosis(analysed_returns, fisher=True, bias=False)),
        "acf_abs_1": float(abs_series.autocorr(1)),
        "acf_abs_21": float(abs_series.autocorr(21)),
        "mean_abs_return": float(np.mean(np.abs(analysed_returns))),
        "mean_quoted_spread_bps": float(np.mean(spreads_bps[config.burn_in + 1:])),
        "mean_amihud_illiquidity": float(np.mean(amihud)),
        "dealer_turnover_shares_per_day": float(np.mean(dealer_turnover_shares_path[config.burn_in:])),
        "dealer_net_order_abs_per_day": float(np.mean(np.abs(dealer_orders_path[config.burn_in:]))),
        "dealer_turnover_value_per_day": float(np.mean(dealer_turnover_value[config.burn_in:])),
        "spread_execution_cost_total": float(spread_execution_cost[config.burn_in:].sum()),
        "mean_abs_dealer_inventory": mean_abs_dealer_inventory,
        "mean_abs_net_dealer_inventory": mean_abs_net_dealer_inventory,
        "mean_quote_abs_dealer_inventory": mean_quote_abs_dealer_inventory,
        "mean_dealer_inventory_ratio": mean_inventory_ratio,
        "mean_hedge_volatility": float(np.mean(hedge_sigmas[config.burn_in + 1:])),
        "mean_net_order_abs": float(np.mean(np.abs(net_orders_path[config.burn_in:]))),
        "mean_option_premium_at_roll": float(np.mean(analysed_option_premiums)),
        "option_rolls_analysed": len(analysed_option_premiums),
        "final_price": float(prices[-1]),
        "min_price": float(analysed_prices.min()),
        "max_price": float(analysed_prices.max()),
        "negative_variance_steps": int(np.sum(variances < 0.0)),
        "config_json": json.dumps(asdict(config), sort_keys=True),
    }
    if not keep_path:
        return metrics
    path = pd.DataFrame({
        "t": np.arange(config.n_steps + 1),
        "price": prices,
        "fundamental": fundamentals,
        "variance": variances,
        "hedge_volatility": hedge_sigmas,
        "bid": bids,
        "ask": asks,
        "spread_bps": spreads_bps,
        "fundamental_inventory": fund_inventory_path,
        "momentum_inventory": mom_inventory_path,
        "dealer_inventory": dealer_inventory_path,
        "dealer_gross_abs_inventory": dealer_gross_abs_inventory_path,
        "dealer_order": np.r_[0.0, dealer_orders_path],
        "dealer_gross_turnover_shares": np.r_[0.0, dealer_turnover_shares_path],
        "net_order": np.r_[0.0, net_orders_path],
        "total_turnover_value": np.r_[0.0, total_turnover_value],
    })
    return metrics, path


if __name__ == "__main__":
    calibration = calibrate_from_course_data()
    cfg = MarketConfig(seed=123, mu=calibration["mu_arithmetic"],
                       v0=calibration["v0"], theta=calibration["theta"])
    result = simulate_market(cfg, keep_path=False)
    print(json.dumps({k: v for k, v in result.items() if k != "config_json"}, indent=2))
