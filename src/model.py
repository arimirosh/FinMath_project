
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import kurtosis


@dataclass(frozen=True)
class Config:
    n: int = 120
    steps: int = 1500
    burn: int = 300
    impact: float = 1.0
    beta: float = 0.05
    access: str = "all"
    fee: float = 0.0005
    markup: float = 0.02
    maturity: int = 20
    width: float = 0.10
    rebalance: float = 0.20
    initial_sigma: float = 0.20
    copying: float = 0.15
    independent_flip: float = 0.015
    ewma: float = 0.94


def call(s, k, tau, sigma):
    if tau <= 0:
        return max(s - k, 0.0), float(s > k)
    z = sigma * np.sqrt(tau)
    d1 = (np.log(s / k) + 0.5 * z * z) / z
    return float(s * ndtr(d1) - k * ndtr(d1 - z)), float(ndtr(d1))


def spread(s, k, width, tau, sigma):
    lower_call, lower_delta = call(s, k, tau, sigma)
    upper_call, upper_delta = call(s, k + width, tau, sigma)
    return max(lower_call - upper_call, 0.0), lower_delta - upper_delta


def gini(w):
    assert np.min(w) > -1e-7
    sorted_wealth = np.sort(np.maximum(w, 0))
    n = len(sorted_wealth)
    weighted_sum = np.dot(np.arange(1, n + 1), sorted_wealth)
    return float(2 * weighted_sum / (n * sorted_wealth.sum()) - (n + 1) / n)


def facts(r):
    return dict(
        vol=float(np.std(r, ddof=1) * np.sqrt(252)),
        excess_kurtosis=float(kurtosis(r, fisher=True, bias=False)),
        acf1=float(np.corrcoef(r[:-1], r[1:])[0, 1]),
        abs_acf5=float(np.corrcoef(np.abs(r[:-5]), np.abs(r[5:]))[0, 1]),
        leverage=float(np.corrcoef(r[:-1], np.abs(r[1:]))[0, 1]),
    )


def match(orders, cash, shares, reserved, s, new_s, fee):
    free_cash = np.maximum(cash - reserved, 0)
    buy = np.minimum(np.maximum(orders, 0), free_cash / (new_s * (1 + fee)))
    sell = np.minimum(np.maximum(-orders, 0), shares)
    demand, supply = buy.sum(), sell.sum()
    volume = min(supply, demand)
    buy_fraction = volume / demand if demand else 0
    sell_fraction = volume / supply if supply else 0
    trades = buy * buy_fraction - sell * sell_fraction
    cost = fee * np.abs(trades) * new_s
    return cash - trades * new_s - cost, shares + trades, float(cost.sum()), float(volume)


def simulate(c: Config, seed: int, log_path=None):
    assert c.n % 4 == 0 and c.steps > c.burn
    rng = np.random.default_rng(seed)
    n = c.n
    m = n // 4
    agent_types = np.repeat(np.arange(4), m)
    quantiles = (np.arange(m) + 0.5) / m
    base_wealth = np.exp(0.7 * ndtri(quantiles))
    base_wealth *= 10000 / base_wealth.mean()
    w0 = np.concatenate([rng.permutation(base_wealth) for _ in range(4)])

    s = 100.0
    cash = w0 * 0.5
    shares = w0 * 0.5 / s
    total_shares = shares.sum()
    cash0 = cash.sum()
    buyers = np.arange(3 * m)
    dealers = 3 * m + np.tile(rng.permutation(m), 3)
    eligible = np.ones(3 * m, dtype=bool)
    if c.access == "rich":
        eligible = w0[buyers] >= np.quantile(w0[buyers], 0.8)
    if c.access == "off":
        eligible[:] = False

    qty = np.zeros(3 * m)
    reserved = np.zeros(n)
    k = s
    width = 0.1 * s
    expiry = 0
    sentiment = rng.choice([-1.0, 1.0], m)
    variance = c.initial_sigma**2 / 252
    trend = 0.0
    fees = 0.0
    premiums = 0.0
    payouts = 0.0

    price = np.empty(c.steps + 1)
    wealth = np.empty((c.steps + 1, n))
    cash_log = np.empty_like(wealth)
    shares_log = np.empty_like(wealth)
    price[0] = s
    wealth[0] = w0
    cash_log[0] = cash
    shares_log[0] = shares
    metrics = []
    max_error = 0.0
    min_free = 1e30

    for t in range(c.steps):
        if t == expiry:
            payoff = qty * min(max(s - k, 0.0), width)
            cash[buyers] += payoff
            np.add.at(cash, dealers, -payoff)
            payouts += payoff.sum()
            qty[:] = 0
            reserved[:] = 0

            k = s
            width = c.width * s
            expiry = t + c.maturity
            sigma = float(np.clip(np.sqrt(variance * 252), 0.02, 2.0))
            mid, _ = spread(s, k, width, c.maturity / 252, sigma)
            ask = min(mid * (1 + c.markup), width)
            if ask > 1e-10:
                buyer_wealth = cash[buyers] + shares[buyers] * s
                budget = np.minimum(c.beta * buyer_wealth, 0.25 * cash[buyers])
                request = budget / ask
                request *= eligible
                # One dealer's clients share the same collateral limit.
                needed = np.bincount(dealers, weights=request * width, minlength=n)
                scale = np.minimum(1.0, 0.5 * cash / np.maximum(needed, 1e-12))
                qty = request * scale[dealers]
                premium = qty * ask
                cash[buyers] -= premium
                np.add.at(cash, dealers, premium)
                np.add.at(reserved, dealers, qty * width)
                premiums += premium.sum()

        sigma = float(np.clip(np.sqrt(variance * 252), 0.02, 2.0))
        mid, delta = spread(s, k, width, (expiry - t) / 252, sigma)
        option_value = np.zeros(n)
        option_value[buyers] = qty * mid
        np.add.at(option_value, dealers, -qty * mid)
        w = cash + shares * s + option_value

        positive_share = (sentiment == 1).mean()
        opposite = np.where(sentiment == 1, 1 - positive_share, positive_share)
        flip = rng.random(m) < c.independent_flip + c.copying * opposite
        sentiment[flip] *= -1
        noise = rng.normal(size=n)
        target = np.empty(n)
        target[:m] = 0.5 + 2 * np.log(100 / s) + 0.05 * noise[:m]
        target[m:2 * m] = 0.5 + 8 * trend + 0.08 * noise[m:2 * m]
        target[2 * m:3 * m] = 0.5 + 0.35 * sentiment + 0.05 * noise[2 * m:3 * m]
        target[3 * m:] = 0.5 + 0.03 * noise[3 * m:]
        target = np.clip(target, 0.05, 0.95) * np.maximum(w, 0) / s
        target += np.bincount(dealers, weights=qty * delta, minlength=n)

        orders = c.rebalance * (target - shares)
        orders = np.maximum(orders, -shares)
        orders = np.minimum(orders, np.maximum(cash - reserved, 0) / (s * (1 + c.fee)))
        imbalance = orders.sum() * s / w.sum()
        raw_return = c.impact * imbalance
        r = float(np.clip(raw_return, -0.10, 0.10))
        new_s = s * np.exp(r)
        cash, shares, cost, volume = match(orders, cash, shares, reserved, s, new_s, c.fee)
        fees += cost
        s = new_s
        variance = c.ewma * variance + (1 - c.ewma) * r * r
        trend = 0.9 * trend + 0.1 * r

        # Mark both sides at the same mid after the stock trade.
        next_sigma = float(np.clip(np.sqrt(variance * 252), 0.02, 2.0))
        mid, delta = spread(s, k, width, (expiry - t - 1) / 252, next_sigma)
        option_value[:] = 0
        option_value[buyers] = qty * mid
        np.add.at(option_value, dealers, -qty * mid)
        w = cash + shares * s + option_value
        error = max(
            abs(cash.sum() + fees - cash0),
            abs(shares.sum() - total_shares),
            abs(option_value.sum()),
        )
        max_error = max(max_error, error)
        min_free = min(min_free, float((cash - reserved).min()))
        assert min_free > -1e-6 and shares.min() > -1e-7 and w.min() > -1e-6

        wealth[t + 1] = w
        cash_log[t + 1] = cash
        shares_log[t + 1] = shares
        price[t + 1] = s
        metrics.append((
            sigma, imbalance, volume, fees, qty.sum(), reserved.sum(),
            mid, delta, gini(w), float(abs(raw_return) > 0.10),
        ))

    w_start, w_end = wealth[c.burn], wealth[-1]
    top = np.argsort(w_start)[-int(0.2 * n):]
    returns = np.diff(np.log(price))[c.burn:]
    step_metrics = np.array(metrics)
    gini_start, gini_end = gini(w_start), gini(w_end)
    summary = dict(
        seed=seed,
        access=c.access,
        beta=c.beta,
        impact=c.impact,
        gini_start=gini_start,
        gini_end=gini_end,
        dg=gini_end - gini_start,
        dealer_change=float(w_end[3 * m:].sum() / w_end.sum() - w_start[3 * m:].sum() / w_start.sum()),
        top_change=float(w_end[top].sum() / w_end.sum() - w_start[top].sum() / w_start.sum()),
        premium_total=float(premiums),
        payout_total=float(payouts),
        conservation_error=float(max_error),
        min_free_cash=min_free,
        capped_fraction=float(np.mean(step_metrics[c.burn:, -1])),
        **facts(returns),
    )
    if log_path is not None:
        np.savez_compressed(
            log_path,
            price=price,
            wealth=wealth,
            cash=cash_log,
            shares=shares_log,
            step_metrics=step_metrics,
            types=agent_types,
            initial_wealth=w0,
            seed=seed,
            metric_names=np.array([
                "sigma_used", "imbalance", "volume", "fees_cumulative",
                "contracts", "collateral", "option_mid", "spread_delta",
                "gini", "return_cap_hit",
            ]),
        )
    return summary
