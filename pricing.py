"""A car insurance tariff from two public tables, and the tests that say whether it holds.

    python pricing.py        # downloads the data the first time, then builds everything

Writes tariff.csv (every factor, ready to load elsewhere) and dashboard/index.html.
The build stops if policies, claims or euros do not reconcile with the original tables.
"""
from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).parent
SOURCES = {  # OpenML 41214 and 41215, public domain (CC0)
    "policies": "https://data.openml.org/datasets/0004/41214/dataset_41214.pq",
    "claims": "https://data.openml.org/datasets/0004/41215/dataset_41215.pq",
}
CAP = 20_000  # euros. Above this, a claim says little about the driver and its excess is shared by everyone
FOLDS, SEED = 5, 7

REGIONS = {
    "R11": "Île-de-France", "R21": "Champagne-Ardenne", "R22": "Picardie", "R23": "Haute-Normandie", "R24": "Centre", "R25": "Basse-Normandie",
    "R26": "Bourgogne", "R31": "Nord-Pas-de-Calais", "R41": "Lorraine", "R42": "Alsace", "R43": "Franche-Comté", "R52": "Pays de la Loire",
    "R53": "Bretagne", "R54": "Poitou-Charentes", "R72": "Aquitaine", "R73": "Midi-Pyrénées", "R74": "Limousin", "R82": "Rhône-Alpes",
    "R83": "Auvergne", "R91": "Languedoc-Roussillon", "R93": "Provence-Alpes-Côte d'Azur", "R94": "Corse"}
AREAS = {"A": "A, countryside", "B": "B", "C": "C", "D": "D", "E": "E", "F": "F, city centre"}

# name, column, last value of each band (or None for categories), labels, reference level
FACTORS = {
    "age": ("Driver's age", "DrivAge", [19, 21, 24, 29, 39, 49, 59, 69, 999],
            ["18 to 19", "20 to 21", "22 to 24", "25 to 29", "30 to 39", "40 to 49", "50 to 59", "60 to 69", "70 or more"], "40 to 49"),
    "car": ("Car's age", "VehAge", [2, 5, 10, 15, 20, 999],
            ["0 to 2 years", "3 to 5", "6 to 10", "11 to 15", "16 to 20", "21 or more"], "0 to 2 years"),
    "area": ("Area", "Area", None, AREAS, "C"),
    "power": ("Power class", "VehPower", [4, 5, 6, 7, 9, 11, 999], ["4", "5", "6", "7", "8 to 9", "10 to 11", "12 or more"], "6"),
    "fuel": ("Fuel", "VehGas", None, {"Regular": "Petrol", "Diesel": "Diesel"}, "Petrol"),
    "brand": ("Brand group", "VehBrand", None, {f"B{i}": f"B{i}" for i in (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14)}, "B1"),
}
FREQUENCY = ["age", "car", "area", "power", "fuel", "brand"]  # plus region, by credibility
SEVERITY = ["age", "car"]  # the only two that predict the cost of a claim out of sample


# ---------------------------------------------------------------- data

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    (HERE / "data").mkdir(exist_ok=True)
    out = []
    for name, url in SOURCES.items():
        file = HERE / "data" / f"{name}.parquet"
        if not file.exists():
            urllib.request.urlretrieve(url, file)
        table = pd.read_parquet(file)
        table["IDpol"] = table["IDpol"].astype(int)
        out.append(table.sort_values("IDpol", kind="stable").reset_index(drop=True))
    return out[0], out[1]


def clean(raw: pd.DataFrame, claims: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Every policy and every euro ends up kept, or set aside for a named reason."""
    orphan = ~claims["IDpol"].isin(raw["IDpol"])
    per_orphan = claims.loc[orphan, "IDpol"].value_counts()
    # Every single policy before this one has a claim, and 97% of those claims have no amount.
    start = raw.loc[raw["ClaimNb"] == 0, "IDpol"].iloc[0]
    block = raw["IDpol"] < start
    p = raw[~block].reset_index(drop=True)
    good = claims[claims["IDpol"].isin(p["IDpol"])]

    each = good.assign(capped=good["ClaimAmount"].clip(upper=CAP)).groupby("IDpol")
    p["claims"] = p["IDpol"].map(each.size()).fillna(0).astype(float)
    p["paid"] = p["IDpol"].map(each["ClaimAmount"].sum()).fillna(0.0)
    p["capped"] = p["IDpol"].map(each["capped"].sum()).fillna(0.0)
    p["years"] = p["Exposure"].clip(upper=1)

    amount, in_block = good["ClaimAmount"], claims["IDpol"] < start
    fixed = amount.round(2).value_counts()
    ledger = {
        "raw": {"policies": len(raw), "years": raw["Exposure"].sum(), "claims": int(raw["ClaimNb"].sum()), "paid": claims["ClaimAmount"].sum(), "amounts": len(claims)},
        "kept": {"policies": len(p), "years": p["years"].sum(), "claims": int(p["claims"].sum()), "paid": p["paid"].sum()},
        "block": {"policies": int(block.sum()), "claims": int(raw.loc[block, "ClaimNb"].sum()), "amounts": int(in_block.sum()), "paid": claims.loc[in_block, "ClaimAmount"].sum(),
                  "with_amount": int(claims.loc[in_block, "IDpol"].nunique())},
        "orphan": {"policies": len(per_orphan), "fewest": int(per_orphan.min()), "most": int(per_orphan.max()), "amounts": int(orphan.sum()), "paid": claims.loc[orphan, "ClaimAmount"].sum()},
        "unpaid": int(((p["ClaimNb"] > 0) & (p["claims"] == 0)).sum()),
        "long": int((p["Exposure"] > 1).sum()),
        "large": {"claims": int((amount > CAP).sum()), "above": (amount - CAP).clip(lower=0).sum(), "excess": (amount - CAP).clip(lower=0).sum() / amount.sum(), "top": amount.max(), "top_share": amount.max() / amount.sum()},
        "fixed": {"amounts": sorted(fixed.index[:4].tolist(), reverse=True), "share": fixed.iloc[:4].sum() / len(amount)},
    }
    k, b, o, r = ledger["kept"], ledger["block"], ledger["orphan"], ledger["raw"]
    assert k["policies"] + b["policies"] == r["policies"], "policies do not reconcile"
    assert k["claims"] + b["amounts"] + o["amounts"] == r["amounts"], "claims do not reconcile"
    assert abs(k["paid"] + b["paid"] + o["paid"] - r["paid"]) < 0.01, "euros do not reconcile"
    return p, ledger


class Levels:
    """Turns the columns of a policy into the levels of the tariff."""

    def __init__(self, p: pd.DataFrame):
        self.labels, self.code = {}, {}
        for key, (_, column, bands, labels, reference) in FACTORS.items():
            if bands:
                code = np.searchsorted(bands, p[column].to_numpy(dtype=float))
                names = labels
            else:
                names = list(labels.values())
                code = p[column].astype(str).map({k: i for i, k in enumerate(labels)}).to_numpy()
            first = names.index(reference)
            order = [first] + [i for i in range(len(names)) if i != first]  # the reference level goes first
            self.labels[key], self.code[key] = [names[i] for i in order], np.argsort(order)[code]
        self.region = p["Region"].astype(str).map({k: i for i, k in enumerate(REGIONS)}).to_numpy()

    def matrix(self, keys: list[str]) -> sparse.csr_matrix:
        n = len(self.region)
        rows, columns, width = [np.arange(n)], [np.zeros(n, dtype=int)], 1
        for key in keys:
            on = np.flatnonzero(self.code[key])
            rows.append(on)
            columns.append(width + self.code[key][on] - 1)
            width += len(self.labels[key]) - 1
        r, c = np.concatenate(rows), np.concatenate(columns)
        return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, width))


# ---------------------------------------------------------------- models

def poisson(x, y, exposure):
    """Claim frequency: Poisson GLM with log link. Returns coefficients, robust covariance and dispersion."""
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(y.sum() / exposure.sum())
    for _ in range(50):
        mu = exposure * np.exp(x @ beta)
        information = (x.T @ x.multiply(mu[:, None])).toarray()
        step = np.linalg.solve(information, x.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    # Claims vary more than Poisson says, so the intervals come from the real residuals (sandwich).
    inverse, square = np.linalg.inv(information), (y - mu) ** 2
    covariance = inverse @ (x.T @ x.multiply(square[:, None])).toarray() @ inverse
    return beta, covariance, square.sum() / mu.sum()


def gamma(x, y, weight):
    """Average cost per claim: gamma GLM with log link, weighted by the number of claims."""
    beta = np.zeros(x.shape[1])
    beta[0] = np.log((y * weight).sum() / weight.sum())
    information = (x.T @ x.multiply(weight[:, None])).toarray()
    for _ in range(100):
        ratio = y / np.exp(x @ beta)
        step = np.linalg.solve(information, x.T @ (weight * (ratio - 1)))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    dispersion = (weight * (y / np.exp(x @ beta) - 1) ** 2).sum() / (len(y) - len(beta))
    return beta, dispersion * np.linalg.inv(information)


def credibility(observed, expected, dispersion):
    """Bühlmann-Straub: the fewer claims a region has, the closer it stays to the average."""
    ratio, total = observed / expected, expected.sum()
    spread = ((expected * (ratio - 1) ** 2).sum() - (len(ratio) - 1) * dispersion) / (total - (expected**2).sum() / total)
    trust = expected / (expected + dispersion / max(spread, 1e-9))
    relativity = 1 + trust * (ratio - 1)
    return np.log(relativity), np.sqrt(trust * dispersion / expected) / relativity, trust


class Tariff:
    """Price = claims per year x cost per claim, both from GLMs a person can read."""

    def __init__(self, p: pd.DataFrame, levels: Levels, rows: np.ndarray, bonus_on_top: bool = False):
        x, region = levels.matrix(FREQUENCY)[rows], levels.region[rows]
        claims, capped, years = (p[c].to_numpy()[rows] for c in ("claims", "capped", "years"))
        # If the law multiplies the price by the bonus afterwards, the model has to know it.
        years = years * p["BonusMalus"].to_numpy()[rows] / 100 if bonus_on_top else years
        self.region = np.zeros(len(REGIONS))
        for _ in range(6):
            self.frequency, self.frequency_cov, dispersion = poisson(x, claims, years * np.exp(self.region[region]))
            expected = np.bincount(region, years * np.exp(x @ self.frequency), minlength=len(REGIONS))
            self.region, self.region_se, self.trust = credibility(np.bincount(region, claims, minlength=len(REGIONS)), expected, dispersion)
        hit = claims > 0
        self.severity, self.severity_cov = gamma(levels.matrix(SEVERITY)[rows][hit], capped[hit] / claims[hit], claims[hit])
        self.balance = 1.0
        self.balance = capped.sum() / (self.price(levels, rows) * years).sum()  # collects exactly what was paid

    def severities(self, levels, rows):
        return np.exp(levels.matrix(SEVERITY)[rows] @ self.severity)

    def price(self, levels, rows):
        frequency = np.exp(levels.matrix(FREQUENCY)[rows] @ self.frequency + self.region[levels.region[rows]])
        return self.balance * frequency * self.severities(levels, rows)


def boosting(p: pd.DataFrame, train: np.ndarray, test: np.ndarray, bonus: bool) -> np.ndarray:
    """Claims per year from gradient boosting: the comparison, not the tariff."""
    names = ["DrivAge", "VehAge", "VehPower", "Density", "VehGas", "VehBrand", "Region"] + ["BonusMalus"] * bonus
    x = np.column_stack([pd.factorize(p[c], sort=True)[0] if c in ("VehGas", "VehBrand", "Region") else p[c].to_numpy(dtype=float) for c in names])
    years, claims = p["years"].to_numpy(), p["claims"].to_numpy()
    settings = {"objective": "poisson", "learning_rate": 0.05, "num_leaves": 16, "min_data_in_leaf": 500, "min_sum_hessian_in_leaf": 30, "feature_fraction": 0.8,
                "bagging_fraction": 0.7, "bagging_freq": 1, "seed": SEED, "deterministic": True, "force_row_wise": True, "verbosity": -1}
    data = lgb.Dataset(x[train], claims[train] / years[train], weight=years[train], categorical_feature=[4, 5, 6])
    return lgb.train(settings, data, 400).predict(x[test])


def recorded_bonus(p: pd.DataFrame, levels: Levels) -> sparse.csr_matrix:
    """The bonus exactly as recorded, one column per value with 1,000 policies or more."""
    value = p["BonusMalus"].where(p["BonusMalus"].map(p["BonusMalus"].value_counts()) >= 1000, 0)
    code = pd.factorize(value, sort=True)[0]
    code = (code - pd.Series(code)[value.to_numpy() == 50].iloc[0]) % (code.max() + 1)  # 50 is the reference
    on = np.flatnonzero(code)
    extra = sparse.csr_matrix((np.ones(len(on)), (on, code[on] - 1)), shape=(len(p), code.max()))
    return sparse.hstack([levels.matrix(FREQUENCY), pd.get_dummies(levels.region, drop_first=True, dtype=float).to_numpy(), extra], format="csr")


# ---------------------------------------------------------------- tests

def gini(cost, years, price, weight=None):
    """0: the price does not tell drivers apart. Higher: it sends more of the cost to those who cause it."""
    order = np.argsort(price, kind="stable")
    w = np.ones(len(cost)) if weight is None else weight
    y, c = np.cumsum((years * w)[order]), np.cumsum((cost * w)[order])
    return 1 - 2 * np.trapezoid(c / c[-1], y / y[-1])


def test(p: pd.DataFrame, levels: Levels) -> dict[str, np.ndarray]:
    """Every policy is priced by models that never saw it, nor any other policy identical to it."""
    twins = p.groupby(["VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Density", "Region"], observed=True, sort=False).ngroup().to_numpy()
    fold = np.random.default_rng(SEED).integers(0, FOLDS, twins.max() + 1)[twins]
    claims, years, capped = (p[c].to_numpy() for c in ("claims", "years", "capped"))
    with_bonus = recorded_bonus(p, levels)
    price = {k: np.zeros(len(p)) for k in ("flat", "tariff", "boosting", "tariff_bonus", "boosting_bonus")}
    for k in range(FOLDS):
        train, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        tariff = Tariff(p, levels, train)
        cost = tariff.severities(levels, held)
        price["flat"][held] = capped[train].sum() / years[train].sum()
        price["tariff"][held] = tariff.price(levels, held)
        price["boosting"][held] = boosting(p, train, held, bonus=False) * cost
        price["tariff_bonus"][held] = np.exp(with_bonus[held] @ poisson(with_bonus[train], claims[train], years[train])[0]) * cost
        price["boosting_bonus"][held] = boosting(p, train, held, bonus=True) * cost
    price["twins"] = pd.Series(twins).map(pd.Series(twins).value_counts()).gt(1).mean()
    return price


def tenths(p: pd.DataFrame, price: np.ndarray, share_of_large: float) -> list[dict]:
    """Ten groups with the same insured years, from the cheapest price to the dearest."""
    d = p[["years", "claims", "capped"]].assign(price=price * p["years"]).iloc[np.argsort(price, kind="stable")]
    group = np.minimum((d["years"].cumsum() / d["years"].sum() * 10).astype(int), 9)
    g = d.groupby(group.to_numpy()).sum()
    return [{"price": r.price / r.years * share_of_large, "actual": r.capped / r.years * share_of_large, "claims": int(r.claims), "years": r.years} for r in g.itertuples()]


def compare(p: pd.DataFrame, price: dict, share_of_large: float) -> dict:
    cost, years = p["capped"].to_numpy(), p["years"].to_numpy()
    rng, names = np.random.default_rng(SEED), ["tariff", "boosting", "tariff_bonus", "boosting_bonus"]
    draws = []
    for _ in range(200):  # bootstrap by policy, the same draw for every model
        w = rng.poisson(1.0, len(p)).astype(float)
        draws.append([gini(cost, years, price[k], w) for k in names])
    draws = np.array(draws)
    rows = {"flat": {"gini": 0.0, "low": 0.0, "high": 0.0, "cheapest": None, "dearest": None}}
    for i, k in enumerate(names):
        t = tenths(p, price[k], share_of_large)
        low, high = np.quantile(draws[:, i], [0.025, 0.975])
        rows[k] = {"gini": gini(cost, years, price[k]), "low": low, "high": high, "cheapest": t[0]["actual"], "dearest": t[-1]["actual"]}
    low, high = np.quantile(draws[:, 1] - draws[:, 0], [0.025, 0.975])
    return {"models": rows, "boosting_edge": [low, high]}


def bonus_check(p: pd.DataFrame) -> dict:
    """The bonus should be known before the year starts. These numbers say it was not."""
    ladder = [100]
    while ladder[-1] > 50:  # by law, 5% off after each year without a claim, rounded down, never below 50
        ladder.append(max(50, ladder[-1] * 95 // 100))
    raised = sorted({b * 125 // 100 for b in ladder} - set(ladder))  # where a claim takes you: 25% up
    g = p.groupby("BonusMalus").agg(years=("years", "sum"), claims=("claims", "sum"), policies=("years", "size")).reset_index()
    g = g[(g["years"] >= 400) & (g["BonusMalus"] <= 125)]
    values = [{"bonus": int(r.BonusMalus), "years": r.years, "claims": int(r.claims), "rate": r.claims / r.years,
               "kind": "ladder" if r.BonusMalus in ladder else "raised" if r.BonusMalus in raised else "other"} for r in g.itertuples()]
    just_raised, had_claim = p["BonusMalus"].isin(raised), p["claims"] > 0
    names = ["Up to 3 months", "3 to 6 months", "6 to 9 months", "9 to 12 months", "Full year"]
    observed = pd.cut(p["years"], [0, 0.25, 0.5, 0.75, 0.999, 1], labels=names)
    share = just_raised.groupby([observed, had_claim], observed=True).mean().unstack()
    return {"ladder": ladder, "raised": raised, "values": values,
            "by_time": [{"observed": n, "claim": share.loc[n, True], "none": share.loc[n, False]} for n in names]}


# ---------------------------------------------------------------- output

def factors(p: pd.DataFrame, levels: Levels, tariff: Tariff, on_top: Tariff) -> list[dict]:
    """Each level against its reference: how much it multiplies the price, with a 95% interval."""
    out = []

    def coefficients(model: Tariff):
        f, s, position, where = np.sqrt(np.diag(model.frequency_cov)), np.sqrt(np.diag(model.severity_cov)), 1, {}
        for key in FREQUENCY:
            k = len(levels.labels[key]) - 1
            where[key] = [np.r_[0, model.frequency[position:position + k]], np.r_[0, f[position:position + k] ** 2]]
            position += k
        position = 1
        for key in SEVERITY:
            k = len(levels.labels[key]) - 1
            where[key][0] = where[key][0] + np.r_[0, model.severity[position:position + k]]
            where[key][1] = where[key][1] + np.r_[0, s[position:position + k] ** 2]
            position += k
        return where

    main, top = coefficients(tariff), coefficients(on_top)
    years, claims = p["years"].to_numpy(), p["claims"].to_numpy()
    for key, (name, _, _, original, reference) in FACTORS.items():
        labels, (log, variance), code = levels.labels[key], main[key], levels.code[key]
        natural = original if isinstance(original, list) else list(original.values())
        size, hits = np.bincount(code, years, minlength=len(labels)), np.bincount(code, claims, minlength=len(labels))
        rows = [{"label": l, "x": np.exp(log[i]), "low": np.exp(log[i] - 1.96 * variance[i] ** 0.5), "high": np.exp(log[i] + 1.96 * variance[i] ** 0.5),
                 "bonus_on_top": np.exp(top[key][0][i]), "years": size[i], "claims": int(hits[i])} for i, l in enumerate(labels)]
        out.append({"key": key, "name": name, "reference": reference, "levels": sorted(rows, key=lambda r: natural.index(r["label"]))})
    size, hits = np.bincount(levels.region, years, minlength=len(REGIONS)), np.bincount(levels.region, claims, minlength=len(REGIONS))
    rows = [{"label": n, "x": np.exp(tariff.region[i]), "low": np.exp(tariff.region[i] - 1.96 * tariff.region_se[i]), "high": np.exp(tariff.region[i] + 1.96 * tariff.region_se[i]),
             "bonus_on_top": np.exp(on_top.region[i]), "years": size[i], "claims": int(hits[i]), "trust": tariff.trust[i]} for i, n in enumerate(REGIONS.values())]
    out.insert(3, {"key": "region", "name": "Region", "reference": "country average", "levels": sorted(rows, key=lambda r: -r["x"])})
    return out


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return float(f"{value:.8g}") if isinstance(value, (float, np.floating)) else value


def main() -> None:
    raw, claims = load()
    p, ledger = clean(raw, claims)
    levels, everyone = Levels(p), np.arange(len(p))
    tariff, on_top = Tariff(p, levels, everyone), Tariff(p, levels, everyone, bonus_on_top=True)
    large = p["paid"].sum() / p["capped"].sum()  # what the capped price needs to pay for the large claims too

    collected = (tariff.price(levels, everyone) * p["years"]).sum() * large
    assert abs(collected / p["paid"].sum() - 1) < 1e-9, "the tariff does not collect what was paid"

    price = test(p, levels)
    table = factors(p, levels, tariff, on_top)
    raw_price = ledger["raw"]["claims"] / ledger["raw"]["years"] * ledger["raw"]["paid"] / ledger["raw"]["amounts"]
    hits = p["claims"] > 0
    data = {
        "ledger": ledger, "factors": table, "tenths": tenths(p, price["tariff"], large), **compare(p, price, large), "bonus": bonus_check(p),
        "base": tariff.balance * np.exp(tariff.frequency[0] + tariff.severity[0]) * large, "base_frequency": np.exp(tariff.frequency[0]), "large": large, "cap": CAP,
        "severity": {k: [float(v) for v in np.exp(np.r_[0, part])] for k, part in zip(SEVERITY, np.split(tariff.severity[1:], [len(levels.labels["age"]) - 1]))},
        "severity_labels": {k: levels.labels[k] for k in SEVERITY},
        "average": p["paid"].sum() / p["years"].sum(), "raw_price": raw_price, "frequency": p["claims"].sum() / p["years"].sum(), "cost": p["paid"].sum() / p["claims"].sum(),
        "twins": price["twins"], "holders": int(hits.sum()),
    }

    lines = ["factor,level,times,low_95,high_95,times_if_bonus_is_applied_on_top,insured_years,claims"]
    lines += [f'{f["name"]},"{r["label"]}",{r["x"]:.3f},{r["low"]:.3f},{r["high"]:.3f},{r["bonus_on_top"]:.3f},{r["years"]:.0f},{r["claims"]}' for f in table for r in f["levels"]]
    (HERE / "tariff.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = json.dumps(rounded(data), separators=(",", ":"), ensure_ascii=False)
    (HERE / "dashboard" / "data.json").write_text(payload, encoding="utf-8")
    template = HERE / "dashboard" / "template.html"
    if template.exists():  # one file, no server and no outside requests
        fonts = "".join(f'@font-face{{font-family:"IBM Plex Sans";font-weight:{f.stem[-3:]};font-display:block;src:url(data:font/woff2;base64,{base64.b64encode(f.read_bytes()).decode()}) format("woff2")}}'
                        for f in sorted((HERE / "dashboard" / "fonts").glob("*.woff2")))
        page = template.read_text(encoding="utf-8").replace("/*FONTS*/", fonts).replace("/*DATA*/null", payload.replace("</", "<\\/"))
        (HERE / "dashboard" / "index.html").write_text(page, encoding="utf-8")

    k = ledger["kept"]
    print(f"{k['policies']:,} policies, {k['years']:,.0f} years, {k['claims']:,} claims, {k['paid']:,.0f} euros; all checks passed")
    print(f"average price {data['average']:.2f} euros a year; multiplying the two averages of the raw file gives {raw_price:.2f}")
    for name, m in data["models"].items():
        print(f"  {name:15s} gini {m['gini']:.3f}" + (f" ({m['low']:.3f} to {m['high']:.3f}), cheapest tenth {m['cheapest']:.0f}, dearest {m['dearest']:.0f}" if m["dearest"] else ""))


if __name__ == "__main__":
    main()
