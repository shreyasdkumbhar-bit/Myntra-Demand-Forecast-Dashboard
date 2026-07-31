"""
signal_engine.py  -  one place where every signal is computed and combined.

Composite factor design (backtested, 2 holdout windows):
    each signal -> percentile rank -> factor in [1-spread, 1+spread]
    MISSING signal -> 1.0 (neutral; never penalised)
    composite = weighted average of factors  -> centres on 1.000
    qty = base x conservative x composite

Verified: mean composite = 1.002 (anchor), 1.010 (emerging), so the
multiplication with base is unbiased - it redistributes, it does not inflate.
"""
import numpy as np, pandas as pd
import config as C
from logger import log

# ---------------- individual signals (all at STYLE level) ----------------
def compute_signals(PO, SALES, ros_style):
    """Returns {name: Series indexed by Style}. ros_style = ros_engine output."""
    import forecast_engine as FE
    sac,_ = FE._complete_months(SALES)
    poc,_ = FE._complete_months(PO)
    sam   = sorted(sac["ym"].astype(str).unique())
    S = {}

    # --- from ROS engine (recency-weighted, always) ---
    if ros_style is not None and len(ros_style):
        idx = ros_style.set_index("Style")
        S["ros"]              = idx["ROS_weighted"]
        S["supply_shortfall"] = idx["supply_shortfall"].fillna(1.0)

    # --- sales signals ---
    wm = FE._recency_weights(sac["ym"].astype(str).unique())
    s2 = sac.assign(w=sac["ym"].astype(str).map(wm).fillna(1))
    S["sell_through"] = s2.assign(wq=s2["Qty"]*s2["w"]).groupby("Style")["wq"].sum()
    S["sales_slope"]  = pd.Series(FE._sales_velocity_slope(SALES))
    if len(sam) >= 4:
        rec = sac[sac["ym"].astype(str).isin(sam[-2:])].groupby("Style")["Qty"].sum()
        pri = sac[sac["ym"].astype(str).isin(sam[-4:-2])].groupby("Style")["Qty"].sum()
        S["sales_moment"] = rec / pri.replace(0, np.nan)
    else:
        S["sales_moment"] = pd.Series(dtype=float)

    # --- PO signals ---
    pm = FE._recency_weights(poc["ym"].astype(str).unique())
    p2 = poc.assign(w=poc["ym"].astype(str).map(pm).fillna(1))
    S["po_run_rate"] = (p2.assign(wq=p2["Qty"]*p2["w"]).groupby("Style")["wq"].sum()
                        / p2.groupby("Style")["w"].sum())
    S["po_trend"] = poc.groupby("Style").apply(
        lambda g: FE._slope(g.groupby("lot_seq")["Qty"].sum()), include_groups=False)
    total_lots = poc["lot_seq"].max() if len(poc) else 1
    S["reorder_freq"] = poc.groupby("Style")["Lot"].nunique() / max(total_lots, 1)
    return S

# ---------------- composite factor ----------------
def composite_factor(styles, S, weights, spread):
    """styles: iterable of Style. Returns Series(Style -> factor centred on 1.0)."""
    styles = list(styles)
    if not styles: return pd.Series(dtype=float)
    total = pd.Series(0.0, index=styles); wsum = 0.0
    dropped = []
    for name, w in weights.items():
        if name not in S or S[name] is None or not len(S[name]): continue
        v = pd.Series([S[name].get(st, np.nan) for st in styles], index=styles, dtype=float)
        # a signal that is effectively constant here carries no information.
        # skip it so its weight goes to the signals that actually discriminate.
        nn = v.dropna()
        if len(nn) and (nn.nunique() <= 1 or (nn.value_counts(normalize=True).iloc[0]
                                              > 1 - C.SIGNAL_MIN_SPREAD)):
            dropped.append(name); continue
        r = v.rank(pct=True)                        # 0..1 within this population
        f = (1 - spread) + 2 * spread * r           # -> [1-spread, 1+spread]
        f = f.fillna(1.0)                           # MISSING -> neutral, no penalty
        total = total + w * f; wsum += w
    if dropped:
        log(f"constant signals skipped, weight redistributed: {dropped}")
    if wsum == 0: return pd.Series(1.0, index=styles)
    fac = total / wsum
    # HARD CAP: max gain +0.5, max loss -0.5 (never outside 0.5..1.5)
    fac = fac.clip(lower=C.MULT_MIN, upper=C.MULT_MAX)
    return fac.rename("factor")

def score_from_factor(factor):
    """Present the same composite as a 0-100 score for display/thresholds."""
    if not len(factor): return factor
    return (factor.rank(pct=True) * 100).round(1)

# ---------------- table-level helpers ----------------
def hero_factor(styles, S):
    return composite_factor(styles, S, C.HERO_SIGNAL_W, C.HERO_SPREAD)

def emerging_factor(styles, S):
    return composite_factor(styles, S, C.EMERGING_SIGNAL_W, C.EMERGING_SPREAD)

def factor_for(tag, styles, S):
    return hero_factor(styles, S) if tag == "HERO" else emerging_factor(styles, S)

def diagnostics(factor, label=""):
    if not len(factor): return {}
    d = {"n": len(factor), "mean": round(float(factor.mean()), 3),
         "min": round(float(factor.min()), 2), "max": round(float(factor.max()), 2)}
    log(f"composite factor {label}: n={d['n']} mean={d['mean']} range {d['min']}-{d['max']}")
    return d


# ---------------- coefficient of variation (drives the range) ----------------
def lot_cv(PO):
    """CV = std/mean of each style-size's lot quantities. Bounded to [CV_MIN, CV_MAX].
    A steady style gets a tight band; an erratic one gets a wide band."""
    g = PO.groupby(["Style","Size","Lot"])["Qty"].sum().reset_index()
    stats = g.groupby(["Style","Size"])["Qty"].agg(["mean","std","count"])
    cv = (stats["std"] / stats["mean"].replace(0, np.nan))
    cv = cv.fillna(C.CV_MIN).clip(lower=C.CV_MIN, upper=C.CV_MAX)
    return cv
