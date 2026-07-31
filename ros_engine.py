"""
ros_engine.py  -  ROS as a sell-through PERCENTAGE (0-100%).

ROS% = sales / inventory * 100 , where inventory comes from PO INVOICE_QUANTITY.

Three buckets (agreed rule set):
  1. total inventory = 0            -> EXCLUDED (re-enters when a new PO lands)
  2. sold > delivered (data gap)    -> 100% + supply_constrained flag + shortfall ratio
  3. otherwise                      -> sold / inventory * 100

Three variants at TWO levels (style, style x size), matched denominators:
  ROS_last2     - last 2 complete months
  ROS_overall   - cumulative total sold / total delivered
  ROS_weighted  - recency weighted 5-4-3-2-1
"""
import numpy as np, pandas as pd
import config as C
from logger import log, stage

RECENCY = [5, 4, 3, 3, 2, 2, 1]      # newest first; anything older = 1

def _weights(months):
    """months: sorted ascending list of Periods. Returns {period: weight}."""
    w = {}
    for i, m in enumerate(reversed(list(months))):
        w[m] = RECENCY[i] if i < len(RECENCY) else 1
    return w

def po_with_dates(PO):
    """Dates are now resolved once in data_loader.resolve_po_dates(), so this just
    reads what is already there (and resolves only if handed a raw frame)."""
    p = PO.copy()
    if "date_used" not in p.columns:
        import data_loader
        p = data_loader.resolve_po_dates(p)
    if "golive" not in p.columns or p["golive"].isna().all():
        p["golive"] = p["date_used"] + pd.Timedelta(days=C.GOLIVE_LAG)
    p["ym_gl"] = p["golive"].dt.to_period("M")
    return p[p["ym_gl"].notna() & p["Qty"].notna()].copy()

def _build(po, sa, keys):
    """Core ROS build for one level (keys = ['Style'] or ['Style','Size'])."""
    dl = po.groupby(keys + ["ym_gl"])["Qty"].sum().rename("delivered")
    dl.index = dl.index.set_names(keys + ["ym"])
    sd = sa.groupby(keys + ["ym"])["Qty"].sum().rename("sold")
    g = pd.concat([dl, sd], axis=1).fillna(0).reset_index().sort_values(keys + ["ym"])
    if g.empty: return pd.DataFrame()

    months = sorted(sa["ym"].dropna().unique())
    W = _weights(months)
    last2 = months[-2:] if len(months) >= 2 else months

    out = []
    for k, grp in g.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        grp = grp.sort_values("ym")
        # monthly reconstruction with inventory floored at 0 (ROS can never be negative)
        opening = 0.0; rows = []
        for _, r in grp.iterrows():
            op = opening + r["delivered"]
            cl = max(op - r["sold"], 0.0)
            avg = (op + cl) / 2
            ros = (r["sold"] / avg * 100) if avg > 0 else np.nan
            rows.append({"ym": r["ym"], "delivered": r["delivered"], "sold": r["sold"],
                         "opening": op, "closing": cl, "avg_inv": avg, "ros": ros})
            opening = cl
        M = pd.DataFrame(rows)
        tot_sold = M["sold"].sum(); tot_dlv = M["delivered"].sum()

        # ---- bucket rule ----
        if tot_dlv <= 0:
            bucket = "excluded"; shortfall = np.nan
            r_last2 = r_over = r_wtd = np.nan
        elif tot_sold > tot_dlv:
            bucket = "supply_constrained"; shortfall = round(tot_sold / tot_dlv, 2)
            r_last2 = r_over = r_wtd = 100.0
        else:
            bucket = "normal"; shortfall = np.nan
            r_over = tot_sold / tot_dlv * 100
            v = M[M["avg_inv"] > 0]
            l2 = v[v["ym"].isin(last2)]
            r_last2 = (l2["sold"].sum() / l2["avg_inv"].sum() * 100) if l2["avg_inv"].sum() > 0 else np.nan
            if len(v):
                wts = v["ym"].map(W).fillna(1)
                r_wtd = float(np.average(v["ros"].clip(upper=100), weights=wts))
            else:
                r_wtd = np.nan

        row = {c: val for c, val in zip(keys, k)}
        row.update({
            "total_sales": tot_sold, "total_inventory": tot_dlv,
            "bucket": bucket, "supply_shortfall": shortfall,
            "ROS_last2": r_last2, "ROS_overall": r_over, "ROS_weighted": r_wtd,
            "months_live": len(M),
        })
        for _, r in M.iterrows():
            ym = str(r["ym"])
            row[f"sold_{ym}"] = r["sold"]; row[f"inv_{ym}"] = round(r["avg_inv"], 1)
        out.append(row)

    D = pd.DataFrame(out)
    for c in ["ROS_last2", "ROS_overall", "ROS_weighted"]:
        D[c] = D[c].clip(upper=100).round(1)
    return D

def compute_ros(PO, SALES):
    """Returns (style_level, stylesize_level) DataFrames."""
    stage("ROS (sell-through %)")
    po = po_with_dates(PO)
    sa = SALES[SALES["Qty"] > 0].copy()
    ST = _build(po, sa, ["Style"])
    SS = _build(po, sa, ["Style", "Size"])
    n_ex = int((SS["bucket"] == "excluded").sum()) if len(SS) else 0
    n_sc = int((SS["bucket"] == "supply_constrained").sum()) if len(SS) else 0
    n_no = int((SS["bucket"] == "normal").sum()) if len(SS) else 0
    real = int((~po["date_is_fallback"]).sum()) if "date_is_fallback" in po.columns else len(po)
    weak = len(po) - real
    log(f"ROS: style {len(ST)}, style-size {len(SS)} "
        f"(normal {n_no}, supply-constrained {n_sc}, excluded {n_ex}); "
        f"PO dates: {real:,} on real delivery dates, {weak:,} on fallbacks")
    return ST, SS

def ros_map(ST):
    """style -> weighted ROS% for scoring. Excluded styles get NaN (dropped later)."""
    d = ST[ST["bucket"] != "excluded"]
    return d.set_index("Style")["ROS_weighted"]
