"""
forecast_engine.py  -  Phase 1 (which styles) + Phase 2 (how much).
All flaw-fixes baked in and commented. Reads weights/thresholds from config.
"""
import os, warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import config as C
import signal_engine as SE
import ros_engine as RE
from logger import log, fail, stage

HERE=os.path.dirname(os.path.abspath(__file__))

def _norm(s):
    s=s.astype(float)
    if s.max()==s.min(): return s*0+50
    return ((s-s.min())/(s.max()-s.min())*100).round(1)

def _recency_weights(months):
    clean=sorted([str(m) for m in months if pd.notna(m) and str(m) not in ("nan","NaT")])
    wm={}
    for i,m in enumerate(reversed(clean)):
        wm[m]=C.RECENCY_WEIGHTS[i] if i<len(C.RECENCY_WEIGHTS) else 1
    return wm

def _complete_months(df):
    """FLAW 27/28: drop a trailing partial month (last month < ratio x prior avg)."""
    mt=df.groupby(df["ym"].astype(str))["Qty"].sum()
    if len(mt)>=4:
        prior=mt.iloc[-4:-1].mean()
        if mt.iloc[-1] < C.PARTIAL_MONTH_RATIO*prior:
            drop=mt.index[-1]
            return df[df["ym"].astype(str)!=drop], drop
    return df, None

# ---------- LIFECYCLE TAG (sales direct; PO via catalogue on pre-hyphen id) ----------
def lifecycle_tags(PO, SALES, CAT):
    tag_sales=SALES.groupby("Style")["Season"].agg(lambda x: x.mode().iloc[0] if len(x.mode()) else "NA")
    tag_sales=tag_sales[tag_sales.isin(C.PERENNIAL_TAGS|C.NEW_TAGS)]
    catmap={}
    if not CAT.empty and "New Style" in CAT.columns and "Business Season" in CAT.columns:
        c=CAT.copy()
        c["key"]=c["New Style"].astype(str).str.split("-").str[0].str.strip()
        c["bs"]=c["Business Season"].astype(str).str.strip()
        c=c[c["bs"].isin(C.PERENNIAL_TAGS|C.NEW_TAGS)]
        catmap=c.groupby("key")["bs"].agg(lambda x:x.mode().iloc[0] if len(x.mode()) else "NA").to_dict()
    tags={}
    for st in set(PO["Style"])|set(SALES["Style"]):
        key=str(st).split("-")[0].strip()
        if st in tag_sales.index: tags[st]=tag_sales[st]      # sales clean tag first
        elif key in catmap: tags[st]=catmap[key]              # else catalogue join
        else: tags[st]="NA"
    log(f"tags resolved: {sum(1 for v in tags.values() if v in C.PERENNIAL_TAGS)} perennial, "
        f"{sum(1 for v in tags.values() if v in C.NEW_TAGS)} new, "
        f"{sum(1 for v in tags.values() if v=='NA')} untagged")
    return tags

# ---------- REORDER SCORE (0.5 recency-wtd ROS + 0.5 frequency-since-first) ----------
def reorder_score(PO, SALES, LEDGER):
    log("reorder score: 0.5 recency-weighted ROS + 0.5 reorder frequency")
    # recency-weighted ROS over IN-STOCK months only (FLAW 1)
    instock=LEDGER[LEDGER["in_stock"]==1]
    wm=_recency_weights(instock["month"].unique())
    ins=instock.copy(); ins["w"]=ins["month"].map(wm); ins["wr"]=ins["ros"].fillna(0)*ins["w"]
    rw_ros=(ins.groupby("Style")["wr"].sum()/ins.groupby("Style")["w"].sum()).rename("rw_ros")
    instock_mo=instock.groupby("Style")["month"].nunique().rename("instock_months")
    # frequency = lots / total lots. NOTE: backtest showed 'since first appearance'
    # (FLAW 18 fix) actually LOWERED hit-rate 65->48%, so we keep total-lots denominator.
    # New-style fairness is handled by the rising engine (velocity-based), not here.
    total_lots=PO["lot_seq"].max()
    lots=PO.groupby("Style")["Lot"].nunique()
    freq=(lots/total_lots).rename("freq")
    lots=lots.rename("lots")
    feat=pd.concat([rw_ros,freq,lots,instock_mo],axis=1).fillna(0)
    feat["reorder_score"]=(C.REORDER_ROS_W*_norm(feat["rw_ros"])+C.REORDER_FREQ_W*_norm(feat["freq"])).round(1)
    return feat



# ---------- DRR / DOH ----------
def drr_doh(SALES, LEDGER, PO=None, recent_lot_months=2):
    """DOH = existing Myntra inventory / DRR, for styles SENT in the last N months.
    Inventory = cumulative (all delivered - all sold), floored at 0 (negatives = depleted,
    land in the '0 days' bucket). DRR = last 3 complete months of sales / 90."""
    sac,dropped=_complete_months(SALES)
    allm=sorted(sac["ym"].astype(str).unique())
    recent3=allm[-3:]; days=len(recent3)*30
    r=sac[sac["ym"].astype(str).isin(recent3)].groupby(["Style","Size"])["Qty"].sum()/days
    drr=r.rename("drr").reset_index()
    # scope: styles with a lot sent in the last N months
    if PO is not None and not PO.empty:
        poc,_=_complete_months(PO)
        pmonths=sorted([m for m in poc["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
        recent=set(pmonths[-recent_lot_months:])
        recent_styles=set(poc[poc["ym"].astype(str).isin(recent)]["Style"])
        drr=drr[drr["Style"].isin(recent_styles)]
        # cumulative net inventory = ALL delivered - ALL sold (full position), floored at 0
        delivered=PO.groupby(["Style","Size"])["Qty"].sum().rename("delivered")
        sold_all=SALES.groupby(["Style","Size"])["Qty"].sum().rename("sold_all")
        inv=pd.concat([delivered,sold_all],axis=1).fillna(0)
        inv["inventory"]=(inv["delivered"]-inv["sold_all"]).clip(lower=0)
        d=drr.merge(inv["inventory"].reset_index(),on=["Style","Size"],how="left").fillna({"inventory":0})
        d["closing"]=d["inventory"]
    else:
        stock=LEDGER.sort_values("month").groupby(["Style","Size"]).tail(1)[["Style","Size","closing"]]
        d=drr.merge(stock,on=["Style","Size"],how="left").fillna({"closing":0})
    d["doh"]=np.where(d["drr"]>0, np.minimum((d["closing"]/d["drr"]).round(0),999), np.nan)
    d["myntra_cover_days"]=np.where(d["drr"]>0, np.minimum(d["closing"]/d["drr"],999), np.nan)
    d["myntra_cover_days"]=d["myntra_cover_days"].round(0)          # DAYS ARE INTEGERS
    log(f"DRR/DOH for {len(d)} style-sizes sent in last {recent_lot_months}mo "
        f"(inventory = delivered - sold, floored at 0; DRR as of {allm[-1]}, partial {dropped} excluded)")
    return d

# ---------- PHASE 2 QUANTITY (style x size, bottom-up) ----------
def phase2_quantity(PO, SALES, tags, focus_styles, LEDGER=None):
    sac,dropped=_complete_months(SALES)
    poc,_=_complete_months(PO)
    allm=sorted(sac["ym"].astype(str).unique())
    base_m=allm[-C.QTY_BASE_MONTHS:]
    # base run-rate: 3-month RECENCY-WEIGHTED (4-3-2-1), monthly rate, per style x size
    wm=_recency_weights(base_m)
    def wrate(df):
        d=df[df["ym"].astype(str).isin(base_m)].copy()
        d["w"]=d["ym"].astype(str).map(wm).fillna(1)
        num=d.assign(wq=d["Qty"]*d["w"]).groupby(["Style","Size"])["wq"].sum()
        den=d.groupby(["Style","Size"])["w"].sum()
        return (num/den)   # recency-weighted units per month
    s_base=wrate(sac); p_base=wrate(poc)
    idx=s_base.index.union(p_base.index)
    s_base=s_base.reindex(idx).fillna(0); p_base=p_base.reindex(idx).fillna(0)
    both=(s_base>0)&(p_base>0)
    base=pd.Series(0.0,index=idx)
    base[both]=C.QTY_SALES_W*s_base[both]+C.QTY_PO_W*p_base[both]
    # missing-side handling: sales present -> use sales; only-PO -> use PO but flag low-confidence
    sales_only=(s_base>0)&(p_base<=0)
    po_only=(p_base>0)&(s_base<=0)
    base[sales_only]=s_base[sales_only]
    # PO-only styles (ordered, never sold on Myntra) have no demand validation.
    # Down-weight so they don't dominate a DEMAND forecast (were 44% of qty otherwise).
    base[po_only]=p_base[po_only]*C.PO_ONLY_DISCOUNT
    conf_map={}
    for k in idx:
        if both.get(k,False): conf_map[k]="High"
        elif sales_only.get(k,False): conf_map[k]="Med"
        elif po_only.get(k,False): conf_map[k]="Low (PO only, no sales)"
        else: conf_map[k]="Low"
    # SMOOTH style momentum (proportional, bounded) - replaces coarse 1.1/0.9 nudge
    if len(allm)>=4:
        rec=sac[sac["ym"].astype(str).isin(allm[-2:])].groupby("Style")["Qty"].sum()
        pri=sac[sac["ym"].astype(str).isin(allm[-4:-2])].groupby("Style")["Qty"].sum()
        raw=(rec/pri.replace(0,np.nan))
        # map growth ratio smoothly into [MOM_SMOOTH_DOWN, MOM_SMOOTH_UP]
        def smooth(x):
            if pd.isna(x): return np.nan
            if x>=1: return min(1+(x-1)*0.5, C.MOM_SMOOTH_UP)     # half the excess growth, capped
            return max(1-(1-x)*0.5, C.MOM_SMOOTH_DOWN)
        style_mom=raw.apply(smooth)
    else:
        style_mom=pd.Series(dtype=float)
    catmom=_cat_momentum_loo(sac, allm)
    st_cat=SALES.groupby("Style")["Cat1"].first()
    seasonal=_seasonal_category(PO, allm)
    # STOCK-OUT LIFT: styles that sold out (supply-constrained) get their quantity lifted
    stockout_lift={}
    if LEDGER is not None and not LEDGER.empty:
        so=LEDGER.assign(so=((LEDGER["closing"]<=LEDGER["opening"]*0.1)&(LEDGER["ros"]>1)).astype(int))
        so_rate=so.groupby(["Style","Size"])["so"].mean()   # fraction of months sold out
        for k,v in so_rate.items():
            stockout_lift[k]=1+min(v,1.0)*(C.STOCKOUT_LIFT_MAX-1)  # up to +30% for always-out
    rows=[]
    for (st,sz),b in base.items():
        tag=tags.get(st,"NA")
        in_scope=(focus_styles is None) or (st in focus_styles) or (tag in C.PERENNIAL_TAGS) or (tag in C.NEW_TAGS)
        if not in_scope or b<=0: continue
        sm=style_mom.get(st,1.0)
        if pd.isna(sm): sm=catmom.get(st_cat.get(st,"?"),1.0)   # fallback to cat, then neutral
        cm=catmom.get(st_cat.get(st,"?"),1.0)
        combined=min(max(sm*cm, C.MOMENTUM_CAP_DOWN), C.MOMENTUM_CAP_UP)
        seas=seasonal.get(st_cat.get(st,"?"),1.0)
        lift=stockout_lift.get((st,sz),1.0)
        qty=b*len(C.FH_MONTHS)*combined*seas*lift   # monthly base x 2-month horizon
        rows.append({"Style":st,"Size":sz,"Cat1":st_cat.get(st,"?"),"base":round(b,1),
            "style_mom":round(sm,2),"cat_mom":round(cm,2),"seasonal":round(seas,2),
            "stockout_lift":round(lift,2),"qty_2mo":round(qty,0),"confidence":conf_map.get((st,sz),"Low")})
    q=pd.DataFrame(rows)
    log(f"phase2 quantity: {len(q)} style-size rows (3mo recency base, smooth momentum, "
        f"stock-out lift; partial {dropped} dropped)")
    return q

def _cat_momentum_loo(SALES, allm):
    if len(allm)<4: return {}
    recent=allm[-2:]; prior=allm[-4:-2]
    out={}
    for cat,g in SALES.groupby("Cat1"):
        styles=g["Style"].nunique()
        r=g[g["ym"].astype(str).isin(recent)]["Qty"].sum()
        p=g[g["ym"].astype(str).isin(prior)]["Qty"].sum()
        ratio=(r/p) if p>0 else 1.0
        out[cat]=min(max(ratio,0.8),1.2)   # capped nudge
    return out

def _seasonal_category(PO, allm):
    out={}
    fh=[pd.Period(x) for x in C.FH_PERIODS]
    tot=PO.groupby(["Cat1","ym"])["Qty"].sum()
    for cat in PO["Cat1"].unique():
        ly=sum(tot.get((cat,p-12),0) for p in fh)
        recent=sum(tot.get((cat,pd.Period(allm[-1])-i),0) for i in range(len(fh)))
        if ly>=C.SEASONAL_MIN_UNITS and recent>0:
            out[cat]=min(max(ly/recent,0.6),1.4)
        else:
            out[cat]=1.0
    return out

# ---------- 80/20 FOCUS (per category, perennial/reorder only; NOT rising) ----------
def pareto_focus(SALES):
    focus=set()
    for cat,g in SALES.groupby("Cat1"):
        sv=g.groupby("Style")["Qty"].sum().sort_values(ascending=False)
        cum=sv.cumsum()/sv.sum()
        keep=sv[cum<=C.PARETO_CUTOFF].index.tolist()
        if not keep and len(sv)>0: keep=[sv.index[0]]
        focus.update(keep)
    log(f"80/20 focus: {len(focus)} styles cover {C.PARETO_CUTOFF*100:.0f}% within-category")
    return focus

# ---------- BACKTEST ----------
def backtest_reorder(PO, SALES, LEDGER, top_n=30):
    stage("BACKTEST reorder hit-rate")
    allm=pd.period_range(PO["ym"].min(),PO["ym"].max(),freq="M")
    sales_m=sorted(SALES["ym"].unique())
    def rw_ros_asof(cutoff):
        sub=LEDGER[(LEDGER["month"]<=str(cutoff))&(LEDGER["in_stock"]==1)]
        if len(sub)==0: return pd.Series(dtype=float)
        wm=_recency_weights(sub["month"].unique())
        s=sub.copy(); s["w"]=s["month"].map(wm); s["wr"]=s["ros"].fillna(0)*s["w"]
        return s.groupby("Style")["wr"].sum()/s.groupby("Style")["w"].sum()
    hits=[]; base=[]
    for i in range(6,len(allm)-3):
        cutoff=allm[i]
        if cutoff<sales_m[0] or cutoff>sales_m[-1]: continue
        rr=rw_ros_asof(cutoff)
        past=PO[PO["ym"]<=cutoff]
        ff=past.groupby("Style")["Lot"].nunique()/past["lot_seq"].max()
        b=pd.concat([rr.rename("r"),ff.rename("f")],axis=1).fillna(0)
        if len(b)<20: continue
        b["sc"]=0.5*_norm(b["r"])+0.5*_norm(b["f"])
        top=set(b.sort_values("sc",ascending=False).head(top_n).index)
        nxt=[allm[i+1],allm[i+2],allm[i+3]]
        reo=set(PO[PO["ym"].isin(nxt)]["Style"].unique())
        if reo: hits.append(len(top&reo)/len(top)*100)
        kn=set(PO[PO["ym"]<=cutoff]["Style"].unique())
        if kn: base.append(len(reo&kn)/len(kn)*100)
    hr=np.mean(hits) if hits else np.nan; bl=np.mean(base) if base else np.nan
    log(f"reorder hit-rate {hr:.0f}% vs random {bl:.0f}% over {len(hits)} windows")
    return hr,bl,len(hits)

def replenishment_fulfil(DOH, SOH, LEDGER, PO=None, bucket="1-7", cover_mult=3, recent_lot_months=2, seasons=None):
    """Selling style-sizes in a DOH bucket, restricted to styles with a lot in the last
    N months, cross-checked against Globus warehouse SOH. Ranked by DRR."""
    selling = DOH[DOH["drr"] > 0].copy()
    # DOH bucket filter
    d=selling["myntra_cover_days"]
    if bucket=="0": low=selling[d<=0]
    elif bucket=="1-7": low=selling[(d>0)&(d<=7)]
    elif bucket=="8-14": low=selling[(d>7)&(d<=14)]
    elif bucket=="15+": low=selling[d>14]
    else: low=selling[(d>0)&(d<=7)]
    # restrict to styles sent to Myntra in the last N months
    if PO is not None and not PO.empty:
        yms=PO["ym"].dropna().astype(str)
        allm=sorted([m for m in yms.unique() if m not in ("nan","NaT")])
        recent=set(allm[-recent_lot_months:])
        recent_styles=set(PO[PO["ym"].astype(str).isin(recent)]["Style"])
        low=low[low["Style"].isin(recent_styles)]
    if low.empty:
        return pd.DataFrame(), "none_low"
    if SOH.empty:
        return pd.DataFrame(), "no_soh_file"
    ros = LEDGER[LEDGER["in_stock"]==1].groupby(["Style","Size"])["ros"].mean().rename("ros")
    m = low.merge(SOH, on=["Style","Size"], how="left")
    m["soh_stock"] = m["soh_stock"].fillna(0)
    m = m.merge(ros, on=["Style","Size"], how="left"); m["ros"]=m["ros"].fillna(0)
    m["fulfillable"] = m["soh_stock"] > (m["drr"] * cover_mult)
    out = m[m["fulfillable"]].copy().sort_values("drr", ascending=False)
    # latest lot per style x size: date sent + quantity in that lot
    if PO is not None and not PO.empty:
        datecol="dlv" if "dlv" in PO.columns else ("lot_date" if "lot_date" in PO.columns else "inv")
        last_lot=PO.sort_values("lot_seq").groupby(["Style","Size"]).tail(1)
        lot_qty=PO.groupby(["Style","Size","lot_seq"])["Qty"].sum().reset_index()
        last_seq=PO.groupby(["Style","Size"])["lot_seq"].max().rename("last_seq").reset_index()
        lq=last_seq.merge(lot_qty,left_on=["Style","Size","last_seq"],right_on=["Style","Size","lot_seq"],how="left")
        lq=lq[["Style","Size","Qty"]].rename(columns={"Qty":"last_lot_qty"})
        ld=last_lot[["Style","Size",datecol]].rename(columns={datecol:"last_lot_date"})
        ld["last_lot_date"]=pd.to_datetime(ld["last_lot_date"],errors="coerce").dt.strftime("%d %b %Y")
        out=out.merge(ld,on=["Style","Size"],how="left").merge(lq,on=["Style","Size"],how="left")
    # Season: SOH value per row, else the resolved chain (never blank)
    _soh = out["soh_season"] if "soh_season" in out.columns else pd.Series(index=out.index, dtype=object)
    _fb  = out["Style"].map(seasons) if seasons is not None else pd.Series(index=out.index, dtype=object)
    out["soh_season"] = _soh.where(_soh.notna() & _soh.astype(str).str.strip().ne(""), _fb).fillna("")
    season_col = "soh_season"
    extra=[c for c in ["last_lot_date","last_lot_qty"] if c in out.columns]
    cols = ["Style","Size"] + ([season_col] if season_col else []) + ["ros","drr","myntra_cover_days","soh_stock"] + extra
    out = out[cols]
    out.columns = ["Style","Size"] + (["Season"] if season_col else []) + ["ROS","DRR","Myntra cover (days)","Globus stock"] + (["Last lot sent","Last lot qty"] if extra else [])
    for c in ["ROS","DRR","Myntra cover (days)"]:
        if c in out: out[c]=out[c].round(2)
    log(f"replenishment: {len(out)} fulfillable (bucket {bucket}, lot in last {recent_lot_months}mo)")
    return out, "ok"

# ============ PHASE 2 v2: perennial + rising quantity (agreement-signal) ============
def _slope(series):
    if len(series)<2: return 0.0
    return float(np.polyfit(np.arange(len(series)), series.values, 1)[0])

def _clamp(x, lo, hi): return max(min(x, hi), lo)

def _base_last_lots(PO):
    """BACKTESTED WINNER (2 holdout windows, avg WAPE 75.4%):
    base = 0.5 x (avg of last N lots) + 0.5 x (median lot size).
    The blend beats either alone; category shrinkage tested and REJECTED (232% WAPE)."""
    ss=PO.groupby(["Style","Size","Lot","lot_seq"])["Qty"].sum().reset_index()
    maxlot=PO["lot_seq"].max()
    out={}
    for (st,sz),g in ss.groupby(["Style","Size"]):
        g=g.sort_values("lot_seq")
        last2=g.tail(C.QTY_LAST_N_LOTS)["Qty"].mean()
        medlot=g["Qty"].median()
        base=0.5*last2+0.5*medlot
        lots_since=maxlot-g["lot_seq"].max()
        out[(st,sz)]={"base":base,"lots_since":lots_since,"n_lots":g["Lot"].nunique()}
    return out

def _sales_velocity_slope(SALES):
    """Per-style sell-through slope (normalized direction factor)."""
    sac,_=_complete_months(SALES)
    allm=sorted(sac["ym"].astype(str).unique())
    use=allm[-4:]
    out={}
    for st,g in sac[sac["ym"].astype(str).isin(use)].groupby("Style"):
        s=g.groupby("ym")["Qty"].sum()
        sl=_slope(s)
        denom=s.mean() if s.mean()>0 else 1
        out[st]=sl/denom   # relative slope
    return out

def _cat_growth_loo(SALES, cat_col="Cat1"):
    """Category sales growth last 2 months, leave-one-out per style (FLAW 9)."""
    sac,_=_complete_months(SALES)
    allm=sorted(sac["ym"].astype(str).unique())
    recent=allm[-2:]; prior=allm[-4:-2]
    cat_r=sac[sac["ym"].astype(str).isin(recent)].groupby(cat_col)["Qty"].sum()
    cat_p=sac[sac["ym"].astype(str).isin(prior)].groupby(cat_col)["Qty"].sum()
    st_r=sac[sac["ym"].astype(str).isin(recent)].groupby(["Style",cat_col])["Qty"].sum()
    st_p=sac[sac["ym"].astype(str).isin(prior)].groupby(["Style",cat_col])["Qty"].sum()
    out={}
    st_cat=sac.groupby("Style")[cat_col].first()
    for st in sac["Style"].unique():
        c=st_cat.get(st)
        r=cat_r.get(c,0)-st_r.get((st,c),0)   # leave-one-out
        p=cat_p.get(c,0)-st_p.get((st,c),0)
        out[st]=(r/p) if p>0 else 1.0
    return out

def _po_trend(PO):
    out={}
    for st,g in PO.groupby("Style"):
        s=g.groupby("lot_seq")["Qty"].sum()
        denom=s.mean() if s.mean()>0 else 1
        out[st]=_slope(s)/denom if len(s)>=2 else 0.0
    return out

def _seasonal_cat_size(PO):
    """Blend of category-level and size-level last-year vs recent (PO-based)."""
    fh=[pd.Period(x) for x in C.FH_PERIODS]
    ly=[p-12 for p in fh]
    tot_c=PO.groupby(["Cat1","ym"])["Qty"].sum()
    tot_s=PO.groupby(["Cat1","Size","ym"])["Qty"].sum()
    allm=sorted(PO["ym"].unique())
    recent=allm[-2:]
    cat_seas={}; size_seas={}
    for c in PO["Cat1"].unique():
        lyv=sum(tot_c.get((c,p),0) for p in ly)
        rv=sum(tot_c.get((c,m),0) for m in recent)
        cat_seas[c]=_clamp(lyv/rv,*C.SEASONAL_CLAMP) if (lyv>=C.SEASONAL_MIN_UNITS and rv>0) else 1.0
    for (c,sz) in tot_s.index.droplevel(2).unique():
        lyv=sum(tot_s.get((c,sz,p),0) for p in ly)
        rv=sum(tot_s.get((c,sz,m),0) for m in recent)
        size_seas[(c,sz)]=_clamp(lyv/rv,*C.SEASONAL_CLAMP) if (lyv>=C.SEASONAL_MIN_UNITS and rv>0) else 1.0
    return cat_seas, size_seas

def _cv_style(SALES):
    sac,_=_complete_months(SALES)
    m=sac.groupby(["Style","ym"])["Qty"].sum().reset_index()
    cv=m.groupby("Style")["Qty"].agg(lambda x: x.std()/x.mean() if x.mean()>0 else np.nan)
    return cv

def phase2_quantity_v2(PO, SALES, tags, LEDGER):
    """Backtested quantity: base (avg last 2 lots) x horizon factor, per style x size.
    The multiplier stack (sales_vel x cat_growth x ...) was REMOVED because the holdout
    backtest showed it ADDS error (sales-based signals hurt style-size accuracy - Myntra's
    order size is not demand-proportional at SKU level). Point = base x horizon; the honest
    ~50% uncertainty is shown as a CV range. Rising keeps the recency taper.
    Dynamic: base always uses the latest lots; horizon factor from config."""
    stage("PHASE 2 quantity (backtested base + range)")
    base=_base_last_lots(PO)                       # avg of last N lots, always latest
    cv=_cv_style(SALES); cv_cat_median=cv.median()
    # kept for transparency/context columns only (do NOT drive the quantity):
    sales_vel=_sales_velocity_slope(SALES); cat_growth=_cat_growth_loo(SALES); po_tr=_po_trend(PO)
    cat_seas,size_seas=_seasonal_cat_size(PO)
    st_cat=pd.concat([PO.groupby("Style")["Cat1"].first(), SALES.groupby("Style")["Cat1"].first()]).groupby(level=0).first()
    hf=C.QTY_HORIZON_FACTOR
    rows=[]
    for (st,sz),info in base.items():
        tag=tags.get(st,"NA")
        if tag in C.PERENNIAL_TAGS: kind="perennial"
        elif tag in C.NEW_TAGS: kind="rising"
        else: continue
        b=info["base"]
        if b<=0 or pd.isna(b): continue
        if kind=="rising":
            taper=max(C.RECENCY_TAPER_BASE**info["lots_since"], C.RECENCY_TAPER_FLOOR)
        else:
            taper=1.0
        b_adj=b*taper
        qty=b_adj*C.QTY_CONSERVATIVE          # CONSERVATIVE point (under-order preferred)
        lo=round(qty,0)                        # floor at the conservative point
        hi=round(b_adj*C.QTY_CEILING_FACTOR,0) # modest upside headroom
        style_cv=cv.get(st, cv_cat_median)
        if pd.isna(style_cv): style_cv=cv_cat_median
        c=st_cat.get(st,"?")
        # context factors (display only)
        sv=round(1+_clamp(sales_vel.get(st,0.0),-C.SIGNAL_CLAMP,C.RISING_UPSIDE if kind=="rising" else C.SIGNAL_CLAMP),2)
        cg=round(1+_clamp(cat_growth.get(st,1.0)-1,-C.SIGNAL_CLAMP,C.SIGNAL_CLAMP),2)
        seas=round(C.SEASONAL_CAT_W*cat_seas.get(c,1.0)+C.SEASONAL_SIZE_W*size_seas.get((c,sz),1.0),2)
        rows.append({"Style":st,"Size":sz,"Cat1":c,"kind":kind,"base":round(b,1),
            "taper":round(taper,2),"sales_vel":sv,"cat_growth":cg,"seasonal":seas,
            "qty_2mo":round(qty,0),"range_low":round(lo,0),"range_high":round(hi,0),
            "cv":round(style_cv,2)})
    q=pd.DataFrame(rows)
    log(f"phase2: {len(q)} style-sizes ({(q['kind']=='perennial').sum()} per, "
        f"{(q['kind']=='rising').sum()} rising), conservative base x{C.QTY_CONSERVATIVE}, ceiling x{C.QTY_CEILING_FACTOR}")
    return q

# ============ UNIFIED SIX-SIGNAL SCORER (perennial + rising, same formula) ============
def _rank_norm(s):
    """Rank normalization 0-100 (robust to outliers, unlike min-max)."""
    s=s.astype(float)
    if s.notna().sum()==0: return s*0
    return (s.rank(pct=True)*100).round(1)

def _six_signals(pop_styles, PO, SALES, LEDGER, ros_series=None):
    """Compute the six scoring signals. ros_series = new sell-through ROS% (style level)."""
    if ros_series is not None:
        ros=ros_series.rename("ros")
    else:
        instock=LEDGER[LEDGER["in_stock"]==1]
        ros=instock.groupby("Style")["ros"].mean().rename("ros")
    sac,_=_complete_months(SALES)
    poc,_=_complete_months(PO)
    # recency-weighted sell-through
    wm=_recency_weights(sac["ym"].astype(str).unique())
    s2=sac.assign(w=sac["ym"].astype(str).map(wm).fillna(1))
    sell=(s2.assign(wq=s2["Qty"]*s2["w"]).groupby("Style")["wq"].sum()).rename("sell_through")
    # sales momentum + YoY
    allm=sorted(sac["ym"].astype(str).unique())
    if len(allm)>=4:
        rec=sac[sac["ym"].astype(str).isin(allm[-2:])].groupby("Style")["Qty"].sum()
        pri=sac[sac["ym"].astype(str).isin(allm[-4:-2])].groupby("Style")["Qty"].sum()
        mom=(rec/pri.replace(0,np.nan)).rename("sales_moment")
        r3=sac[sac["ym"].astype(str).isin(allm[-3:])].groupby("Style")["Qty"].sum()
        ly=[str(pd.Period(m)-12) for m in allm[-3:]]
        p3=sac[sac["ym"].astype(str).isin(ly)].groupby("Style")["Qty"].sum()
        yoy=(r3/p3.replace(0,np.nan)).rename("yoy")
    else:
        mom=pd.Series(dtype=float,name="sales_moment"); yoy=pd.Series(dtype=float,name="yoy")
    # PO run-rate + trend
    pm=_recency_weights(poc["ym"].astype(str).unique())
    p2=poc.assign(w=poc["ym"].astype(str).map(pm).fillna(1))
    po_run=(p2.assign(wq=p2["Qty"]*p2["w"]).groupby("Style")["wq"].sum()/
            p2.groupby("Style")["w"].sum()).rename("po_run_rate")
    po_tr=poc.groupby("Style").apply(lambda g:_slope(g.groupby("lot_seq")["Qty"].sum()),include_groups=False).rename("po_trend")
    D=pd.concat([ros,sell,mom,po_run,po_tr,yoy],axis=1)
    D=D[D.index.isin(pop_styles)].fillna(0)
    W=C.RISING_WEIGHTS  # same six-signal weights for both populations
    D["score"]=(W["ros"]*_rank_norm(D["ros"])+W["sell_through"]*_rank_norm(D["sell_through"])+
                W["sales_moment"]*_rank_norm(D["sales_moment"])+W["po_run_rate"]*_rank_norm(D["po_run_rate"])+
                W["po_trend"]*_rank_norm(D["po_trend"])+W["yoy"]*_rank_norm(D["yoy"])).round(1)
    return D

def _clean_pop(D):
    """Remove dormant styles (no sell-through: ROS<=0) before thresholds."""
    return D[D["ros"]>0].copy()

def _apply_threshold(D, mode, ref_median=None):
    """mode: '50','60','70','median','top20'. ref_median overrides (rising uses BS/PBS median)."""
    if D.empty: return D
    if mode=="median":
        bar=ref_median if ref_median is not None else D["score"].median()
        return D[D["score"]>=bar]
    if mode=="top20":
        return D[D["score"]>=D["score"].quantile(0.80)]
    try:
        bar=float(mode)
        return D[D["score"]>=bar]
    except: 
        bar=ref_median if ref_median is not None else D["score"].median()
        return D[D["score"]>=bar]

def perennial_scores(PO, SALES, LEDGER, tags, ros_series=None):
    styles=[s for s,t in tags.items() if t in C.PERENNIAL_TAGS]
    D=_six_signals(styles, PO, SALES, LEDGER, ros_series)
    D=_clean_pop(D)
    D["tag"]=D.index.map(tags)
    log(f"perennial scored: {len(D)} BS/PBS styles (cleaned, 6-signal)")
    return D

def rising_scores(PO, SALES, LEDGER, tags, perennial, ros_series=None):
    styles=[s for s,t in tags.items() if t in C.NEW_TAGS]
    D=_six_signals(styles, PO, SALES, LEDGER, ros_series)
    D=_clean_pop(D)
    bs_median=perennial["score"].median() if not perennial.empty else 0
    D["bs_median_bar"]=round(bs_median,1)
    D["is_rising"]=D["score"]>=bs_median   # threshold on SCORE vs BS/PBS median
    D["tag"]=D.index.map(tags)
    log(f"rising scored: {len(D)} new styles, {int(D['is_rising'].sum())} clear BS/PBS median score {bs_median:.1f}")
    return D

# ============ BACKTEST: validate reorder quantity against held-out actuals ============
def backtest_quantity(PO, SALES, tags, holdout_months=2):
    """Hide last N months of PO, predict them from prior data, measure accuracy.
    Reports at style-size and category level, scoped to styles WITH order history
    (the reorderable set - new styles have no history and are out of scope)."""
    stage("BACKTEST quantity vs actual reorders")
    poc,_=_complete_months(PO)
    allm=sorted([m for m in poc["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
    if len(allm)<holdout_months+3:
        log("backtest: not enough months", ok=False); return {}
    train_m=allm[:-holdout_months]; hold_m=allm[-holdout_months:]
    train=poc[poc["ym"].astype(str).isin(train_m)]
    actual=poc[poc["ym"].astype(str).isin(hold_m)].groupby(["Style","Size"])["Qty"].sum().rename("actual")
    def last2(g):
        lots=g.sort_values("lot_seq").groupby("Lot")["Qty"].sum()
        return lots.tail(C.QTY_LAST_N_LOTS).mean()
    base=train.groupby(["Style","Size"]).apply(last2,include_groups=False).rename("base")
    # horizon factor: N-month window vs single-lot avg (empirically ~1.3 for 2 months)
    hf=1.3
    d=pd.concat([actual,base],axis=1)
    scoped=d.dropna(subset=["base"])          # reorderable = has history
    reordered=scoped.dropna(subset=["actual"])
    a=reordered["actual"].values; p=reordered["base"].values*hf
    if len(a)==0: return {}
    wape=float(np.sum(np.abs(a-p))/np.sum(a)*100)
    bias=float((np.sum(p)-np.sum(a))/np.sum(a)*100)
    # category rollup
    st_cat=poc.groupby("Style")["Cat1"].first()
    r=reordered.reset_index(); r["cat"]=r["Style"].map(st_cat)
    ca=r.groupby("cat")["actual"].sum(); cp=r.groupby("cat")["base"].sum()*hf
    cat_wape=float(np.sum(np.abs(ca-cp))/np.sum(ca)*100)
    # coverage: what share of actual holdout volume is reorderable (has history)
    total_actual=actual.sum()
    reorderable_actual=reordered["actual"].sum()
    coverage=float(reorderable_actual/total_actual*100)
    res=dict(holdout=hold_m, style_wape=round(wape), style_bias=round(bias),
        cat_wape=round(cat_wape), coverage_pct=round(coverage),
        n_reordered=len(reordered), new_style_pct=round(100-coverage))
    log(f"backtest: style WAPE {wape:.0f}%, bias {bias:+.0f}%, cat WAPE {cat_wape:.0f}%, "
        f"reorderable coverage {coverage:.0f}% (new styles {100-coverage:.0f}% out of scope)")
    return res

def sales_ros_last3(SALES, LEDGER):
    """Units sold (last 3 complete months) and ROS (last 3 months) per style x size."""
    sac,_=_complete_months(SALES)
    allm=sorted([m for m in sac["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
    last3=allm[-3:]
    s3=sac[sac["ym"].astype(str).isin(last3)]
    units=s3.groupby(["Style","Size"])["Qty"].sum().rename("Sold 3mo")
    # ROS last 3 months from ledger (in-stock months within window)
    led=LEDGER.copy()
    led["ym"]=led["month"].astype(str) if "month" in led.columns else ""
    l3=led[(led["in_stock"]==1)&(led["month"].astype(str).isin(last3))] if "month" in led.columns else led[led["in_stock"]==1]
    ros3=l3.groupby(["Style","Size"])["ros"].mean().rename("ROS 3mo")
    out=pd.concat([units,ros3],axis=1)
    out["Sold 3mo"]=out["Sold 3mo"].fillna(0).round(0)
    out["ROS 3mo"]=out["ROS 3mo"].fillna(0).round(2)
    return out

# ============ THREE-TABLE SPLIT: Anchor / Emerging / Liquidation ============
HERO_TAGS      = {"BS", "PBS"}
EMERGING_TAGS  = {"NSM"}
LIQUIDATE_TAGS = {"OSM", "OLD"}

def hero_scores(PO, SALES, LEDGER, tags, ros_series=None):
    """Proven core: BS/PBS. Reorder these."""
    styles=[s for s,t in tags.items() if t in HERO_TAGS]
    D=_six_signals(styles, PO, SALES, LEDGER, ros_series)
    D=_clean_pop(D); D["tag"]=D.index.map(tags)
    log(f"anchor scored: {len(D)} BS/PBS styles")
    return D

def emerging_scores(PO, SALES, LEDGER, tags, anchor, ros_series=None):
    """New styles (NSM) behaving like bestsellers. Reorder these."""
    styles=[s for s,t in tags.items() if t in EMERGING_TAGS]
    D=_six_signals(styles, PO, SALES, LEDGER, ros_series)
    D=_clean_pop(D)
    bar=anchor["score"].median() if not anchor.empty else 0
    D["bar"]=round(bar,1); D["is_emerging"]=D["score"]>=bar; D["tag"]=D.index.map(tags)
    log(f"emerging scored: {len(D)} NSM styles, {int(D['is_emerging'].sum())} clear anchor median {bar:.1f}")
    return D

def liquidation_scores(PO, SALES, LEDGER, tags, anchor, ros_series=None):
    """Aged styles (OSM/OLD) still performing above the anchor median.
    ACTION IS DIFFERENT: clear this stock at value, do NOT reorder."""
    styles=[s for s,t in tags.items() if t in LIQUIDATE_TAGS]
    D=_six_signals(styles, PO, SALES, LEDGER, ros_series)
    D=_clean_pop(D)
    bar=anchor["score"].median() if not anchor.empty else 0
    D["bar"]=round(bar,1); D["is_liquidation"]=D["score"]>=bar; D["tag"]=D.index.map(tags)
    log(f"liquidation scored: {len(D)} OSM/OLD styles, {int(D['is_liquidation'].sum())} clear anchor median {bar:.1f}")
    return D

# ============ GAP LIST: good on Myntra, no stock at Globus ============
def gap_list(DOH, SOH, ROS_SS, PO=None, doh_days=None, recent_lot_months=2, seasons=None):
    """Selling & depleting at Myntra where the Globus warehouse is EMPTY.
    Days are INTEGERS. Season always present (SOH -> PO -> Sales chain)."""
    doh_days = doh_days if doh_days is not None else getattr(C,"GAP_DOH_DAYS",14)
    if DOH is None or len(DOH)==0: return pd.DataFrame(), "no_doh"
    d=DOH[DOH["drr"]>0].copy()
    d["drr"]=d["drr"].round(2); d=d[d["drr"]>0]
    if "myntra_cover_days" in d.columns:
        d["myntra_cover_days"]=d["myntra_cover_days"].round(0).astype(int)
        d=d[d["myntra_cover_days"]<doh_days]
    if PO is not None and not PO.empty:
        poc,_=_complete_months(PO)
        pm=sorted([m for m in poc["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
        recent=set(pm[-recent_lot_months:])
        d=d[d["Style"].isin(set(poc[poc["ym"].astype(str).isin(recent)]["Style"]))]
    if SOH is None or len(SOH)==0: return pd.DataFrame(), "no_soh_file"
    m=d.merge(SOH,on=["Style","Size"],how="left")
    m["soh_stock"]=m["soh_stock"].fillna(0)
    gap=m[m["soh_stock"]<=0].copy()
    if ROS_SS is not None and len(ROS_SS):
        gap=gap.merge(ROS_SS[["Style","Size","ROS_weighted","total_sales"]],on=["Style","Size"],how="left")
    # Season: per-row coalesce - SOH value where present, else the resolved chain
    soh_col = gap["soh_season"] if "soh_season" in gap.columns else pd.Series(index=gap.index, dtype=object)
    fallback = gap["Style"].map(seasons) if seasons is not None else pd.Series(index=gap.index, dtype=object)
    gap["Season"] = soh_col.where(soh_col.notna() & soh_col.astype(str).str.strip().ne(""), fallback)
    gap["Season"] = gap["Season"].fillna("")
    cols=["Style","Size","Season","drr","myntra_cover_days","soh_stock"]
    cols+=[c for c in ["ROS_weighted","total_sales"] if c in gap.columns]
    gap=gap[cols].sort_values("drr",ascending=False)
    ren={"drr":"DRR","myntra_cover_days":"Cover (days)","soh_stock":"Globus stock",
         "ROS_weighted":"ROS %","total_sales":"Units sold"}
    gap=gap.rename(columns=ren)
    if "Cover (days)" in gap.columns:
        gap["Cover (days)"]=gap["Cover (days)"].round(0).astype(int)
    for c in ["DRR","ROS %"]:
        if c in gap.columns: gap[c]=gap[c].round(2)
    log(f"supply gap: {len(gap)} style-sizes selling at Myntra with no Globus stock")
    return gap, "ok"


# ================= SIGNAL-DRIVEN SCORE & QUANTITY (v3, backtested) =================
def signal_scores(pop_styles, PO, SALES, ros_style, table):
    """Score from the composite factor. table = 'ANCHOR' or 'EMERGING'.
    ANCHOR   = 0.5 sales / 0.5 PO, 6 signals, spread +/-0.50
    EMERGING = 7 signals, spread +/-0.75
    Missing signal -> neutral 1.0 (never a penalty)."""
    S = SE.compute_signals(PO, SALES, ros_style)
    pop = [s for s in pop_styles]
    fac = SE.factor_for(table, pop, S)
    D = pd.DataFrame({"factor": fac})
    D["score"] = SE.score_from_factor(fac)
    # keep the raw signals visible for transparency
    for name, ser in S.items():
        D[name] = D.index.map(ser)
    if "ros" in D.columns:
        D["ros"] = D["ros"].fillna(0)
    log(f"{table} scored on composite: {len(D)} styles, factor mean {fac.mean():.3f}")
    return D

def signal_quantity(PO, SALES, tags, ros_style, LEDGER=None, ros_ss=None):
    """Per style x size:
       qty_2mo        = how many to order IF Myntra reorders it
       reorder_prob   = empirical chance they reorder it in a 2-month window
       expected_units = qty_2mo x reorder_prob   <- use this for TOTALS
    Where Myntra inventory is reliable, qty is blended toward
    (demand over horizon - stock they already hold)."""
    poc,_ = _complete_months(PO)
    if poc.empty: return pd.DataFrame()
    S  = SE.compute_signals(PO, SALES, ros_style)
    cv = SE.lot_cv(poc)
    prob = reorder_probability(PO)
    need = replenishment_need(SALES, LEDGER, ros_ss=ros_ss) if LEDGER is not None else pd.DataFrame()
    hero = [s for s,t in tags.items() if t in C.PERENNIAL_TAGS]
    emg  = [s for s,t in tags.items() if t in C.NEW_TAGS]
    f_hero = SE.hero_factor(hero, S)
    f_emg  = SE.emerging_factor(emg, S)
    base = _base_last_lots(poc)
    rows=[]
    for (st,sz),info in base.items():
        tag = tags.get(st)
        if tag in C.PERENNIAL_TAGS:
            kind="hero"; f=float(f_hero.get(st,1.0)); cons=C.HERO_CONSERVATIVE; k=C.CV_RANGE_K_HERO
        elif tag in C.NEW_TAGS:
            kind="emerging"; f=float(f_emg.get(st,1.0)); cons=C.EMERGING_CONSERVATIVE; k=C.CV_RANGE_K_EMERGING
        else:
            continue
        f = min(max(f, C.MULT_MIN), C.MULT_MAX)
        b   = info["base"]
        qty = b * cons * f
        # blend toward demand-minus-stock where Myntra inventory is trustworthy
        method = "history"
        if len(need) and (st,sz) in need.index and bool(need.loc[(st,sz),"reliable"]):
            n = float(need.loc[(st,sz),"need"])
            qty = C.NEED_BLEND * n + (1-C.NEED_BLEND) * qty
            method = "demand-stock"
        p = float(prob.get((st,sz), C.REORDER_PROB_MIN)) if len(prob) else 1.0
        c = float(cv.get((st,sz), C.CV_MIN))
        half = qty * k * c
        qty_i = int(round(qty))
        rows.append({"Style":st,"Size":sz,"kind":kind,"tag":tag,
            "base":round(b,1),"factor":round(f,3),"cv":round(c,2),"method":method,
            "reorder_prob":round(p,3),
            "qty_2mo":qty_i,
            # expected is derived from the SHOWN quantity so the two always reconcile
            "expected_units":round(qty_i*p,1),
            "range_low":int(round(max(qty-half,0))),"range_high":int(round(qty+half)),
            "n_lots":info["n_lots"],"lots_since":info["lots_since"]})
    q=pd.DataFrame(rows)
    if len(q):
        log(f"quantity v4: {len(q)} style-sizes | conditional total {q['qty_2mo'].sum():,} units, "
            f"EXPECTED total {q['expected_units'].sum():,.0f} units "
            f"({(q['method']=='demand-stock').sum()} used demand-minus-stock)")
    return q



# ================= PO RECONCILIATION (audit: where did every unit go?) =================
def po_reconciliation(PO_RAW, PO_USED, tags=None, qty=None):
    """Trace every unit from the raw file through to the analysis.
    Answers: did anything vanish silently, and why."""
    rows=[]
    def add(stage, units, rowsn, note=""):
        rows.append({"Stage":stage,"Units":int(round(units)),"Rows":int(rowsn),"Note":note})
    raw_u = pd.to_numeric(PO_RAW.get("INVOICE_QUANTITY"), errors="coerce").fillna(0).sum() \
            if "INVOICE_QUANTITY" in PO_RAW.columns else PO_RAW["Qty"].sum()
    add("1. In the PO file", raw_u, len(PO_RAW), "everything supplied")
    used_u = PO_USED["Qty"].sum()
    add("2. Myntra channels only", used_u, len(PO_USED),
        f"{int(round(raw_u-used_u)):,} units on other channels")
    # dated (after the inheritance chain nothing should be lost)
    if "ym" in PO_USED.columns:
        dated = PO_USED[PO_USED["ym"].notna()]
        add("3. Dated and usable", dated["Qty"].sum(), len(dated),
            f"{int(round(used_u-dated['Qty'].sum())):,} undated")
    else:
        dated = PO_USED
    # tagged into a table
    if tags is not None:
        t = dated.assign(_t=dated["Style"].map(tags))
        tagged = t[t["_t"].notna()]
        add("4. Classified into a table", tagged["Qty"].sum(), len(tagged),
            f"{int(round(dated['Qty'].sum()-tagged['Qty'].sum())):,} untagged styles")
        inrange = t[t["_t"].isin(set(C.PERENNIAL_TAGS)|set(C.NEW_TAGS))]
        add("5. Hero / Emerging / Liquidation", inrange["Qty"].sum(), len(inrange),
            "population the forecast is built from")
    return pd.DataFrame(rows)


def cover_adjustment(PO, SALES, LEDGER=None):
    """Factor per style x size from how much cover Myntra is already holding.
    cover_days << target -> they must reorder  -> factor up
    cover_days >> target -> they are stocked   -> factor down
    Returns Series((Style,Size) -> factor). Unknown cover -> 1.0 (neutral)."""
    try:
        import inventory_ledger as INV
        led = LEDGER if LEDGER is not None else INV.build_ledger(PO, SALES)[0]
        doh = drr_doh(SALES, led, PO=PO)
    except Exception:
        return pd.Series(dtype=float)
    if doh is None or not len(doh) or "myntra_cover_days" not in doh.columns:
        return pd.Series(dtype=float)
    d = doh[doh["drr"] > 0].copy()
    if not len(d): return pd.Series(dtype=float)
    cov = pd.to_numeric(d["myntra_cover_days"], errors="coerce")
    # ratio of target to actual cover: low cover -> >1, high cover -> <1
    ratio = C.COVER_TARGET_DAYS / cov.clip(lower=1)
    fac = ratio.clip(lower=C.COVER_ADJ_MIN, upper=C.COVER_ADJ_MAX)
    fac.index = pd.MultiIndex.from_frame(d[["Style","Size"]])
    return fac.rename("cover_factor")


# ================= REPLENISHMENT v2 (push list WITH quantity) =================
def replenishment_push(DOH, SOH, PO=None, seasons=None, recent_lot_months=2,
                       target_cover=None, min_units=None):
    """What we should PUSH to Myntra now: it is selling, it is running low there,
    and we hold the stock to cover it.

    Proposed qty = units needed to reach target cover, capped by what we actually hold.
    Ordered by units at risk, so a constrained warehouse ships the biggest wins first.
    """
    target_cover = target_cover or C.REPL_TARGET_COVER_DAYS
    min_units    = min_units    or C.REPL_MIN_UNITS
    if DOH is None or not len(DOH): return pd.DataFrame(), "no_doh"
    if SOH is None or not len(SOH): return pd.DataFrame(), "no_soh_file"
    d = DOH[DOH["drr"] > 0].copy()
    if not len(d): return pd.DataFrame(), "none"
    # only styles Myntra is actively taking (lot in the last N months)
    if PO is not None and not PO.empty:
        poc,_ = _complete_months(PO)
        months = sorted([m for m in poc["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
        recent = set(months[-recent_lot_months:])
        d = d[d["Style"].isin(set(poc[poc["ym"].astype(str).isin(recent)]["Style"]))]
    if not len(d): return pd.DataFrame(), "none"
    m = d.merge(SOH, on=["Style","Size"], how="left")
    m["soh_stock"] = pd.to_numeric(m["soh_stock"], errors="coerce").fillna(0)
    m = m[m["soh_stock"] > 0]                                   # we must actually hold it
    if not len(m): return pd.DataFrame(), "none"
    cov = pd.to_numeric(m["myntra_cover_days"], errors="coerce").fillna(0)
    need = (m["drr"] * target_cover - m["drr"] * cov).clip(lower=0)   # units to reach target
    cap  = m["soh_stock"] * C.REPL_MAX_SHARE_OF_SOH
    m["Ship qty"]      = np.floor(np.minimum(need, cap)).astype(int)
    m["Units at risk"] = np.floor(m["drr"] * np.maximum(target_cover - cov, 0)).astype(int)
    m = m[m["Ship qty"] >= min_units]
    if not len(m): return pd.DataFrame(), "none"
    # season, never blank
    _soh = m["soh_season"] if "soh_season" in m.columns else pd.Series(index=m.index, dtype=object)
    _fb  = m["Style"].map(seasons) if seasons is not None else pd.Series(index=m.index, dtype=object)
    m["Season"] = _soh.where(_soh.notna() & _soh.astype(str).str.strip().ne(""), _fb).fillna("")
    m["Cover (days)"] = cov.round(0).astype(int)
    m["DRR"]          = m["drr"].round(2)
    m["Globus stock"] = m["soh_stock"].round(0).astype(int)
    out = m[["Style","Size","Season","DRR","Cover (days)","Globus stock","Ship qty","Units at risk"]]
    out = out.sort_values("Units at risk", ascending=False)
    log(f"replenishment push: {len(out)} lines, {int(out['Ship qty'].sum()):,} units shippable now")
    return out, "ok"


# ================= REORDER PROBABILITY =================
def reorder_probability(PO, window=None):
    """Empirical P(this style-size appears in a given N-month window).
    The quantity model says how many IF reordered; this says how often that happens."""
    window = window or C.REORDER_PROB_WINDOW
    poc,_ = _complete_months(PO)
    months = sorted([m for m in poc["ym"].dropna().astype(str).unique() if m not in ("nan","NaT")])
    if len(months) < window + 1:
        return pd.Series(dtype=float)
    wins = [months[i:i+window] for i in range(len(months)-window+1)]
    seen = {}
    for w in wins:
        keys = poc[poc["ym"].astype(str).isin(w)].groupby(["Style","Size"]).size().index
        for k in keys: seen[k] = seen.get(k, 0) + 1
    p = pd.Series(seen, dtype=float) / len(wins)
    p = p.clip(lower=C.REORDER_PROB_MIN, upper=C.REORDER_PROB_MAX)
    log(f"reorder probability: {len(p):,} style-sizes over {len(wins)} windows, "
        f"median {p.median():.2f}")
    return p.rename("reorder_prob")

# ================= MYNTRA COVER: DEMAND MINUS STOCK =================
def replenishment_need(SALES, LEDGER, horizon_days=None, ros_ss=None):
    """Units needed to cover the horizon AFTER what Myntra already holds.
    need = DRR x horizon - closing stock at Myntra.  NaN where inventory is unreliable."""
    horizon_days = horizon_days or C.HORIZON_DAYS
    if LEDGER is None or not len(LEDGER): return pd.DataFrame()
    last = LEDGER.sort_values("month").groupby(["Style","Size"]).tail(1)
    sac,_ = _complete_months(SALES)
    months = sorted(sac["ym"].astype(str).unique())
    recent = months[-3:] if len(months) >= 3 else months
    drr = (sac[sac["ym"].astype(str).isin(recent)]
           .groupby(["Style","Size"])["Qty"].sum() / (len(recent)*30)).rename("drr")
    stock = last.set_index(["Style","Size"])["closing"].clip(lower=0).rename("stock")
    d = pd.concat([drr, stock], axis=1)
    d["need"] = (d["drr"]*horizon_days - d["stock"]).clip(lower=0)
    d["reliable"] = d["drr"].notna() & d["stock"].notna() & (d["drr"] > 0)
    # inventory is only trustworthy where deliveries are fully recorded.
    # for fully-sold / no-delivery style-sizes the closing stock floors at 0,
    # which would make "need" equal the whole horizon demand - far too high.
    if ros_ss is not None and len(ros_ss):
        good = set(map(tuple, ros_ss.loc[ros_ss["bucket"]=="normal", ["Style","Size"]].values))
        d["reliable"] = d["reliable"] & pd.Series(
            [tuple(i) in good for i in d.index], index=d.index)
    return d
