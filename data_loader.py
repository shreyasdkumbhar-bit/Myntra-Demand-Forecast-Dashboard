"""
data_loader.py  —  load + clean PO, Sales, Catalogue.
"""
import os, glob, warnings
warnings.simplefilter("ignore")
import pandas as pd
import config as C
from logger import log, fail

HERE = os.path.dirname(os.path.abspath(__file__))

def _find(hints, ext=("xlsx", "xlsb")):
    for e in ext:
        for f in glob.glob(os.path.join(HERE, f"*.{e}")):
            b = os.path.basename(f).lower()
            if all(x in b for x in hints):
                return f
    return None

def find_files():
    po = _find(C.PO_HINTS)
    sa = _find(C.SALES_HINTS) or _find(("sales",))
    cat = _find(C.CAT_HINTS) or _find(("master", "tracker"))
    log(f"files PO={os.path.basename(po) if po else None} "
        f"SALES={os.path.basename(sa) if sa else None} "
        f"CAT={os.path.basename(cat) if cat else None}", ok=bool(po and sa))
    return po, sa, cat



# ---------------- ONE date resolution used by the whole pipeline ----------------
def resolve_po_dates(df):
    """Give every PO row a usable date, and record where it came from.
    Priority: delivery date -> same-invoice delivery date -> same-lot delivery date
              -> invoice date -> finle date -> month column -> style earliest.
    Rows on one invoice ship together, so inheriting that invoice's delivery date
    is a real date, not a guess."""
    d = df.copy()
    for c in ["inv","dlv","finle","month_col"]:
        if c not in d.columns: d[c] = pd.NaT
    # delivery recorded before invoice is a data-entry inversion: use the later date
    both = d["dlv"].notna() & d["inv"].notna()
    d["date_conflict"] = both & (d["dlv"] < d["inv"])
    d.loc[d["date_conflict"], "dlv"] = d.loc[d["date_conflict"], "inv"]
    d["date_source"] = pd.NA
    # inherit within invoice, then within lot
    key = "INVOICE_NO" if "INVOICE_NO" in d.columns else None
    if key is not None:
        inv_dlv = d.groupby(d[key].astype(str))["dlv"].transform("median")
        need = d["dlv"].isna() & inv_dlv.notna()
        d.loc[need,"dlv"] = inv_dlv[need]; d.loc[need,"date_source"] = "invoice_inherited"
    lotcol = "Lot" if "Lot" in d.columns else ("Channel & Lot" if "Channel & Lot" in d.columns else None)
    if lotcol is not None:
        lot_dlv = d.groupby(d[lotcol].astype(str))["dlv"].transform("median")
        need = d["dlv"].isna() & lot_dlv.notna()
        d.loc[need,"dlv"] = lot_dlv[need]; d.loc[need,"date_source"] = "lot_inherited"
    d["date_used"] = d["dlv"]
    d.loc[d["date_used"].notna() & d["date_source"].isna(), "date_source"] = "delivery_date"
    for col,label in [("inv","invoice_date"),("finle","finle_date"),("month_col","month_col")]:
        m = d["date_used"].isna()
        d.loc[m,"date_used"] = d.loc[m,col]
        d.loc[m & d["date_used"].notna(), "date_source"] = label
    still = d["date_used"].isna()
    if still.any():
        first = d.groupby("Style")["date_used"].transform("min")
        d.loc[still,"date_used"] = first[still]
        d.loc[still & d["date_used"].notna(), "date_source"] = "style_earliest"
    d["date_is_fallback"] = ~d["date_source"].isin(["delivery_date","invoice_inherited","lot_inherited"])
    return d

def load_po(path):
    xl = pd.ExcelFile(path); sh = xl.sheet_names[0]
    for s in xl.sheet_names:
        c = pd.read_excel(path, sheet_name=s, nrows=1).columns
        if "ICODE" in c and "INVOICE_QUANTITY" in c:
            sh = s; break
    return prep_po(pd.read_excel(path, sheet_name=sh))

def prep_po(df):
    """Transform a raw PO frame (from file OR master parquet) into the pipeline shape."""
    df = df.copy(); df.columns=[str(c).strip() for c in df.columns]
    df = df[df["Channel"].astype(str).str.strip().isin(C.PO_CHANNELS)].copy()
    df["chan"] = df["Channel"].astype(str).str.strip().map(C.PO_CHANNELS)
    df["Qty"] = pd.to_numeric(df["INVOICE_QUANTITY"], errors="coerce").fillna(0)
    df = df[df["Qty"] > 0]
    df["inv"] = pd.to_datetime(df["INVOICE_DATE"], errors="coerce")
    df["dlv"] = pd.to_datetime(df["Delivery Date"], errors="coerce").fillna(df["inv"])
    df["finle"] = pd.to_datetime(df["Finle Date"], errors="coerce") if "Finle Date" in df.columns else pd.NaT
    if "Month" in df.columns:
        df["month_col"] = pd.to_datetime(df["Month"].astype(str), format="%b-%y", errors="coerce")
    else:
        df["month_col"] = pd.NaT
    df["finle"] = pd.to_datetime(df["Finle Date"], errors="coerce") if "Finle Date" in df.columns else pd.NaT
    if "Month" in df.columns:
        df["month_col"] = pd.to_datetime(df["Month"].astype(str), format="%b-%y", errors="coerce")
    else:
        df["month_col"] = pd.NaT
    df = resolve_po_dates(df)                      # ONE resolved date for the whole pipeline
    df["golive"] = df["date_used"] + pd.Timedelta(days=C.GOLIVE_LAG)
    for c in ["ICODE", "Style", "Size", "Color", "Cat 1", "Cat 4", "New Season", "Channel & Lot"]:
        if c in df.columns: df[c] = df[c].astype(str).str.strip()
    df = df.rename(columns={"Cat 1": "Cat1", "Cat 4": "Cat4",
                            "New Season": "Season", "Channel & Lot": "Lot"})
    df["ym"] = df["golive"].dt.to_period("M")
    ld = df.groupby("Lot")["date_used"].min().sort_values().reset_index()
    ld.columns = ["Lot", "lot_date"]; ld["lot_seq"] = range(1, len(ld) + 1)
    return df.merge(ld, on="Lot")

def load_sales(path):
    return prep_sales(pd.read_excel(path, sheet_name="Myntra SOR and MNOW"))

def prep_sales(df):
    """Transform a raw Sales frame (from file OR master parquet) into pipeline shape."""
    df = df.copy(); df.columns=[str(c).strip() for c in df.columns]
    df["Channel"] = df["Channel"].astype(str).str.strip()
    df["chan"] = df["Channel"].map({"Myntra-SOR": "SOR", "MNOW": "MNOW"}).fillna("SOR")
    df["Qty"] = pd.to_numeric(df["TTL QTY"], errors="coerce").fillna(0)
    df["ESP"] = pd.to_numeric(df["TTL ESP"], errors="coerce")
    df["RGM"] = pd.to_numeric(df["TTL RGM"], errors="coerce")
    df = df[df["Qty"] != 0]
    if "Season" in df.columns: df = df.drop(columns=["Season"])
    df = df.rename(columns={"Ean_comb": "ICODE", "Style Code": "Style", "Cat 1": "Cat1",
                            "Cat 4": "Cat4", "NEW Season": "Season"})
    for c in ["ICODE", "Style", "Size", "Cat1", "Cat4", "Season"]:
        if c in df.columns: df[c] = df[c].astype(str).str.strip()
    if "Color" in df.columns: df["Color"] = df["Color"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["ym"] = df["date"].dt.to_period("M")
    df["revenue"] = df["ESP"]; df["gm"] = df["RGM"]
    return df

def load_cat(path):
    if not path: return pd.DataFrame()
    try:
        c = pd.read_excel(path, sheet_name="Master", engine="pyxlsb")
        c["ICODE"] = c["ICODE"].astype(str).str.strip()
        ms = c["Myntra SKU"].astype(str).str.strip()
        c["pool_b"] = ~((ms != "0x2a") & (ms != "0") & (ms != "nan") & (ms != ""))
        return c
    except Exception as e:
        fail(f"catalogue load failed: {e}"); return pd.DataFrame()

def load_all():
    po_f, sa_f, cat_f = find_files()
    PO = load_po(po_f) if po_f else pd.DataFrame()
    log(f"PO loaded {len(PO):,} rows, {PO['Style'].nunique() if len(PO) else 0} styles, "
        f"{PO['ym'].nunique() if len(PO) else 0} months", ok=len(PO) > 0)
    SALES = load_sales(sa_f) if sa_f else pd.DataFrame()
    log(f"Sales loaded {len(SALES):,} rows, {SALES['ym'].nunique() if len(SALES) else 0} months", ok=len(SALES) > 0)
    CAT = load_cat(cat_f)
    log(f"Catalogue {len(CAT):,} rows, Pool-B {int(CAT['pool_b'].sum()) if len(CAT) else 0}")
    return PO, SALES, CAT

def load_soh():
    """Globus warehouse stock-on-hand. Returns style x size -> stock.
    Looks for 'Consolidated SOH' or '*SOH*' file. Returns empty if absent."""
    import glob
    f = _find(("consolidated","soh")) or _find(("soh",))
    if not f:
        for p in glob.glob(os.path.join(HERE,"*.xlsx")):
            if "soh" in os.path.basename(p).lower():
                f=p; break
    if not f:
        log("SOH file not found - replenishment fulfilment check will show a prompt", ok=False)
        return pd.DataFrame()
    try:
        df=pd.read_excel(f)
        df.columns=[str(c).strip() for c in df.columns]
        # tolerant column pick
        def col(*names):
            for n in names:
                for c in df.columns:
                    if c.upper().replace(" ","")==n.upper().replace(" ",""): return c
            return None
        c_style=col("STYLE"); c_size=col("SIZE"); c_stock=col("CLOSINGSTOCKQTY","CLOSING STOCK QTY")
        c_season=col("New Season","SEASON","NEW SEASON")
        if not (c_style and c_size and c_stock):
            log(f"SOH missing key columns (style/size/stock)", ok=False); return pd.DataFrame()
        out=df[[c_style,c_size,c_stock]+([c_season] if c_season else [])].copy()
        out.columns=["Style","Size","soh_stock"]+(["soh_season"] if c_season else [])
        out["Style"]=out["Style"].astype(str).str.split("-").str[0].str.strip()
        out["Size"]=out["Size"].astype(str).str.strip()
        out["soh_stock"]=pd.to_numeric(out["soh_stock"],errors="coerce").fillna(0)
        out=out.groupby(["Style","Size"],as_index=False).agg(
            soh_stock=("soh_stock","sum"),
            **({"soh_season":("soh_season","first")} if c_season else {}))
        log(f"SOH loaded {len(out)} style-sizes from {os.path.basename(f)}")
        return out
    except Exception as e:
        log(f"SOH load failed: {e}", ok=False); return pd.DataFrame()


def load_catalogue(path):
    """Path-taking catalogue loader (dashboard passes the master path)."""
    if not path or not os.path.exists(path): return pd.DataFrame()
    return load_cat(path)

def load_soh_path(path):
    """Load SOH from a specific path (dashboard passes DM.LATEST_SOH)."""
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    try:
        df=pd.read_excel(path); df.columns=[str(c).strip() for c in df.columns]
        def col(*names):
            for n in names:
                for c in df.columns:
                    if c.upper().replace(" ","")==n.upper().replace(" ",""): return c
            return None
        c_style=col("STYLE"); c_size=col("SIZE"); c_stock=col("CLOSINGSTOCKQTY","CLOSING STOCK QTY")
        c_season=col("New Season","SEASON","NEW SEASON")
        if not (c_style and c_size and c_stock):
            log("SOH missing key columns (style/size/stock)", ok=False); return pd.DataFrame()
        out=df[[c_style,c_size,c_stock]+([c_season] if c_season else [])].copy()
        out.columns=["Style","Size","soh_stock"]+(["soh_season"] if c_season else [])
        out["Style"]=out["Style"].astype(str).str.split("-").str[0].str.strip()
        out["Size"]=out["Size"].astype(str).str.strip()
        out["soh_stock"]=pd.to_numeric(out["soh_stock"],errors="coerce").fillna(0)
        out=out.groupby(["Style","Size"],as_index=False).agg(
            soh_stock=("soh_stock","sum"),
            **({"soh_season":("soh_season","first")} if c_season else {}))
        log(f"SOH loaded {len(out)} style-sizes from {os.path.basename(path)}")
        return out
    except Exception as e:
        log(f"SOH load failed: {e}", ok=False); return pd.DataFrame()


# ---------------- SEASON: SOH "New Season" -> PO -> Sales ----------------
def season_map(SOH=None, PO=None, SALES=None):
    """Season per Style using the agreed priority: SOH, then PO, then Sales.
    Returns Series(Style -> season) plus a source count for the log."""
    out = {}
    src_count = {"SOH":0, "PO":0, "SALES":0}
    def _take(df, style_col, season_col, label):
        if df is None or not len(df) or season_col not in df.columns: return
        d = df[[style_col, season_col]].dropna()
        d = d[d[season_col].astype(str).str.strip().ne("")]
        for st, sn in d.groupby(style_col)[season_col].first().items():
            st = str(st).strip()
            if st and st not in out:
                out[st] = str(sn).strip(); src_count[label] += 1
    # 1) SOH
    if SOH is not None and len(SOH):
        col = "soh_season" if "soh_season" in SOH.columns else None
        if col: _take(SOH, "Style", col, "SOH")
    # 2) PO
    if PO is not None and len(PO):
        col = next((c for c in PO.columns if c.strip().lower() in ("new season","season")), None)
        if col: _take(PO, "Style", col, "PO")
    # 3) SALES
    if SALES is not None and len(SALES):
        col = next((c for c in SALES.columns if c.strip().lower() in ("new season","season")), None)
        if col: _take(SALES, "Style", col, "SALES")
    log(f"season resolved: {len(out)} styles (SOH {src_count['SOH']}, PO {src_count['PO']}, Sales {src_count['SALES']})")
    return pd.Series(out, name="Season")
