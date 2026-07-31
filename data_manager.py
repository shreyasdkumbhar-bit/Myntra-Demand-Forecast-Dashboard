"""
data_manager.py  -  master data store + smart merge (append framework).

Masters live in ./data/ :
  master_po.parquet       grows - new invoices appended (key: INVOICE_NO)
  master_sales.parquet    grows - overlapping months REPLACED (re-exports carry corrections)
  latest_soh.xlsx         snapshot - full replace
  latest_catalogue.xlsb   system of record - full replace
  merge_log.csv           audit trail of every merge

First run: seeds masters from the base files in the app folder.
Re-entry rule (automated): a style-size excluded for zero inventory re-enters
when a new PO gives it stock; only sales after that PO count (ros_engine
already computes chronologically, so this is inherent once the PO lands).
"""
import os, io, datetime
import numpy as np, pandas as pd
import config as C
from logger import log, stage

# Anchor the store to the SCRIPT folder, not the shell's working directory, so
# `python D:\path\dashboard.py` from anywhere always finds the same data/.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(_APP_DIR, "data")
MASTER_PO    = os.path.join(DATA_DIR, "master_po.parquet")
MASTER_SALES = os.path.join(DATA_DIR, "master_sales.parquet")
LATEST_SOH   = os.path.join(DATA_DIR, "latest_soh.xlsx")
LATEST_CAT   = os.path.join(DATA_DIR, "latest_catalogue.xlsb")
MERGE_LOG    = os.path.join(DATA_DIR, "merge_log.csv")

PO_REQUIRED    = ["INVOICE_DATE","INVOICE_NO","INVOICE_QUANTITY","Style","Size"]
SALES_REQUIRED = ["TTL QTY","Style Code","Size","Date"]

def _ensure_dir(): os.makedirs(DATA_DIR, exist_ok=True)


# Parquet is preferred (small + fast) but optional. Fall back to pickle so the
# app never dies over a missing storage engine.
try:
    import pyarrow  # noqa
    _HAVE_PARQUET = True
except Exception:
    try:
        import fastparquet  # noqa
        _HAVE_PARQUET = True
    except Exception:
        _HAVE_PARQUET = False

def _store_path(path):
    """Swap the extension if parquet is unavailable."""
    return path if _HAVE_PARQUET else path.replace(".parquet", ".pkl")

def _to_parquet_safe(df, path):
    """Write the master. Stringify object cols (parquet chokes on mixed types)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str)
    p = _store_path(path)
    if _HAVE_PARQUET:
        out.to_parquet(p)
    else:
        out.to_pickle(p)

def _read_store(path):
    """Read the master, whichever format is on disk."""
    p = _store_path(path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return pd.read_parquet(p) if _HAVE_PARQUET else pd.read_pickle(p)

def _store_exists(path):
    return os.path.exists(_store_path(path))

def _log_merge(kind, action, detail):
    _ensure_dir()
    row = pd.DataFrame([{"when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                         "file_type": kind, "action": action, "detail": detail}])
    if os.path.exists(MERGE_LOG):
        row.to_csv(MERGE_LOG, mode="a", header=False, index=False)
    else:
        row.to_csv(MERGE_LOG, index=False)

def merge_history(n=20):
    if not os.path.exists(MERGE_LOG): return pd.DataFrame({"when":[],"file_type":[],"action":[],"detail":[]})
    return pd.read_csv(MERGE_LOG).tail(n).iloc[::-1]

# ---------------- seeding ----------------
def seed_if_needed():
    """First run: build masters from the base files sitting in the app folder."""
    _ensure_dir()
    if not _store_exists(MASTER_PO):
        src = _find(C.PO_HINTS)
        if src:
            df = pd.read_excel(src); df.columns=[str(c).strip() for c in df.columns]
            _to_parquet_safe(df, MASTER_PO)
            _log_merge("PO","seed",f"{len(df):,} rows from {src}")
    if not _store_exists(MASTER_SALES):
        src = _find(C.SALES_HINTS)
        if src:
            df = pd.read_excel(src, sheet_name="Myntra SOR and MNOW"); df.columns=[str(c).strip() for c in df.columns]
            _to_parquet_safe(df, MASTER_SALES)
            _log_merge("Sales","seed",f"{len(df):,} rows from {src}")
    if not os.path.exists(LATEST_CAT):
        src = _find(C.CAT_HINTS)
        if src:
            import shutil; shutil.copy(src, LATEST_CAT)
            _log_merge("Catalogue","seed",src)
    if not os.path.exists(LATEST_SOH):
        src = _find(("soh",))
        if src:
            import shutil; shutil.copy(src, LATEST_SOH)
            _log_merge("SOH","seed",src)

def _find(hints):
    """Locate a source file by name hints. Looks in data/, then the app folder,
    then the shell's working directory - so it works however the app was launched."""
    seen=set()
    for d in [DATA_DIR, _APP_DIR, os.getcwd()]:
        if not d or d in seen or not os.path.isdir(d): continue
        seen.add(d)
        try: files=os.listdir(d)
        except Exception: continue
        for f in files:
            fl=f.lower()
            if fl.endswith((".xlsx",".xlsb")) and all(h.lower() in fl for h in hints):
                return os.path.join(d,f)
    return None

def validate(kind, df):
    """Returns (ok, message). Checks required columns + basic sanity."""
    req = PO_REQUIRED if kind=="PO" else SALES_REQUIRED if kind=="Sales" else []
    if kind in ("PO","Sales"):
        missing=[c for c in req if c not in df.columns]
        if missing: return False, f"Missing required columns: {missing}"
        qcol = "INVOICE_QUANTITY" if kind=="PO" else "TTL QTY"
        q = pd.to_numeric(df[qcol], errors="coerce")
        if q.notna().sum()==0: return False, f"'{qcol}' has no numeric values"
        if kind=="PO":
            d = pd.to_datetime(df["INVOICE_DATE"], errors="coerce")
            if d.notna().sum()==0: return False, "INVOICE_DATE entirely unparseable"
        else:
            d = pd.to_datetime(df["Date"], errors="coerce")
            if d.notna().sum()==0: return False, "Date entirely unparseable"
    if kind=="SOH":
        cols=[str(c).strip().upper() for c in df.columns]
        if not any("STYLE" in c for c in cols): return False, "No STYLE column found"
        if not any(("CLOSING" in c) or ("SOH" in c) for c in cols): return False, "No closing-stock column found"
    return True, "ok"

# ---------------- merge preview + apply ----------------
# row identity for PO = INVOICE_NO + Style + Size (an invoice has many style-sizes)
_PO_KEY = ["INVOICE_NO","Style","Size"]

def _po_key_series(df):
    return (df["INVOICE_NO"].astype(str).str.strip()+"||"
            +df["Style"].astype(str).str.strip()+"||"
            +df["Size"].astype(str).str.strip())

def _is_blank(s):
    """True where a value is missing: NaN/NaT or empty/whitespace/'nan' string."""
    return s.isna() | s.astype(str).str.strip().isin(["","nan","NaT","None"])

def preview_po(new_df):
    new_df=new_df.copy(); new_df.columns=[str(c).strip() for c in new_df.columns]
    cur = _read_store(MASTER_PO) if _store_exists(MASTER_PO) else pd.DataFrame(columns=new_df.columns)
    if not len(cur):
        qty=pd.to_numeric(new_df.get("INVOICE_QUANTITY"),errors="coerce").sum()
        return {"new_rows":len(new_df),"new_invoices":new_df["INVOICE_NO"].nunique(),
                "backfilled_rows":0,"backfilled_fields":0,"skipped_existing":0,"units":int(qty)}
    nk=_po_key_series(new_df); ck=_po_key_series(cur)
    ckset=set(ck)
    is_new = ~nk.isin(ckset)
    add = new_df[is_new]
    shared_cols=[c for c in new_df.columns if c in cur.columns]
    # dedupe both sides to one row per key, then align on the shared keys
    cur_u = cur.assign(_k=ck).drop_duplicates("_k").set_index("_k")
    new_u = new_df[~is_new].assign(_k=nk[~is_new]).drop_duplicates("_k").set_index("_k")
    common = cur_u.index.intersection(new_u.index)
    bf_rows=0; bf_fields=0
    if len(common):
        rowmask=pd.Series(False,index=common)
        for c in shared_cols:
            cb=_is_blank(cur_u.loc[common,c]).values
            nh=(~_is_blank(new_u.loc[common,c])).values
            fill=cb & nh
            bf_fields+=int(fill.sum())
            rowmask=rowmask | fill
        bf_rows=int(rowmask.sum())
    qty=pd.to_numeric(add.get("INVOICE_QUANTITY"),errors="coerce").sum()
    return {"new_rows":len(add),"new_invoices":add["INVOICE_NO"].nunique() if len(add) else 0,
            "backfilled_rows":bf_rows,"backfilled_fields":bf_fields,
            "skipped_existing":int((~is_new).sum())-bf_rows,"units":int(qty)}

def apply_po(new_df):
    new_df=new_df.copy(); new_df.columns=[str(c).strip() for c in new_df.columns]
    cur = _read_store(MASTER_PO) if _store_exists(MASTER_PO) else pd.DataFrame(columns=new_df.columns)
    if not len(cur):
        _to_parquet_safe(new_df, MASTER_PO)
        _log_merge("PO","seed",f"+{len(new_df):,} rows, {new_df['INVOICE_NO'].nunique()} invoices")
        return len(new_df)
    cur=cur.copy()
    cur["_k"]=_po_key_series(cur); new_df["_k"]=_po_key_series(new_df)
    ck=set(cur["_k"])
    is_new=~new_df["_k"].isin(ck)
    add=new_df[is_new].drop(columns="_k")
    # BACKFILL blanks on matching rows from the new file.
    # Master may have duplicate keys, so map fills by key rather than positional .loc.
    match=new_df[~is_new]
    shared_cols=[c for c in new_df.columns if c in cur.columns and c!="_k"]
    filled=0
    if len(match):
        m=match.drop_duplicates("_k").set_index("_k")
        for c in shared_cols:
            fillmap=m[c][~_is_blank(m[c])]                 # key -> value the new file provides
            if not len(fillmap): continue
            blank=_is_blank(cur[c])                        # rows in master missing this field
            cand=blank & cur["_k"].isin(fillmap.index)
            if cand.any():
                cur.loc[cand,c]=cur.loc[cand,"_k"].map(fillmap)
                filled+=int(cand.sum())
    cur=cur.drop(columns="_k",errors="ignore")
    merged=pd.concat([cur,add],ignore_index=True)
    _to_parquet_safe(merged, MASTER_PO)
    _log_merge("PO","append+backfill",
               f"+{len(add):,} new rows ({add['INVOICE_NO'].nunique() if len(add) else 0} invoices), "
               f"{filled:,} blank fields backfilled on existing rows")
    return len(add)

def preview_sales(new_df):
    new_df.columns=[str(c).strip() for c in new_df.columns]
    d = pd.to_datetime(new_df["Date"], errors="coerce")
    new_months = sorted(d.dt.to_period("M").dropna().unique().astype(str))
    cur = _read_store(MASTER_SALES) if _store_exists(MASTER_SALES) else pd.DataFrame(columns=new_df.columns)
    if len(cur):
        cd = pd.to_datetime(cur["Date"], errors="coerce")
        cur_months = set(cd.dt.to_period("M").dropna().astype(str))
    else:
        cur_months=set()
    replaced=[m for m in new_months if m in cur_months]
    added=[m for m in new_months if m not in cur_months]
    return {"months_in_file": new_months, "months_replaced": replaced, "months_added": added,
            "rows": len(new_df)}

def apply_sales(new_df):
    new_df.columns=[str(c).strip() for c in new_df.columns]
    d = pd.to_datetime(new_df["Date"], errors="coerce")
    new_df=new_df[d.notna()].copy()
    new_months = set(d.dt.to_period("M").dropna().astype(str))
    cur = _read_store(MASTER_SALES) if _store_exists(MASTER_SALES) else pd.DataFrame(columns=new_df.columns)
    if len(cur):
        cd = pd.to_datetime(cur["Date"], errors="coerce").dt.to_period("M").astype(str)
        keep = cur[~cd.isin(new_months)]          # replace overlapping months wholesale
    else:
        keep = cur
    merged = pd.concat([keep, new_df], ignore_index=True)
    _to_parquet_safe(merged, MASTER_SALES)
    _log_merge("Sales","merge",f"months {sorted(new_months)}: replaced overlap, master now {len(merged):,} rows")
    return len(merged)

def apply_soh(content_bytes, fname):
    _ensure_dir()
    with open(LATEST_SOH,"wb") as f: f.write(content_bytes)
    _log_merge("SOH","replace",fname)

def apply_catalogue(content_bytes, fname):
    _ensure_dir()
    with open(LATEST_CAT,"wb") as f: f.write(content_bytes)
    _log_merge("Catalogue","replace",fname)

# ---------------- loaders (masters -> pipeline frames) ----------------
def load_po_master():
    return _read_store(MASTER_PO)

def load_sales_master():
    return _read_store(MASTER_SALES)

def freshness():
    """For the banner: what data the analysis currently reflects."""
    out={}
    try:
        po=_read_store(MASTER_PO)
        d=pd.to_datetime(po["INVOICE_DATE"],errors="coerce")
        out["PO"]=f"{len(po):,} rows, {d.min():%b %Y} - {d.max():%b %Y}"
    except Exception: out["PO"]="not loaded"
    try:
        sa=_read_store(MASTER_SALES)
        d=pd.to_datetime(sa["Date"],errors="coerce")
        out["Sales"]=f"{len(sa):,} rows, {d.min():%b %Y} - {d.max():%b %Y}"
    except Exception: out["Sales"]="not loaded"
    out["SOH"]="present" if os.path.exists(LATEST_SOH) else "missing"
    out["Catalogue"]="present" if os.path.exists(LATEST_CAT) else "missing"
    return out