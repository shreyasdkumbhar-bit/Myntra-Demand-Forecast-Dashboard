"""
inventory_ledger.py  -  reconstruct stock, average-inventory ROS, in-stock flags.
Fixes baked in: ROS on avg(opening,closing) capped; in-stock month flag so sales
rates can exclude out-of-stock months; writes opening_inventory.xlsx.
"""
import os, warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import config as C
from logger import log, fail

HERE = os.path.dirname(os.path.abspath(__file__))

def build_ledger(PO, SALES):
    if SALES.empty or PO.empty:
        fail("ledger: empty PO or SALES"); return pd.DataFrame(), []
    months = pd.period_range(SALES["date"].min().to_period("M"),
                             SALES["date"].max().to_period("M"), freq="M")
    attr = SALES.groupby("ICODE").agg(Style=("Style","first"), Cat1=("Cat1","first"),
        Cat4=("Cat4","first"), Size=("Size","first")).to_dict("index")
    po_attr = PO.groupby("ICODE").agg(Style=("Style","first"), Cat1=("Cat1","first"),
        Cat4=("Cat4","first"), Size=("Size","first")).to_dict("index")
    def ga(ic): return attr.get(ic) or po_attr.get(ic) or {"Style":"?","Cat1":"?","Cat4":"?","Size":"?"}
    led=[]; prev={}
    for i,m in enumerate(months):
        cut=pd.Timestamp(m.year,m.month,C.SNAP_DAY)
        nxt=cut+pd.offsets.MonthBegin(1)+pd.Timedelta(days=C.SNAP_DAY-1)
        if i==0:
            opening=PO[PO["golive"]<=cut].groupby("ICODE")["Qty"].sum().to_dict()
        else:
            pm=months[i-1]; pcut=pd.Timestamp(pm.year,pm.month,C.SNAP_DAY)
            newin=PO[(PO["golive"]>pcut)&(PO["golive"]<=cut)].groupby("ICODE")["Qty"].sum()
            soldp=SALES[(SALES["date"]>pcut)&(SALES["date"]<=cut)].groupby("ICODE")["Qty"].sum()
            opening=dict(prev)
            for ic,q in newin.items(): opening[ic]=opening.get(ic,0)+q
            for ic,q in soldp.items(): opening[ic]=max(opening.get(ic,0)-q,0)
        soldt=SALES[(SALES["date"]>cut)&(SALES["date"]<=nxt)].groupby("ICODE")["Qty"].sum()
        gmt=SALES[(SALES["date"]>cut)&(SALES["date"]<=nxt)].groupby("ICODE")["gm"].sum()
        closing=dict(opening)
        for ic,q in soldt.items(): closing[ic]=max(closing.get(ic,0)-q,0)
        prev=closing
        for ic in (set(opening)|set(soldt.index)):
            op=opening.get(ic,0); sd=soldt.get(ic,0); a=ga(ic)
            avg_inv=(op+closing.get(ic,0))/2
            ros=round(min(sd/avg_inv, C.ROS_CAP),2) if avg_inv>0 else np.nan
            led.append({"month":str(m),"ICODE":ic,"Style":a["Style"],"Cat1":a["Cat1"],
                "Cat4":a["Cat4"],"Size":a["Size"],"opening":op,"sold":sd,
                "closing":closing.get(ic,0),"avg_inv":avg_inv,"gm":gmt.get(ic,0),
                "ros":ros,"in_stock":1 if op>0 else 0})
    df=pd.DataFrame(led)
    log(f"ledger built {len(df):,} rows, {df['in_stock'].sum():,} in-stock style-months "
        f"(ROS on avg inventory, capped {C.ROS_CAP})")
    return df, [str(m) for m in months]

def write_excel(LEDGER, fname="opening_inventory.xlsx"):
    path=os.path.join(HERE,fname)
    if LEDGER.empty: return None
    try:
        import openpyxl
        mon=LEDGER.groupby("month").agg(opening=("opening","sum"),sold=("sold","sum"),
            closing=("closing","sum"),gm=("gm","sum")).reset_index()
        mon["ROS"]=(mon["sold"]/((mon["opening"]+mon["closing"])/2)).round(2)
        cat=LEDGER.groupby(["month","Cat4","Cat1"]).agg(opening=("opening","sum"),
            sold=("sold","sum"),closing=("closing","sum")).reset_index()
        cat["ROS"]=(cat["sold"]/((cat["opening"]+cat["closing"])/2)).round(2)
        sty=LEDGER.groupby(["month","Style"]).agg(opening=("opening","sum"),
            sold=("sold","sum"),closing=("closing","sum")).reset_index()
        sty["ROS"]=(sty["sold"]/((sty["opening"]+sty["closing"])/2)).round(2)
        wb=openpyxl.Workbook()
        for i,(name,d) in enumerate([("Monthly",mon),("By Category",cat),("By Style",sty),("By ICODE",LEDGER)]):
            ws=wb.active if i==0 else wb.create_sheet(); ws.title=name
            ws.append(list(d.columns))
            for r in d.itertuples(index=False):
                ws.append([None if (isinstance(v,float) and pd.isna(v)) else v for v in r])
        wb.save(path); log(f"{fname} written")
        return path
    except PermissionError:
        fail(f"{fname} is open in Excel - close and rerun"); return None
    except Exception as e:
        fail(f"inventory write failed: {e}"); return None
