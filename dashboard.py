"""
dashboard.py  -  RUN THIS.   python dashboard.py
Pages: Home (view / update data) | PO analysis | Sales analysis | Forecast
Masters live in ./data/ (append framework via data_manager).
Starts a public ngrok link automatically - no terminal setup needed.
"""
import warnings; warnings.simplefilter("ignore")
import os, sys, io, base64, datetime, subprocess, importlib

# ---------------------------------------------------------------- bootstrap
# Install anything missing and set the ngrok token, so this file just runs.

#NGROCK TOKEN HERE: get your own at https://dashboard.ngrok.com/get-started/your-authtoken
NGROK_TOKEN = "3GqpYGNdOpBjAnIt793xTeM8ruW_trqSh98JD7UfnCXofctn"

def _ensure(pkg, import_name=None):
    try:
        importlib.import_module(import_name or pkg); return True
    except ImportError:
        print(f"  installing {pkg} ...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
            importlib.invalidate_caches()
            importlib.import_module(import_name or pkg); return True
        except Exception as e:
            print(f"  could not install {pkg}: {e}"); return False

# run this folder's own modules, not stale copies in a parent directory
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE in sys.path: sys.path.remove(_HERE)
sys.path.insert(0, _HERE)
os.chdir(_HERE)

for _p, _i in [("pyarrow", "pyarrow"), ("pyngrok", "pyngrok"),
               ("openpyxl", "openpyxl"), ("pyxlsb", "pyxlsb")]:
    _ensure(_p, _i)
# ---------------------------------------------------------------- end bootstrap

import numpy as np, pandas as pd
import dash
from dash import dcc, html, dash_table, Input, Output, State
import plotly.graph_objects as go
import config as C
from logger import stage, log, fail, LOG_PATH
import data_loader, inventory_ledger as INV, forecast_engine as FE, ros_engine as RE
import data_manager as DM

def r2(df):
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]): df[c]=df[c].round(2)
    return df

# ---------------- PIPELINE (reads MASTERS; rebuildable) ----------------
DM.seed_if_needed()

def _prep_po(raw):
    """Master PO frame -> pipeline frame (same prep as data_loader)."""
    return data_loader.prep_po(raw)
def _prep_sales(raw):
    return data_loader.prep_sales(raw)

def _chan_filter(df, ch):
    if ch=="ALL" or "chan" not in df.columns: return df
    return df[df["chan"]==ch].copy()

BUNDLES={}
SOH=pd.DataFrame()
CAT=pd.DataFrame()
PO_ALL=None; SALES_ALL=None

def build_bundle(ch):
    po=_chan_filter(PO_ALL,ch); sales=_chan_filter(SALES_ALL,ch)
    if po is None or sales is None or po.empty or sales.empty: return None
    ledger,_=INV.build_ledger(po,sales)
    tags=FE.lifecycle_tags(po,sales,CAT)
    ros_st,ros_ss=RE.compute_ros(po,sales)
    # ---- v3 signal model: composite factor drives BOTH score and quantity ----
    hero_styles=[s for s,t in tags.items() if t in FE.HERO_TAGS]
    emg_styles=[s for s,t in tags.items() if t in FE.EMERGING_TAGS]
    liq_styles=[s for s,t in tags.items() if t in FE.LIQUIDATE_TAGS]
    hero=FE.signal_scores(hero_styles,po,sales,ros_st,"HERO")
    emerging=FE.signal_scores(emg_styles,po,sales,ros_st,"EMERGING")
    liquidation=FE.signal_scores(liq_styles,po,sales,ros_st,"EMERGING")
    hero=hero[hero["ros"]>0].copy()
    bar=hero["score"].median() if len(hero) else 0
    for D,flag in [(emerging,"is_emerging"),(liquidation,"is_liquidation")]:
        if len(D): D[flag]=D["score"]>=bar; D["bar"]=round(bar,1)
    emerging=emerging[emerging["ros"]>0].copy() if len(emerging) else emerging
    liquidation=liquidation[liquidation["ros"]>0].copy() if len(liquidation) else liquidation
    for D in (hero,emerging,liquidation):
        if len(D): D["tag"]=D.index.map(tags)
    qty=FE.signal_quantity(po,sales,tags,ros_st,LEDGER=ledger,ros_ss=ros_ss)
    doh=FE.drr_doh(sales,ledger,PO=po)
    gap,gst=FE.gap_list(doh,SOH,ros_ss,PO=po,seasons=SEASONS)
    return dict(PO=po,SALES=sales,LEDGER=ledger,TAGS=tags,
        HERO=hero,EMERGING=emerging,LIQUIDATION=liquidation,
        ROS_ST=ros_st,ROS_SS=ros_ss,QTY=qty,DOH=doh,GAP=gap,GAP_STATUS=gst,
        HERO_MEDIAN=(hero["score"].median() if len(hero) else 0))

SEASONS=pd.Series(dtype=object)

def rebuild_all():
    """(Re)load masters and rebuild every channel bundle. Called at boot and after data updates."""
    global PO_ALL,SALES_ALL,CAT,SOH,BUNDLES,SEASONS
    stage("LOAD masters")
    PO_ALL=_prep_po(DM.load_po_master())
    SALES_ALL=_prep_sales(DM.load_sales_master())
    CAT=data_loader.load_catalogue(DM.LATEST_CAT)
    SOH=data_loader.load_soh_path(DM.LATEST_SOH)
    SEASONS=data_loader.season_map(SOH,PO_ALL,SALES_ALL)   # SOH -> PO -> Sales
    for ch in ["ALL","SOR","MNOW"]:
        stage(f"BUNDLE {ch}"); BUNDLES[ch]=build_bundle(ch)
    stage("READY")

rebuild_all()

def bundle(ch):
    b=BUNDLES.get(ch)
    return b if b is not None else BUNDLES["ALL"]

# ---------------- THEME HELPERS ----------------
def card(*ch,pad="14px"):
    return html.Div(style={"backgroundColor":C.PANEL,"borderRadius":"8px","padding":pad,"border":f"1px solid {C.LINE}"},children=list(ch))
def kpi(label,val,sub=""):
    return html.Div(style={"flex":"1","padding":"14px 18px","backgroundColor":C.PANEL,"borderRadius":"8px",
        "border":f"1px solid {C.LINE}","borderTop":f"3px solid {C.BURG}"},children=[
        html.Div(label,style={"color":C.MUT,"fontSize":"10px","letterSpacing":"1px","textTransform":"uppercase"}),
        html.Div(val,style={"color":C.TXT,"fontSize":"23px","fontWeight":"700","fontFamily":"Georgia,serif","margin":"2px 0"}),
        html.Div(sub,style={"color":C.BURG_L,"fontSize":"11px"})])
def note(t):
    return html.Div(t,style={"color":C.MUT,"fontSize":"11px","fontStyle":"italic","margin":"2px 0 12px 0"})
def headb(t):
    return html.Div(style={"backgroundColor":C.PANEL2,"borderLeft":f"4px solid {C.BURG}","padding":"10px 14px",
        "margin":"4px 0 14px 0","borderRadius":"4px","color":C.TXT,"fontSize":"13px"},children=t)
def h4(t):
    return html.H4(t,style={"color":C.BURG_L,"fontFamily":"Georgia","fontSize":"14px","marginBottom":"6px"})
def dl_btn(id_,label="Download Excel"):
    return html.Button(label,id=id_,style={"backgroundColor":C.BURG,"color":"#FFF","border":"none",
        "padding":"7px 14px","borderRadius":"6px","fontSize":"11px","cursor":"pointer","marginBottom":"8px"})
def dtable(df,page=12):
    df=r2(df.copy())
    return dash_table.DataTable(data=df.to_dict("records"),columns=[{"name":c,"id":c} for c in df.columns],
        page_size=page,sort_action="native",filter_action="native",
        style_header={"backgroundColor":C.BURG_D,"color":"#FFF","fontWeight":"700","fontSize":"11px","border":"none"},
        style_cell={"backgroundColor":C.PANEL,"color":C.TXT,"border":f"1px solid {C.LINE}","fontSize":"11px",
            "padding":"7px","textAlign":"left","maxWidth":"170px"},
        style_data_conditional=[{"if":{"row_index":"odd"},"backgroundColor":C.PANEL2}])
def _bar(g,x,y,title,color=None,horiz=False):
    color=color or C.BURG
    if horiz:
        f=go.Figure(go.Bar(y=g[x].astype(str),x=g[y],orientation="h",marker_color=color,text=g[y].round(0),textposition="outside"))
    else:
        f=go.Figure(go.Bar(x=g[x].astype(str),y=g[y],marker_color=color,text=g[y].round(0),textposition="outside"))
    f.update_layout(title=dict(text=title,font=dict(color=C.TXT,size=13)),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),
        height=300,margin=dict(l=10,r=14,t=40,b=10),xaxis=dict(gridcolor=C.LINE),yaxis=dict(gridcolor=C.LINE))
    if not horiz: f.update_xaxes(tickangle=-45)
    return dcc.Graph(figure=f,config={"displayModeBar":False})
def _grid(*items):
    return html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"14px","marginBottom":"14px"},
                    children=[card(i) for i in items])

# ---------------- APP + NAV ----------------
app=dash.Dash(__name__, suppress_callback_exceptions=True); app.title="Myntra Demand Intelligence Dashboard"
RLBL={"display":"inline-block","marginRight":"4px","padding":"6px 14px","color":C.TXT,"fontSize":"13px",
    "cursor":"pointer","borderRadius":"6px","backgroundColor":C.PANEL2,"border":f"1px solid {C.LINE}"}
NAVBTN={"backgroundColor":"transparent","border":"none","color":C.MUT,"fontSize":"13px","cursor":"pointer",
    "padding":"8px 16px","borderRadius":"6px"}
NAVBTN_ON={**NAVBTN,"backgroundColor":C.BURG,"color":"#FFF","fontWeight":"700"}
TPLBTN={"backgroundColor":C.PANEL2,"color":C.TXT,"border":"1px solid "+C.LINE,
    "padding":"6px 12px","borderRadius":"6px","fontSize":"11px","cursor":"pointer"}

app.layout=html.Div(style={"backgroundColor":C.BG,"minHeight":"100vh","fontFamily":"Helvetica,Arial,sans-serif"},children=[
    dcc.Store(id="page",data="home"), dcc.Store(id="chan_store",data="ALL"),
    dcc.Store(id="upload_kind",data=None),
    dcc.Download(id="dl_hero"),dcc.Download(id="dl_emg"),dcc.Download(id="dl_liq"),
    dcc.Download(id="dl_gap"),dcc.Download(id="dl_repl"),dcc.Download(id="dl_log"),dcc.Download(id="dl_tpl"),
    html.Div(style={"backgroundColor":C.PANEL,"borderBottom":f"2px solid {C.BURG}","padding":"12px 28px",
        "display":"flex","justifyContent":"space-between","alignItems":"center"},children=[
        html.Div(style={"display":"flex","gap":"6px","alignItems":"center"},children=[
            html.Div("Myntra Demand Intelligence Dashboard",style={"color":C.TXT,"fontSize":"17px","fontWeight":"700",
                "fontFamily":"Georgia,serif","marginRight":"18px"}),
            html.Button("Home",id="nav_home",style=NAVBTN_ON),
            html.Button("PO analysis",id="nav_po",style=NAVBTN),
            html.Button("Sales analysis",id="nav_sales",style=NAVBTN),
            html.Button("Forecast",id="nav_fc",style=NAVBTN)]),
        html.Div(style={"display":"flex","gap":"8px","alignItems":"center"},children=[
            html.Span("CHANNEL",style={"color":C.MUT,"fontSize":"10px","letterSpacing":"1.5px"}),
            dcc.RadioItems(id="chan",options=[{"label":"All","value":"ALL"},{"label":"SOR","value":"SOR"},
                {"label":"MNOW","value":"MNOW"}],value="ALL",labelStyle=RLBL,inputStyle={"marginRight":"5px"})]),
    ]),
    html.Div(style={"padding":"18px 28px"},children=[dcc.Loading(html.Div(id="body"),type="default",color=C.BURG)]),
])

# ---------------- NAV CALLBACKS ----------------
@app.callback([Output("page","data"),Output("nav_home","style"),Output("nav_po","style"),
               Output("nav_sales","style"),Output("nav_fc","style")],
    [Input("nav_home","n_clicks"),Input("nav_po","n_clicks"),
     Input("nav_sales","n_clicks"),Input("nav_fc","n_clicks")],prevent_initial_call=True)
def _nav(h,p,s,f):
    trg=dash.callback_context.triggered[0]["prop_id"].split(".")[0]
    page={"nav_home":"home","nav_po":"po","nav_sales":"sales","nav_fc":"fc"}[trg]
    st=[NAVBTN_ON if page==x else NAVBTN for x in ["home","po","sales","fc"]]
    return page,*st

@app.callback(Output("chan_store","data"),Input("chan","value"))
def _set_chan(ch): return ch or "ALL"

@app.callback(Output("body","children"),[Input("page","data"),Input("chan_store","data")])
def render(page,ch):
    try:
        ch=ch or "ALL"
        if page=="po": return po_page(ch)
        if page=="sales": return sales_page(ch)
        if page=="fc": return forecast_page()
        return home_page()
    except Exception as e:
        import traceback; fail(traceback.format_exc())
        return card(html.Div("Error: "+str(e),style={"color":C.RED}))

# ---------------- HOME PAGE (view / update) ----------------
def home_page():
    fr=DM.freshness()
    fresh=card(html.Div([h4("Current data"),
        dtable(pd.DataFrame([{"Data":k,"Coverage":v} for k,v in fr.items()]),page=4),
        note("The analysis pages reflect exactly this data.")]))
    hist=DM.merge_history(8)
    histblk=card(html.Div([h4("Recent data updates"),
        dtable(hist,page=8) if len(hist) else html.Div("No updates yet.",style={"color":C.MUT})]))
    upload=card(html.Div([h4("Update data"),
        note("Pick the file type, browse the file, review the preview, then confirm. "
             "PO appends new invoices only. Sales replaces overlapping months (re-exports carry corrections). "
             "SOH and Catalogue are full replacements."),
        dcc.RadioItems(id="up_kind",options=[{"label":" New PO file","value":"PO"},
            {"label":" New Sales file","value":"Sales"},{"label":" Latest SOH","value":"SOH"},
            {"label":" Catalogue","value":"Catalogue"}],value="PO",
            labelStyle={"display":"block","color":C.TXT,"fontSize":"13px","margin":"4px 0"}),
        dcc.Upload(id="uploader",children=html.Div(["Drag & drop or ",html.B("browse a file")],
            style={"color":C.MUT}),style={"border":f"2px dashed {C.LINE}","borderRadius":"8px",
            "padding":"28px","textAlign":"center","margin":"10px 0","cursor":"pointer"}),
        dcc.Loading(html.Div(id="up_preview"),color=C.BURG),
        html.Div(id="up_result"),
    ]))
    # ---- DATA NOTE: neutral, factual flag when the extract looks incomplete ----
    notes=[]
    try:
        b=bundle("ALL"); rs=b["ROS_SS"]["bucket"].value_counts().to_dict()
        fs=rs.get("supply_constrained",0); ex=rs.get("excluded",0)
        if fs:
            notes.append(f"{fs:,} style-sizes recorded sales above the deliveries captured in the PO "
                         f"report. They are treated as fully sold (100%). Worth confirming that every "
                         f"delivery route is included in the extract.")
        if ex:
            notes.append(f"{ex:,} style-sizes have sales but no delivery record yet, so they sit outside "
                         f"the rate calculation until a PO for them arrives.")
    except Exception:
        pass
    noteblk=card(html.Div([h4("Data note"),
        html.Div([html.Div("- "+n,style={"color":C.YEL,"fontSize":"12px","margin":"4px 0"}) for n in notes]
                 if notes else html.Div("No data issues detected.",style={"color":C.GREEN,"fontSize":"12px"})),
        note("Shown so the analysis is read with the right context. Everything else is unaffected.")]))

    # ---- TEMPLATES + INSTRUCTIONS ----
    steps=[("1. Check the data","The 'Current data' panel shows exactly what the analysis reflects."),
           ("2. Update when new files arrive","Pick the file type, browse the file, review the preview, confirm."),
           ("3. PO files add on","Only invoices not already stored are appended - re-uploading is safe."),
           ("4. Sales files replace the month","A re-export corrects the whole month rather than doubling it."),
           ("5. SOH and Catalogue replace","These are snapshots, so the newest file wins."),
           ("6. Read the analysis","PO analysis, Sales analysis and Forecast update automatically.")]
    helpblk=card(html.Div([h4("How to use this"),
        html.Div([html.Div([html.B(t,style={"color":C.TXT,"fontSize":"12px"}),
                            html.Div(d,style={"color":C.MUT,"fontSize":"11px","marginBottom":"6px"})])
                  for t,d in steps]),
        html.Div(style={"height":"8px"}),
        h4("Templates"),
        note("Download a blank template to see the exact columns each upload needs."),
        html.Div(style={"display":"flex","gap":"8px","flexWrap":"wrap"},children=[
            html.Button("PO template",id="tpl_po",style=TPLBTN),
            html.Button("Sales template",id="tpl_sales",style=TPLBTN),
            html.Button("SOH template",id="tpl_soh",style=TPLBTN)]),
    ]))

    # ---- PO reconciliation: every unit traced ----
    try:
        recon=FE.po_reconciliation(DM.load_po_master(),PO_ALL,bundle("ALL")["TAGS"])
        reconblk=card(html.Div([h4("Where every delivered unit went"),
            dtable(recon,page=6),
            note("Traces the PO file through to the forecast population so nothing is unaccounted for.")]))
    except Exception:
        reconblk=html.Div()
    return html.Div([
        html.H3("Home",style={"color":C.TXT,"fontFamily":"Georgia","fontSize":"16px"}),
        headb("View the analysis from the pages above, or update the underlying data here."),
        noteblk, html.Div(style={"height":"14px"}),
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"14px"},children=[
            html.Div([fresh,html.Div(style={"height":"14px"}),reconblk,
                      html.Div(style={"height":"14px"}),histblk,
                      html.Div(style={"height":"14px"}),helpblk]), upload]),
    ])

def _parse_upload(contents, filename):
    ctype, b64 = contents.split(",",1)
    raw = base64.b64decode(b64)
    if filename.lower().endswith(".xlsb"):
        return raw, None
    xl=pd.ExcelFile(io.BytesIO(raw))
    sheet="Myntra SOR and MNOW" if "Myntra SOR and MNOW" in xl.sheet_names else xl.sheet_names[0]
    df=pd.read_excel(xl,sheet_name=sheet)
    df.columns=[str(c).strip() for c in df.columns]
    return raw, df

@app.callback(Output("up_preview","children"),
    [Input("uploader","contents")],[State("uploader","filename"),State("up_kind","value")],
    prevent_initial_call=True)
def _preview(contents, filename, kind):
    if not contents: return None
    try:
        raw, df = _parse_upload(contents, filename)
        if kind in ("PO","Sales") and df is None:
            return html.Div("This file type needs an .xlsx export.",style={"color":C.RED})
        if kind in ("PO","Sales","SOH") and df is not None:
            ok,msg=DM.validate(kind,df)
            if not ok: return html.Div(f"REJECTED: {msg}",style={"color":C.RED,"fontWeight":"700"})
        if kind=="PO":
            pv=DM.preview_po(df)
            bf=pv.get('backfilled_fields',0); bfr=pv.get('backfilled_rows',0)
            txt=f"{filename}: adds {pv['new_invoices']} new invoices / {pv['new_rows']:,} rows ({pv['units']:,} units)."
            if bf: txt+=f" Backfills {bf:,} missing fields on {bfr:,} existing rows."
            txt+=f" Skips {pv['skipped_existing']:,} unchanged rows."
        elif kind=="Sales":
            pv=DM.preview_sales(df)
            txt=(f"{filename}: months {pv['months_in_file']}. Will REPLACE {pv['months_replaced'] or 'none'}, "
                 f"add {pv['months_added'] or 'none'}. {pv['rows']:,} rows.")
        else:
            txt=f"{filename}: will replace the current {kind} file."
        return html.Div([html.Div(txt,style={"color":C.YEL,"fontSize":"12px","margin":"6px 0"}),
            html.Button("Confirm and apply",id="up_confirm",n_clicks=0,style={"backgroundColor":C.GREEN,
                "color":"#FFF","border":"none","padding":"8px 16px","borderRadius":"6px","cursor":"pointer"})])
    except Exception as e:
        return html.Div(f"Could not read file: {e}",style={"color":C.RED})

@app.callback(Output("up_result","children"),
    Input("up_confirm","n_clicks"),
    [State("uploader","contents"),State("uploader","filename"),State("up_kind","value")],
    prevent_initial_call=True)
def _apply(n, contents, filename, kind):
    if not n or not contents: return None
    try:
        raw, df = _parse_upload(contents, filename)
        if kind=="PO": DM.apply_po(df)
        elif kind=="Sales": DM.apply_sales(df)
        elif kind=="SOH": DM.apply_soh(raw, filename)
        else: DM.apply_catalogue(raw, filename)
        rebuild_all()
        return html.Div("Applied. Analysis rebuilt on the updated data.",
            style={"color":C.GREEN,"fontWeight":"700","margin":"8px 0"})
    except Exception as e:
        import traceback; fail(traceback.format_exc())
        return html.Div(f"Merge failed: {e}",style={"color":C.RED})

# ---------------- PO PAGE ----------------
def _analysis_blocks(df,label,ch):
    b=bundle(ch); out=[]
    g=df.groupby(df["ym"].astype(str))["Qty"].sum().reset_index(); g.columns=["ym","Qty"]
    out.append(card(_bar(g,"ym","Qty",f"{label} by month")))
    row2=[]
    if "chan" in df.columns:
        c=df.groupby("chan")["Qty"].sum().reset_index(); c.columns=["chan","Qty"]
        row2.append(_bar(c,"chan","Qty",f"{label} by channel"))
    if "Cat1" in df.columns:
        c1=df.groupby("Cat1")["Qty"].sum().nlargest(8).reset_index(); c1.columns=["Cat1","Qty"]
        row2.append(_bar(c1,"Cat1","Qty",f"{label} by category (top 8)",horiz=True))
    if row2: out.append(_grid(*row2))
    row3=[]
    s=df.assign(Season=df["Style"].map(b["TAGS"])).groupby("Season")["Qty"].sum().reset_index()
    if len(s): row3.append(_bar(s,"Season","Qty",f"{label} by season"))
    if "Size" in df.columns:
        sz=df.groupby("Size")["Qty"].sum().nlargest(10).reset_index(); sz.columns=["Size","Qty"]
        row3.append(_bar(sz,"Size","Qty",f"{label} by size (top 10)"))
    if row3: out.append(_grid(*row3))
    top=df.groupby("Style")["Qty"].sum().nlargest(15).reset_index(); top.columns=["Style","Units"]
    out.append(html.Div([h4(f"Top 15 styles by {label.lower()}"),card(dtable(top,page=15))]))
    return out

def po_page(ch):
    b=bundle(ch); po=b["PO"]
    kpis=html.Div(style={"display":"flex","gap":"12px","marginBottom":"14px"},children=[
        kpi("Units delivered",f"{po['Qty'].sum():,.0f}","total PO"),
        kpi("Styles",f"{po['Style'].nunique():,}",""),
        kpi("Style-sizes",f"{po.groupby(['Style','Size']).ngroups:,}",""),
        kpi("Avg lot size",f"{po.groupby('Lot')['Qty'].sum().mean():,.0f}" if "Lot" in po.columns else "-","units/lot")])
    blocks=_analysis_blocks(po,"Units delivered",ch)
    extra=[]
    if "Lot" in po.columns:
        l=po.groupby("Lot")["Qty"].sum().reset_index(); l.columns=["Lot","Qty"]
        extra=[html.Div([h4("Lot sizes"),card(_bar(l.nlargest(15,"Qty"),"Lot","Qty","Top 15 lots by units",horiz=True))])]
    # ---------- deeper PO analysis ----------
    deep=[]
    # 1) reorder cadence + repeat rate
    lots_per=po.groupby("Style")["Lot"].nunique()
    repeat=(lots_per>1).mean()*100
    cad=pd.DataFrame({"Lots per style":lots_per.value_counts().sort_index().index,
                      "Styles":lots_per.value_counts().sort_index().values})
    # 2) new vs repeat styles by month
    first_seen=po.groupby("Style")["ym"].min()
    pm=po.assign(first=po["Style"].map(first_seen))
    pm["type"]=np.where(pm["ym"]==pm["first"],"New","Repeat")
    nvr=pm.groupby([pm["ym"].astype(str),"type"])["Qty"].sum().unstack(fill_value=0).reset_index()
    nvr.columns.name=None
    f_nvr=go.Figure()
    for col,colr in [("Repeat",C.BURG),("New",C.MUT)]:
        if col in nvr.columns:
            f_nvr.add_trace(go.Bar(x=nvr["ym"],y=nvr[col],name=col,marker_color=colr))
    f_nvr.update_layout(barmode="stack",title=dict(text="New vs repeat styles by month",font=dict(color=C.TXT,size=13)),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),height=300,
        margin=dict(l=10,r=14,t=40,b=10),xaxis=dict(gridcolor=C.LINE),yaxis=dict(gridcolor=C.LINE),
        legend=dict(font=dict(color=C.MUT)))
    f_nvr.update_xaxes(tickangle=-45)
    # 3) Pareto concentration
    sv=po.groupby("Style")["Qty"].sum().sort_values(ascending=False)
    cum=(sv.cumsum()/sv.sum()*100).reset_index(drop=True)
    top20=cum.iloc[max(int(len(cum)*0.2)-1,0)] if len(cum) else 0
    f_par=go.Figure(go.Scatter(y=cum.values,mode="lines",line=dict(color=C.BURG,width=2)))
    f_par.update_layout(title=dict(text=f"Concentration - top 20% of styles = {top20:.0f}% of units",
        font=dict(color=C.TXT,size=13)),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C.MUT),height=300,margin=dict(l=10,r=14,t=40,b=10),
        xaxis=dict(title="styles (ranked)",gridcolor=C.LINE),yaxis=dict(title="cumulative % of units",gridcolor=C.LINE))
    # 0) business growth - units and number of orders
    gm=po.groupby(po["ym"].astype(str)).agg(Units=("Qty","sum"),Orders=("Lot","nunique")).reset_index()
    gm.columns=["ym","Units","Orders"]
    f_gr=go.Figure()
    f_gr.add_trace(go.Bar(x=gm["ym"],y=gm["Units"],name="Units",marker_color=C.BURG))
    f_gr.add_trace(go.Scatter(x=gm["ym"],y=gm["Orders"],name="Orders (lots)",yaxis="y2",
        mode="lines+markers",line=dict(color=C.YEL,width=2)))
    f_gr.update_layout(title=dict(text="Business trend - units and order count",font=dict(color=C.TXT,size=13)),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),height=320,
        margin=dict(l=10,r=50,t=40,b=10),xaxis=dict(gridcolor=C.LINE),yaxis=dict(title="units",gridcolor=C.LINE),
        yaxis2=dict(title="orders",overlaying="y",side="right",showgrid=False),
        legend=dict(font=dict(color=C.MUT)))
    f_gr.update_xaxes(tickangle=-45)
    deep.append(html.Div([h4("Is the business growing?"),
        card(dcc.Graph(figure=f_gr,config={"displayModeBar":False})),
        note("Units show scale; order count shows how often Myntra places business.")]))
    deep.append(html.Div([h4("Ordering behaviour"),
        html.Div(f"Repeat rate: {repeat:.0f}% of styles ordered more than once",
                 style={"color":C.BURG,"fontSize":"12px","marginBottom":"6px"}),
        _grid(dcc.Graph(figure=f_nvr,config={"displayModeBar":False}),
              dcc.Graph(figure=f_par,config={"displayModeBar":False}))]))
    # 4) lead time (invoice -> delivery), integer days
    if "inv" in po.columns and "dlv" in po.columns:
        lt=(po["dlv"]-po["inv"]).dt.days
        lt=lt[(lt>=0)&(lt<=120)]
        if len(lt):
            lm=po.assign(lead=(po["dlv"]-po["inv"]).dt.days)
            lm=lm[(lm["lead"]>=0)&(lm["lead"]<=120)]
            g=lm.groupby(lm["ym"].astype(str))["lead"].median().round(0).reset_index()
            g.columns=["ym","Median lead days"]
            deep.append(html.Div([h4("Delivery lead time"),
                html.Div(f"Median {lt.median():.0f} days from invoice to delivery",
                         style={"color":C.BURG,"fontSize":"12px","marginBottom":"6px"}),
                card(_bar(g,"ym","Median lead days","Median lead time by month (days)")),
                note("Long or rising lead times reduce how quickly a reorder can reach the platform.")]))
    # 5) how Myntra buys: lots per style + gap between lots
    lc=lots_per.value_counts().sort_index()
    lc=lc[lc.index<=8]
    lcd=pd.DataFrame({"Lots":lc.index.astype(str),"Styles":lc.values})
    gaps=[]
    for st,g in po.sort_values("lot_seq").groupby("Style"):
        dts=g.groupby("Lot")["date_used"].min().sort_values() if "date_used" in g.columns else None
        if dts is None or len(dts)<2: continue
        gaps.extend(dts.diff().dropna().dt.days.tolist())
    gaps=[x for x in gaps if 0<x<365]
    cad_txt=f"Median {int(np.median(gaps))} days between lots" if gaps else "Lot timing unavailable"
    gp=None
    if gaps:
        gb=pd.cut(pd.Series(gaps),[0,15,30,45,60,90,365],
                  labels=["<15d","15-30d","30-45d","45-60d","60-90d","90d+"])
        gdf=gb.value_counts().sort_index().reset_index(); gdf.columns=["Gap","Reorders"]
        gp=_bar(gdf,"Gap","Reorders","Time between reorders")
    row=[_bar(lcd,"Lots","Styles","How many styles get ordered N times")]
    if gp is not None: row.append(gp)
    deep.append(html.Div([h4("How Myntra buys"),
        html.Div(cad_txt,style={"color":C.BURG,"fontSize":"12px","marginBottom":"6px"}),
        _grid(*row),
        note("A long tail at 1 lot means most styles are one-time buys; the repeat core is what the Hero table targets.")]))
    return html.Div([html.H3("PO analysis",style={"color":C.TXT,"fontFamily":"Georgia","fontSize":"16px"}),
        headb("What Globus has delivered to Myntra."),kpis,*blocks,*extra,*deep])

# ---------------- SALES PAGE ----------------
def sales_page(ch):
    b=bundle(ch); sa=b["SALES"]; po=b["PO"]
    kpis=html.Div(style={"display":"flex","gap":"12px","marginBottom":"14px"},children=[
        kpi("Units sold",f"{sa['Qty'].sum():,.0f}","Myntra sales"),
        kpi("Styles selling",f"{sa['Style'].nunique():,}",""),
        kpi("Delivered",f"{po['Qty'].sum():,.0f}","PO units"),
        kpi("Avg monthly sales",f"{sa.groupby(sa['ym'].astype(str))['Qty'].sum().mean():,.0f}","units per month")])
    blocks=_analysis_blocks(sa,"Units sold",ch)
    ps=po.groupby(po["ym"].astype(str))["Qty"].sum().rename("Delivered")
    ss=sa.groupby(sa["ym"].astype(str))["Qty"].sum().rename("Sold")
    cmp=pd.concat([ps,ss],axis=1).fillna(0).reset_index(); cmp.columns=["Month","Delivered","Sold"]; cmp=cmp.sort_values("Month")
    f=go.Figure()
    f.add_trace(go.Bar(x=cmp["Month"],y=cmp["Delivered"],name="Delivered",marker_color=C.MUT))
    f.add_trace(go.Bar(x=cmp["Month"],y=cmp["Sold"],name="Sold",marker_color=C.BURG))
    f.update_layout(barmode="group",title=dict(text="Delivered vs Sold by month",font=dict(color=C.TXT,size=13)),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),height=340,
        margin=dict(l=10,r=14,t=40,b=10),xaxis=dict(gridcolor=C.LINE),yaxis=dict(gridcolor=C.LINE),
        legend=dict(font=dict(color=C.MUT)))
    f.update_xaxes(tickangle=-45)
    gapblk=html.Div([h4("Supply vs demand"),card(dcc.Graph(figure=f,config={"displayModeBar":False})),
        note("Sales and recorded deliveries are shown side by side. Where they diverge, see the data note on the Home page.")])
    smix=[]
    if "Size" in po.columns and "Size" in sa.columns:
        a=po.groupby("Size")["Qty"].sum(); a=a/a.sum()*100
        c=sa.groupby("Size")["Qty"].sum(); c=c/c.sum()*100
        mix=pd.concat([a.rename("Shipped %"),c.rename("Sold %")],axis=1).fillna(0)
        mix=mix.loc[mix.sum(axis=1).nlargest(10).index].reset_index(); mix.columns=["Size","Shipped %","Sold %"]
        mix["Gap"]=(mix["Sold %"]-mix["Shipped %"]).round(1)
        f2=go.Figure()
        f2.add_trace(go.Bar(x=mix["Size"].astype(str),y=mix["Shipped %"],name="Shipped %",marker_color=C.MUT))
        f2.add_trace(go.Bar(x=mix["Size"].astype(str),y=mix["Sold %"],name="Sold %",marker_color=C.BURG))
        f2.update_layout(barmode="group",title=dict(text="Size mix: shipped vs sold",font=dict(color=C.TXT,size=13)),
            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),height=320,
            margin=dict(l=10,r=14,t=40,b=10),xaxis=dict(gridcolor=C.LINE),yaxis=dict(gridcolor=C.LINE),
            legend=dict(font=dict(color=C.MUT)))
        smix=[html.Div([h4("Size mix - are we shipping what sells?"),card(dcc.Graph(figure=f2,config={"displayModeBar":False})),
            card(dtable(mix,page=10)),note("Positive Gap = sells more than we ship (under-supplied).")])]
    # ================= COMMERCIAL PERFORMANCE =================
    comm=[]
    esp=pd.to_numeric(sa.get("TTL ESP"),errors="coerce")
    mrp=pd.to_numeric(sa.get("TTL MRP"),errors="coerce")
    rgm=pd.to_numeric(sa.get("TTL RGM"),errors="coerce")
    has_disc = esp is not None and mrp is not None and mrp.notna().any()
    if has_disc:
        s=sa.assign(_esp=esp,_mrp=mrp)
        s=s[(s["_mrp"]>0)&(s["_esp"]>=0)]
        # ---- discount depth ----
        dm=s.groupby(s["ym"].astype(str)).apply(
            lambda g:(1-g["_esp"].sum()/g["_mrp"].sum())*100,include_groups=False).reset_index()
        dm.columns=["ym","Discount %"]; dm["Discount %"]=dm["Discount %"].round(1)
        dc=s.groupby("Cat1").apply(
            lambda g:(1-g["_esp"].sum()/g["_mrp"].sum())*100,include_groups=False).nlargest(8).reset_index()
        dc.columns=["Cat1","Discount %"]; dc["Discount %"]=dc["Discount %"].round(1)
        overall=(1-s["_esp"].sum()/s["_mrp"].sum())*100
        comm.append(html.Div([h4("Are we discounting to move stock?"),
            html.Div(f"Overall discount depth: {overall:.1f}% off MRP",
                     style={"color":C.BURG,"fontSize":"12px","marginBottom":"6px"}),
            _grid(_bar(dm,"ym","Discount %","Discount depth by month (%)"),
                  _bar(dc,"Cat1","Discount %","Deepest-discount categories (%)",horiz=True)),
            note("Discount depth = 1 - selling price / MRP. Rising depth means volume is being bought with markdown.")]))
    # ---- margin vs volume ----
    if rgm is not None and rgm.notna().any():
        s2=sa.assign(_rgm=rgm)
        mc=s2.groupby("Cat1").agg(Units=("Qty","sum"),Margin=("_rgm","sum")).reset_index()
        mc=mc[mc["Units"]>0].nlargest(10,"Units")
        mc["Margin per unit"]=(mc["Margin"]/mc["Units"]).round(0)
        f2=go.Figure()
        f2.add_trace(go.Bar(x=mc["Cat1"].astype(str),y=mc["Units"],name="Units",marker_color=C.MUT))
        f2.add_trace(go.Scatter(x=mc["Cat1"].astype(str),y=mc["Margin per unit"],name="Margin/unit",
            yaxis="y2",mode="lines+markers",line=dict(color=C.BURG,width=2)))
        f2.update_layout(title=dict(text="Volume vs margin per unit, by category",font=dict(color=C.TXT,size=13)),
            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color=C.MUT),height=340,
            margin=dict(l=10,r=50,t=40,b=10),xaxis=dict(gridcolor=C.LINE),
            yaxis=dict(title="units",gridcolor=C.LINE),
            yaxis2=dict(title="margin/unit",overlaying="y",side="right",showgrid=False),
            legend=dict(font=dict(color=C.MUT)))
        f2.update_xaxes(tickangle=-45)
        comm.append(html.Div([h4("Which categories actually make money?"),
            card(dcc.Graph(figure=f2,config={"displayModeBar":False})),
            card(dtable(mc[["Cat1","Units","Margin per unit"]],page=10)),
            note("High volume with thin margin per unit is a trap - it looks like success in units.")]))
    return html.Div([html.H3("Sales analysis",style={"color":C.TXT,"fontFamily":"Georgia","fontSize":"16px"}),
        headb("What actually sold on Myntra."),kpis,*blocks,gapblk,*smix,*comm])

# ---------------- FORECAST PAGE ----------------
def forecast_page():
    thr=[{"label":l,"value":v} for l,v in [("50+","50"),("60+","60"),("70+","70"),("Median","median"),("Top 20%","top20")]]
    doh=[{"label":l,"value":v} for l,v in [("0 days","0"),("1-7","1-7"),("8-14","8-14"),("15+","15+")]]
    def ctrl(lbl,cid,opts,val):
        return html.Div(style={"display":"flex","alignItems":"center","gap":"8px"},children=[
            html.Span(lbl,style={"color":C.MUT,"fontSize":"11px"}),
            dcc.RadioItems(id=cid,options=opts,value=val,inline=True,
                labelStyle={"marginRight":"10px","color":C.TXT,"fontSize":"11px"},inputStyle={"marginRight":"4px"})])
    fh=" to ".join([C.FH_MONTHS[0],C.FH_MONTHS[-1]])
    return html.Div([
        html.H3("Forecast - what Myntra will reorder, "+fh,style={"color":C.TXT,"fontFamily":"Georgia","fontSize":"16px"}),
        html.Div(style={"backgroundColor":C.PANEL,"borderRadius":"8px","padding":"12px 16px",
            "border":"1px solid "+C.LINE,"marginBottom":"14px","display":"flex","gap":"28px","flexWrap":"wrap"},children=[
            ctrl("Hero score:","hero_thr",thr,"median"),
            ctrl("Emerging / Liquidation score:","emg_thr",thr,"median"),
            ctrl("DOH bucket:","doh_bucket",doh,"1-7")]),
        dcc.Loading(html.Div(id="fc_content"),type="default",color=C.BURG),
    ])

@app.callback(Output("fc_content","children"),
    [Input("hero_thr","value"),Input("emg_thr","value"),Input("doh_bucket","value"),Input("chan_store","data")])
def render_forecast_content(hero_thr,emg_thr,doh_bucket,ch):
    try:
        return forecast_content(hero_thr or "median",emg_thr or "median",doh_bucket or "1-7",ch or "ALL")
    except Exception as e:
        import traceback; fail(traceback.format_exc())
        return card(html.Div("Error: "+str(e),style={"color":C.RED}))

def _hero_list(mode,ch):
    b=bundle(ch); d=FE._apply_threshold(b["HERO"],mode)
    return d.sort_values("score",ascending=False)
def _emerging_list(mode,ch):
    b=bundle(ch)
    if not len(b["EMERGING"]): return pd.DataFrame()
    ref=b["HERO_MEDIAN"] if mode=="median" else None
    d=FE._apply_threshold(b["EMERGING"],mode,ref_median=ref)
    return d.sort_values("score",ascending=False) if len(d) else d
def _liquidation_list(mode,ch):
    b=bundle(ch)
    if not len(b["LIQUIDATION"]): return pd.DataFrame()
    ref=b["HERO_MEDIAN"] if mode=="median" else None
    d=FE._apply_threshold(b["LIQUIDATION"],mode,ref_median=ref)
    return d.sort_values("score",ascending=False) if len(d) else d

def _table_for(pop,ch):
    b=bundle(ch)
    empty=pd.DataFrame({"Style":[],"Size":[],"Season":[],"ROS %":[],"Units sold":[],"Qty if reordered":[],"Expected units":[],"Score":[]})
    if not len(pop): return empty
    q=b["QTY"][b["QTY"]["Style"].isin(set(pop.index))].copy()
    if not len(q): return empty
    r=b["ROS_SS"][["Style","Size","ROS_weighted","total_sales"]]
    q=q.merge(r,on=["Style","Size"],how="left")
    q["Season"]=q["Style"].map(b["TAGS"])
    q=q.merge(pop[["score"]],left_on="Style",right_index=True,how="left")
    # a size with no sales should not be reordered, even if its style qualifies
    if "total_sales" in q.columns:
        q=q[q["total_sales"].fillna(0)>0]
    if "ROS_weighted" in q.columns:
        q=q[q["ROS_weighted"].fillna(0)>0]
    if not len(q): return empty
    q=q.sort_values(["score","qty_2mo"],ascending=False)
    cols=["Style","Size","Season","ROS_weighted","total_sales","qty_2mo","reorder_prob","expected_units","range_low","range_high","score"]
    cols=[c for c in cols if c in q.columns]
    out=q[cols].copy()
    ren={"ROS_weighted":"ROS %","total_sales":"Units sold","qty_2mo":"Qty if reordered",
         "reorder_prob":"Reorder chance","expected_units":"Expected units",
         "range_low":"Range low","range_high":"Range high","score":"Score"}
    out=out.rename(columns=ren)
    return out

def forecast_content(hero_thr,emg_thr,doh_bucket,ch):
    b=bundle(ch)
    hero=_hero_list(hero_thr,ch); emg=_emerging_list(emg_thr,ch); liq=_liquidation_list(emg_thr,ch)
    hero_med=round(b["HERO"]["score"].median(),1) if len(b["HERO"]) else 0
    t_hero=_table_for(hero,ch); t_emg=_table_for(emg,ch); t_liq=_table_for(liq,ch)
    # FULL population forecast - does NOT move with the score threshold
    qall=b["QTY"]
    tot=qall["expected_units"].sum() if "expected_units" in qall.columns else qall["qty_2mo"].sum()
    # what the filtered tables below actually cover
    keep=set(hero.index)|set(emg.index)
    qk=b["QTY"][b["QTY"]["Style"].isin(keep)]
    tot_filtered=qk["expected_units"].sum() if "expected_units" in qk.columns else qk["qty_2mo"].sum()
    mtot=pd.DataFrame([
        {"Month":C.FH_MONTHS[0],"Expected":round(tot*0.52),"Range":f"{round(tot*0.52*0.85)} - {round(tot*0.52*1.15)}"},
        {"Month":C.FH_MONTHS[1],"Expected":round(tot*0.48),"Range":f"{round(tot*0.48*0.85)} - {round(tot*0.48*1.15)}"},
        {"Month":"2-Month Total","Expected":round(tot),"Range":f"{round(tot*0.85)} - {round(tot*1.15)}"}])
    rs=b["ROS_SS"]["bucket"].value_counts().to_dict() if len(b["ROS_SS"]) else {}
    REPL,RST=FE.replenishment_push(b["DOH"],SOH,PO=b["PO"],seasons=SEASONS)
    if RST=="ok" and len(REPL):
        repl_block=[h4("REPLENISHMENT - ship these now from Globus stock"),
                    html.Div(f"Shippable today: {int(REPL['Ship qty'].sum()):,} units across {len(REPL)} lines",
                             style={"color":C.GREEN,"fontSize":"12px","fontWeight":"600","marginBottom":"6px"}),
                    dl_btn("btn_repl"),card(dtable(REPL.head(30))),
                    note("Selling at Myntra, running low there, recent lot, and we hold the stock. "
                         "Ship qty = units needed to reach target cover, capped by what is in the warehouse. "
                         "Ordered by units at risk, so a constrained warehouse ships the biggest wins first.")]
    elif RST=="no_soh_file":
        repl_block=[h4("Replenishment - fulfillable from Globus warehouse"),
                    card(html.Div("Upload the SOH file (Home page) to enable this.",style={"color":C.YEL,"fontSize":"12px"}))]
    else:
        repl_block=[h4("Replenishment - fulfillable from Globus warehouse"),card(html.Div("No style-sizes in this DOH bucket.",style={"color":C.MUT}))]
    gap=b.get("GAP"); gst=b.get("GAP_STATUS")
    if gst=="ok" and gap is not None and len(gap):
        gap_block=[h4("SUPPLY GAP - selling on Myntra, EMPTY at Globus"),dl_btn("btn_gap"),card(dtable(gap.head(30))),
                   note("Selling fast at Myntra with no warehouse stock available to ship.")]
    elif gst=="no_soh_file":
        gap_block=[h4("SUPPLY GAP - selling on Myntra, EMPTY at Globus"),
                   card(html.Div("Upload the SOH file (Home page) to enable this.",style={"color":C.YEL,"fontSize":"12px"}))]
    else:
        gap_block=[h4("SUPPLY GAP - selling on Myntra, EMPTY at Globus"),card(html.Div("No gap style-sizes found.",style={"color":C.MUT}))]
    return html.Div([
        html.Div(style={"display":"flex","gap":"12px","marginBottom":"14px"},children=[
            kpi("Hero",str(len(hero)),"BS/PBS - reorder"),
            kpi("Emerging",str(len(emg)),"NSM - reorder"),
            kpi("Liquidation",str(len(liq)),"OSM/OLD - clear stock"),
            kpi("Channel",ch,"filter applied")]),
        note(f"Hero median score = {hero_med} (the bar Emerging & Liquidation must clear). "
             f"Score is a weighted blend of demand and ordering signals, tested against held-out months. "
             f"Styles measured: {rs.get('normal',0)} with a measured rate, "
             f"{rs.get('supply_constrained',0)} fully sold, {rs.get('excluded',0)} awaiting stock."),
        h4("Month-wise reorder total (full forecast)"), card(dtable(mtot,page=4)),
        html.Div(f"Of which, in the filtered lists below: {tot_filtered:,.0f} units "
                 f"across {len(keep):,} styles at the current score thresholds.",
                 style={"color":C.MUT,"fontSize":"11px","fontStyle":"italic","margin":"4px 0 12px 0"}),
        html.Div(style={"height":"14px"}),
        h4("1. HERO - proven core (BS/PBS)"),
        html.Div(f"Total quantity: {t_hero['Expected units'].sum():,.0f} expected units" if len(t_hero) else "",
                 style={"color":C.BURG,"fontSize":"12px","fontWeight":"600","marginBottom":"6px"}),
        dl_btn("btn_hero"), card(dtable(t_hero.head(25))),
        note("Qty if reordered = the lot size to place. Reorder chance = how often Myntra reorders this "
             "in a 2-month window. Expected units = the two multiplied, which is what the totals use."),
        html.Div(style={"height":"14px"}),
        h4("2. EMERGING - new styles performing like bestsellers (NSM)"),
        html.Div(f"Total quantity: {t_emg['Expected units'].sum():,.0f} expected units" if len(t_emg) else "",
                 style={"color":C.BURG,"fontSize":"12px","fontWeight":"600","marginBottom":"6px"}),
        dl_btn("btn_emg"), card(dtable(t_emg.head(25))),
        note("Reorder these. New styles already clearing the Hero median score."),
        html.Div(style={"height":"14px"}),
        h4("3. LIQUIDATION - aged but still selling (OSM/OLD)"),
        dl_btn("btn_liq"), card(dtable(t_liq.head(25))),
        note("DO NOT reorder. Clear the remaining stock at value."),
        html.Div(style={"height":"18px"}),
        *gap_block, html.Div(style={"height":"18px"}), *repl_block,
        html.Div(style={"height":"18px"}),
        html.Button("Download run log",id="btn_log",style={"backgroundColor":C.PANEL2,"color":C.TXT,
            "border":"1px solid "+C.LINE,"padding":"7px 14px","borderRadius":"6px","fontSize":"11px","cursor":"pointer"}),
    ])

# ---------------- DOWNLOADS (Style/Size/Season/Qty visible; rest hidden) ----------------
KEEP_VISIBLE=["Style","Size","Season","Qty if reordered","Expected units","Qty","Ship qty"]
def _excel_hidden(df,fname):
    import openpyxl
    from openpyxl.utils import get_column_letter
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine="openpyxl") as xl:
        df.to_excel(xl,sheet_name="Data",index=False,startrow=1)
        ws=xl.book["Data"]
        ws.cell(row=1,column=1).value="NOTE: extra columns are hidden - unhide in Excel to see ROS %, score, ranges etc."
        for i,cname in enumerate(df.columns,start=1):
            if cname not in KEEP_VISIBLE: ws.column_dimensions[get_column_letter(i)].hidden=True
            else: ws.column_dimensions[get_column_letter(i)].width=16
    buf.seek(0)
    return dcc.send_bytes(buf.getvalue(),fname)

def _pop_frame(kind,thr,ch):
    if kind=="hero": pop=_hero_list(thr,ch)
    elif kind=="emg": pop=_emerging_list(thr,ch)
    else: pop=_liquidation_list(thr,ch)
    return r2(_table_for(pop,ch))

@app.callback(Output("dl_hero","data"),Input("btn_hero","n_clicks"),
    State("hero_thr","value"),State("chan_store","data"),prevent_initial_call=True)
def _dl_hero(n,thr,ch):
    if not n: return None
    return _excel_hidden(_pop_frame("hero",thr or "median",ch or "ALL"),f"hero_{ch or 'ALL'}.xlsx")

@app.callback(Output("dl_emg","data"),Input("btn_emg","n_clicks"),
    State("emg_thr","value"),State("chan_store","data"),prevent_initial_call=True)
def _dl_emg(n,thr,ch):
    if not n: return None
    return _excel_hidden(_pop_frame("emg",thr or "median",ch or "ALL"),f"emerging_{ch or 'ALL'}.xlsx")

@app.callback(Output("dl_liq","data"),Input("btn_liq","n_clicks"),
    State("emg_thr","value"),State("chan_store","data"),prevent_initial_call=True)
def _dl_liq(n,thr,ch):
    if not n: return None
    return _excel_hidden(_pop_frame("liq",thr or "median",ch or "ALL"),f"liquidation_{ch or 'ALL'}.xlsx")

@app.callback(Output("dl_gap","data"),Input("btn_gap","n_clicks"),
    State("chan_store","data"),prevent_initial_call=True)
def _dl_gap(n,ch):
    if not n: return None
    b=bundle(ch or "ALL"); g=b.get("GAP")
    if g is None or not len(g): return None
    return _excel_hidden(r2(g.copy()),f"supply_gap_{ch or 'ALL'}.xlsx")

@app.callback(Output("dl_repl","data"),Input("btn_repl","n_clicks"),
    State("doh_bucket","value"),State("chan_store","data"),prevent_initial_call=True)
def _dl_repl(n,bucket,ch):
    if not n: return None
    b=bundle(ch or "ALL")
    repl,status=FE.replenishment_push(b["DOH"],SOH,PO=b["PO"],seasons=SEASONS)
    if status!="ok" or not len(repl): return None
    return _excel_hidden(r2(repl.copy()),f"replenishment_{ch or 'ALL'}.xlsx")

@app.callback(Output("dl_log","data"),Input("btn_log","n_clicks"),prevent_initial_call=True)
def _dl_log(n):
    if not n: return None
    try: lines=open(LOG_PATH,encoding="utf-8").read().splitlines()
    except Exception: lines=[]
    return dcc.send_data_frame(pd.DataFrame({"log":lines}).to_excel,"run_log.xlsx",index=False)

def _autofix_environment():
    """Install anything missing so no terminal setup is ever needed."""
    import importlib, subprocess, sys as _s
    for mod, pkg in [("pyarrow","pyarrow"), ("pyngrok","pyngrok"), ("openpyxl","openpyxl")]:
        try: importlib.import_module(mod)
        except ImportError:
            print(f"[setup] installing {pkg} (one-time) ...")
            try:
                subprocess.check_call([_s.executable,"-m","pip","install","-q",pkg])
                print(f"[setup] {pkg} ready")
            except Exception as e:
                print(f"[setup] could not install {pkg}: {e} (continuing)")

if __name__=="__main__":
    _autofix_environment()
    # public link by default; pass --local to skip it
    if "--local" not in sys.argv:
        try:
            from pyngrok import ngrok, conf
            if NGROK_TOKEN and "PASTE" not in NGROK_TOKEN:
                conf.get_default().auth_token = NGROK_TOKEN
            try: ngrok.kill()
            except Exception: pass
            url = ngrok.connect(C.PORT, "http").public_url
            print("\n" + "="*62)
            print("  PUBLIC LINK (share this):  " + url)
            print("  LOCAL:                     http://localhost:%s" % C.PORT)
            print("="*62 + "\n")
        except Exception as e:
            print("\n  ngrok unavailable (%s)" % str(e)[:120])
            print("  running locally only: http://localhost:%s\n" % C.PORT)
    else:
        print("\n  local only: http://localhost:%s\n" % C.PORT)
    app.run(debug=False, port=C.PORT, host="0.0.0.0")