"""Research models: trailing daily technicals and lagged observed on-chain fundamentals.

All comparisons within the adoption cohort share identical dates/assets/labels.
Monthly anchors, chronological purged holdout, full-label refit for live inference.
Universal returns-only screening is deliberately kept separate from these scores.
"""
from pathlib import Path
import base64,gzip,io,json,warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

METRICS=["PriceUSD","AdrActCnt","TxCnt","CapMrktCurUSD","SplyCur"]
PRICE=[f"{k}{p}" for p in (7,30,90) for k in ("mom","btc","rel")]
TECH=["ma50_gap","ma200_gap","rsi14","vol30","drawdown90"]
CORE=["address_growth","tx_growth"]
OPTIONAL=["supply_growth","valuation_gap"]
FUND=CORE+OPTIONAL
TECH_COLS=PRICE+TECH
FULL_COLS=TECH_COLS+FUND
HORIZONS=(180,365)
NAMES=["Logistic regression","Gradient boosting","Neural network"]

def daily_frame(records):
    """Provider identities must be validated by collector before this parser."""
    d=pd.DataFrame(records)
    if d.empty:return pd.DataFrame(columns=METRICS,index=pd.DatetimeIndex([],name="date"))
    d["date"]=pd.to_datetime(d.time,utc=True,format="mixed").dt.tz_convert(None).dt.normalize()
    if d.date.duplicated().any():raise ValueError("Duplicate daily observations")
    for col in METRICS:
        d[col]=pd.to_numeric(d[col],errors="coerce") if col in d else np.nan
        d[col]=d[col].where(d[col]>=0)
    d["PriceUSD"]=d.PriceUSD.where(d.PriceUSD>0)
    return d.set_index("date").sort_index()[METRICS].asfreq("D")

def log_ratio(a,b):
    return np.log(a.where(a>0)/b.where(b>0)).replace([np.inf,-np.inf],np.nan)

def rolling_growth(s):
    # At least 80% of each 30-day observation window; no filling gaps.
    a=s.rolling(30,min_periods=24).mean()
    return log_ratio(a,a.shift(30))

def features(d,btc):
    d=d.sort_index().asfreq("D")
    b=btc.reindex(d.index)
    p=d.PriceUSD
    f=pd.DataFrame(index=d.index)
    for k in (7,30,90):
        f[f"mom{k}"]=log_ratio(p,p.shift(k))
        f[f"btc{k}"]=log_ratio(b,b.shift(k))
        f[f"rel{k}"]=f[f"mom{k}"]-f[f"btc{k}"]
    for k in (50,200):f[f"ma{k}_gap"]=log_ratio(p,p.rolling(k,min_periods=k).mean())
    delta=p.diff(); up=delta.clip(lower=0).rolling(14,min_periods=14).mean(); down=(-delta.clip(upper=0)).rolling(14,min_periods=14).mean()
    f["rsi14"]=(up/(up+down)).where((up+down)>0)*100
    f["vol30"]=p.pct_change(fill_method=None).rolling(30,min_periods=30).std()*np.sqrt(365)
    f["drawdown90"]=p/p.rolling(90,min_periods=90).max()-1
    # Use only on-chain observations dated BEFORE the feature anchor; source is
    # retrospectively available history, not archived point-in-time release vintages.
    lag=d.shift(1)
    f["address_growth"]=rolling_growth(lag.AdrActCnt)
    f["tx_growth"]=rolling_growth(lag.TxCnt)
    f["supply_growth"]=log_ratio(lag.SplyCur,lag.SplyCur.shift(90))
    addr=lag.AdrActCnt.rolling(30,min_periods=24).mean()
    value=log_ratio(lag.CapMrktCurUSD,addr)
    f["valuation_gap"]=value-value.rolling(180,min_periods=120).median().shift(1)
    return f.replace([np.inf,-np.inf],np.nan)

def build_panel(frames):
    btc=frames["btc"].PriceUSD
    out=[]
    for a,d in frames.items():
        if a=="btc" or d.empty:continue
        f=features(d,btc);p=d.PriceUSD;b=btc.reindex(d.index)
        for h in HORIZONS:
            f[f"abs{h}"]=p.shift(-h)/p-1
            f[f"ret{h}"]=(1+f[f"abs{h}"])/(b.shift(-h)/b)-1
        f["asset"]=a
        f=f[f.index.is_month_end].dropna(subset=TECH_COLS).dropna(subset=[f"ret{h}" for h in HORIZONS],how="all")
        f.index.name="date";out.append(f.reset_index())
    return pd.concat(out,ignore_index=True).replace([np.inf,-np.inf],np.nan).sort_values(["date","asset"])

def load_panel():
    root=Path(__file__).parent
    meta=json.loads((root/"multifactor_provenance.json").read_text())
    payload=b"".join((root/name).read_bytes() for name in meta["files"])
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(payload))),parse_dates=["date"])

def estimators():
    # Optional supply/valuation fields use training-only median and missingness
    # indicators. Core network & technical fields must be observed.
    def preprocessing():return SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    return [make_pipeline(preprocessing(),StandardScaler(),LogisticRegression(max_iter=500,random_state=42)),
            make_pipeline(preprocessing(),HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=1,random_state=42)),
            make_pipeline(preprocessing(),StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),alpha=.03,max_iter=500,random_state=42))]

def split(d,h,cut):
    train=d[d.date+pd.Timedelta(days=h)<cut].copy()
    test=d[d.date>=cut].copy()
    if train.date.nunique()<24 or test.date.nunique()<6 or train.asset.nunique()<12 or test.asset.nunique()<10:
        raise ValueError("Insufficient independent training/test dates or asset coverage")
    return train,test

def evaluation(test,signal,name,h):
    q=test[["date","asset",f"ret{h}",f"abs{h}"]].copy()
    q["signal"]=signal
    q["win"]=q[f"ret{h}"]>0
    q=q.sort_values(["date","signal","asset"],ascending=[True,False,True])
    top=q[q.groupby("date").cumcount()<np.ceil(q.groupby("date").asset.transform("size")*.2)]
    report={"model":name,"auc":roc_auc_score(q.win,q.signal),"hit":float(top.win.mean()),"relative":float(top[f"ret{h}"].mean()),"absolute":float(top[f"abs{h}"].mean()),"n":len(q),"picks":len(top),"universe_hit":float(q.win.mean())}
    cohort=top.assign(quarter=top.date.dt.to_period("Q").dt.start_time).groupby("quarter",as_index=False).win.agg(["sum","count"]).reset_index()
    cohort=cohort.rename(columns={"sum":"hits","count":"n"})[["quarter","hits","n"]]
    cohort["hit_rate"]=cohort.hits/cohort.n;cohort["strategy"]=name
    return report,cohort

def train_group(tr,te,cols,h,name,alerts,individual=False):
    preds=[]; reports=[]
    y=(tr[f"ret{h}"]>0).astype(int)
    for model,est in zip(NAMES,estimators()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(tr[cols],y)
        if any(issubclass(x.category,ConvergenceWarning) for x in caught):alerts.append(f"{name}: {model} did not fully converge")
        score=est.predict_proba(te[cols])[:,1];preds.append(score)
        if individual:reports.append(evaluation(te,score,model,h)[0])
    signal=np.mean(preds,axis=0)
    report,cohort=evaluation(te,signal,name,h)
    return report,cohort,reports

def refit(d,cols,h,alerts,name):
    out=[]
    for model,est in zip(NAMES,estimators()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(d[cols],(d[f"ret{h}"]>0).astype(int))
        if any(issubclass(x.category,ConvergenceWarning) for x in caught):alerts.append(f"{name} refit: {model} did not fully converge")
        out.append(est)
    return out

def cohort_meta(d,tr,te,h,cut):
    return dict(assets=int(d.asset.nunique()),test_assets=int(te.asset.nunique()),train_rows=len(tr),test_rows=len(te),train_start=str(tr.date.min().date()),train_end=str(tr.date.max().date()),train_labels_end=str((tr.date.max()+pd.Timedelta(days=h)).date()),test_start=str(te.date.min().date()),test_end=str(te.date.max().date()),last_label=str((d.date.max()+pd.Timedelta(days=h)).date()),cut=str(cut.date()))

@threadpool_limits.wrap(limits=1)
def train_multifactor(horizon=365,panel=None):
    if horizon not in HORIZONS:raise ValueError("Unsupported horizon")
    d=load_panel() if panel is None else panel.copy()
    d=d.dropna(subset=TECH_COLS+[f"ret{horizon}",f"abs{horizon}"]).copy()
    dates=sorted(d.date.unique());cut=pd.Timestamp(dates[int(.75*len(dates))])
    adoption=d.dropna(subset=CORE).copy()
    tr,te=split(adoption,horizon,cut); bt,bv=split(d,horizon,cut)
    alerts=[];reports=[];cohorts=[]
    for name,cols in [("Returns only",PRICE),("Technicals",TECH_COLS),("Fundamental + technical",FULL_COLS)]:
        r,c,i=train_group(tr,te,cols,horizon,name,alerts,name=="Fundamental + technical")
        reports.append(r);cohorts.append(c)
        if i:individual=i
    r,c=evaluation(te,te.groupby("date").rel90.rank(pct=True).to_numpy(),"Momentum",horizon)
    reports.append(r);cohorts.append(c)
    broad,_,_=train_group(bt,bv,TECH_COLS,horizon,"Technicals (broader sample)",alerts)
    broad_base,_=evaluation(bv,bv.groupby("date").rel90.rank(pct=True).to_numpy(),"Momentum (broader sample)",horizon)
    final_full=refit(adoption,FULL_COLS,horizon,alerts,"Combined")
    final_tech=refit(d,TECH_COLS,horizon,alerts,"Technical")
    result={"full_models":final_full,"tech_models":final_tech,"comparison":pd.DataFrame(reports),"individual":pd.DataFrame(individual),"cohorts":pd.concat(cohorts,ignore_index=True),"broad_comparison":pd.DataFrame([broad,broad_base]),"adoption_meta":cohort_meta(adoption,tr,te,horizon,cut),"technical_meta":cohort_meta(d,bt,bv,horizon,cut),"warnings":alerts,"horizon":horizon}
    return result

def ensemble(models,frame,cols):
    return np.mean([est.predict_proba(frame[cols])[:,1] for est in models],axis=0)

def score_live(frame,bundle):
    out=frame.copy()
    out["technical_ai"]=np.nan;out["combined_ai"]=np.nan
    good=out[TECH_COLS].notna().all(axis=1)
    core=good&out[CORE].notna().all(axis=1)
    if good.any():out.loc[good,"technical_ai"]=ensemble(bundle["tech_models"],out.loc[good],TECH_COLS)
    if core.any():out.loc[core,"combined_ai"]=ensemble(bundle["full_models"],out.loc[core],FULL_COLS)
    x=out.address_growth;y=out.tx_growth
    tech=out.ma50_gap;long=out.ma200_gap
    out["network_signal"]=np.select([x.notna()&y.notna()&(x>0)&(y>0),x.notna()&y.notna()&(x<0)&(y<0),x.notna()&y.notna()],["Growing","Declining","Mixed"],default="Unavailable")
    out["trend_signal"]=np.select([tech.notna()&long.notna()&(tech>0)&(long>0),tech.notna()&long.notna()&(tech>0)&(long<=0),tech.notna()&long.notna()&(tech<0)&(long<0),tech.notna()&long.notna()],["Above both averages","Early recovery","Below both averages","Mixed"],default="Unavailable")
    out["valuation_signal"]=np.select([out.valuation_gap.notna()&(out.valuation_gap<0),out.valuation_gap.notna()],["Below own historical ratio","At/above own historical ratio"],default="Unavailable")
    return out
