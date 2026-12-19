"""Research-only models trained on real Coin Metrics daily USD reference prices.
Prediction features exactly match trailing market snapshot returns; no future information.
"""
import base64,gzip,io
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
import warnings
from sklearn.exceptions import ConvergenceWarning

MODEL_NAMES=["Logistic regression","Gradient boosting","Neural network (MLP)"]
def feature_names(window):
    return [f"{k}{p}" for p in ([7,30,90] if window==90 else [7,30]) for k in ["mom","btc","rel"]]

def create_panel(history):
    """History columns date,asset,price. Retains only historical month-end features and labels."""
    d=history.copy()
    d["date"]=pd.to_datetime(d.date,utc=True,format="mixed").dt.tz_convert(None).dt.normalize()
    d["price"]=pd.to_numeric(d.price,errors="coerce").where(lambda x:x>0)
    if d.duplicated(["asset","date"]).any(): raise ValueError("Duplicate daily observations")
    p=d.pivot(index="date",columns="asset",values="price").sort_index().asfreq("D")
    b=p["btc"]; out=[]
    for a in p.columns:
        if a=="btc":continue
        x=p[a];f=pd.DataFrame(index=p.index)
        for k in [7,30,90]:
            f[f"mom{k}"]=np.log(x/x.shift(k))
            f[f"btc{k}"]=np.log(b/b.shift(k))
            f[f"rel{k}"]=f[f"mom{k}"]-f[f"btc{k}"]
        for h in [180,365]:
            f[f"abs{h}"]=x.shift(-h)/x-1
            f[f"ret{h}"]=(1+f[f"abs{h}"])/(b.shift(-h)/b)-1
        f["asset"]=a;f=f[f.index.is_month_end];f.index.name="date"
        out.append(f.reset_index())
    result=pd.concat(out,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    return result.dropna(subset=feature_names(30)).dropna(subset=["ret180","ret365"],how="all").sort_values(["date","asset"])

def load_training():
    path=Path(__file__).with_name("training_panel.csv.gz.b64")
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(path.read_bytes()))),parse_dates=["date"])

def estimators():
    return [make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42)),
            HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=1,random_state=42),
            make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),alpha=.03,max_iter=500,random_state=42))]

def stats(test,scores,name,horizon):
    x=test[["date","asset",f"ret{horizon}",f"abs{horizon}"]].copy()
    x["score"]=scores; x["label"]=x[f"ret{horizon}"]>0
    top=x.sort_values(["date","score"],ascending=[True,False]).groupby("date",group_keys=False).apply(lambda g:g.head(max(1,int(np.ceil(.2*len(g))))),include_groups=False)
    return dict(model=name,auc=roc_auc_score(x.label,x.score),balanced_accuracy=balanced_accuracy_score(x.label,x.score>=.5),top20_beat_btc=top.label.mean(),top20_relative_return=top[f"ret{horizon}"].mean(),top20_absolute_return=top[f"abs{horizon}"].mean(),universe_beat_btc=x.label.mean())

@threadpool_limits.wrap(limits=1)
def train(window=90,horizon=365):
    if window not in (30,90) or horizon not in (180,365):raise ValueError("Invalid feature window or horizon")
    d=load_training(); cols=feature_names(window)
    d=d.dropna(subset=cols+[f"ret{horizon}",f"abs{horizon}"]).copy()
    dates=sorted(d.date.unique()); cut=pd.Timestamp(dates[int(.75*len(dates))])
    end=pd.Timestamp(d.date.max())+pd.Timedelta(days=horizon)
    tr=d[d.date+pd.Timedelta(days=horizon)<cut].copy()
    te=d[d.date>=cut].copy()
    if tr.date.nunique()<24 or te.date.nunique()<6 or tr.asset.nunique()<12:raise ValueError("Insufficient real training/holdout coverage")
    y=(tr[f"ret{horizon}"]>0).astype(int);full_y=(d[f"ret{horizon}"]>0).astype(int)
    scores=[];reports=[];final=[];warn=[]
    for name,est in zip(MODEL_NAMES,estimators()):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(tr[cols],y)
        if any(issubclass(w.category,ConvergenceWarning) for w in ws):warn.append(name+" holdout did not fully converge")
        ps=est.predict_proba(te[cols])[:,1];scores.append(ps)
        reports.append(stats(te,ps,name,horizon))
    reports.append(stats(te,np.mean(scores,axis=0),"Equal-weight ML ensemble",horizon))
    mom=te.groupby("date")[f"rel{window}"].rank(pct=True).to_numpy()
    reports.append(stats(te,mom,f"{window}d relative momentum baseline",horizon))
    cohorts=[]
    for label,signal in [("ML ensemble",np.mean(scores,axis=0)),("Simple momentum",mom)]:
        q=te[["date","asset",f"ret{horizon}"]].copy()
        q["signal"]=signal
        for anchor,g in q.groupby("date"):
            selected=g.sort_values("signal",ascending=False).head(max(1,int(np.ceil(.2*len(g)))))
            cohorts.append({"date":anchor,"strategy":label,"hits":int((selected[f"ret{horizon}"]>0).sum()),"n":len(selected)})
    cohort=pd.DataFrame(cohorts)
    cohort["quarter"]=cohort.date.dt.to_period("Q").dt.start_time
    cohort=cohort.groupby(["quarter","strategy"],as_index=False)[["hits","n"]].sum()
    cohort["hit_rate"]=cohort.hits/cohort.n

    for name,est in zip(MODEL_NAMES,estimators()):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(d[cols],full_y)
        if any(issubclass(w.category,ConvergenceWarning) for w in ws):warn.append(name+" full-data refit did not fully converge")
        final.append(est)
    meta=dict(horizon=horizon,window=window,features=cols,assets=int(d.asset.nunique()),training_rows=len(tr),holdout_rows=len(te),training_start=str(tr.date.min().date()),train_labels_end=str((tr.date.max()+pd.Timedelta(days=horizon)).date()),holdout_start=str(cut.date()),holdout_end=str(te.date.max().date()),last_label_date=str(end.date()),warnings=warn,cohorts=cohort.to_dict("records"),training_anchor_end=str(tr.date.max().date()))
    return final,pd.DataFrame(reports),meta

def live_features(d,window):
    b=d[d.asset_id.isin(["1","cg:bitcoin"])]
    x=pd.DataFrame(index=d.index)
    for k in ([7,30,90] if window==90 else [7,30]):
        r=pd.to_numeric(d[f"ret_{k}d"],errors="coerce")/100
        bm=float(b[f"ret_{k}d"].iloc[0])/100 if len(b)==1 else np.nan
        x[f"mom{k}"]=np.log1p(r.where(r>-1))
        x[f"btc{k}"]=np.log1p(bm) if np.isfinite(bm) and bm>-1 else np.nan
        x[f"rel{k}"]=x[f"mom{k}"]-x[f"btc{k}"]
    return x.replace([np.inf,-np.inf],np.nan)

def predict(d,models,window):
    x=live_features(d,window);good=x.notna().all(axis=1)&d.eligible&~d.asset_id.isin(["1","cg:bitcoin"])
    out=pd.DataFrame(index=d.index,columns=MODEL_NAMES+["ml_score"],dtype=float)
    if good.any():
        for name,model in zip(MODEL_NAMES,models):out.loc[good,name]=model.predict_proba(x.loc[good,feature_names(window)])[:,1]
        out.loc[good,"ml_score"]=out.loc[good,MODEL_NAMES].mean(axis=1)
    return out
