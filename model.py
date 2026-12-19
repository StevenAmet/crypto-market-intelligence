"""Daily technical features, purged chronological holdout, CPU-only models."""
from __future__ import annotations
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

FEATURES=["mom30","mom90","mom180","rel90","rel180","sma50_gap","sma200_gap","rsi14","macd_pct","vol90","drawdown200","btc_mom90","btc_sma200_gap"]
def clean_history(frame):
    if not {"date","asset_id","close"}.issubset(frame): raise ValueError("CSV requires date,asset_id,close (same currency and daily closing convention).")
    d=frame[["date","asset_id","close"]].copy()
    d["asset_id"]=d.asset_id.astype(str).str.strip()
    d["date"]=pd.to_datetime(d.date,utc=True,errors="raise").dt.tz_convert(None).dt.normalize()
    d["close"]=pd.to_numeric(d.close,errors="raise")
    if d.date.isna().any() or d.asset_id.eq("").any(): raise ValueError("Missing dates or asset IDs.")
    if len(d)>2_000_000 or d.empty or d.duplicated(["date","asset_id"]).any() or (~np.isfinite(d.close)|(d.close<=0)).any():
        raise ValueError("Provide up to 2 million unique asset/day rows and finite positive prices.")
    return d

def features(history,benchmark,horizon=180):
    d=clean_history(history)
    if horizon not in (180,365): raise ValueError("Select 180 or 365 calendar days.")
    if benchmark not in set(d.asset_id): raise ValueError("Benchmark asset ID not present.")
    # Daily calendar, no forward filling missing prices — missing data remain missing.
    span=(d.date.max()-d.date.min()).days+1
    if span*d.asset_id.nunique()>4_000_000 or span>7305: raise ValueError("Panel exceeds 4 million cells or 20 years.")
    prices=d.pivot(index="date",columns="asset_id",values="close").sort_index().asfreq("D")
    if len(prices)*len(prices.columns)>4_000_000 or len(prices)<horizon+200:
        raise ValueError("Insufficient history or panel too large; provide several years of daily prices.")
    b=prices[benchmark]
    bm90=b.pct_change(90,fill_method=None)
    bma=b/b.rolling(200,min_periods=200).mean()-1
    bf=b.shift(-horizon)/b
    rows=[]
    for aid in prices:
        if aid==benchmark: continue
        p=prices[aid];ret=p.pct_change(fill_method=None)
        delta=p.diff(); up=delta.clip(lower=0).rolling(14,min_periods=14).mean(); down=(-delta.clip(upper=0)).rolling(14,min_periods=14).mean()
        rsi=(100-100/(1+up/down)).where((up+down)>0)
        # Simple 14-day RSI (not Wilder smoothing), EMA MACD.
        macd=(p.ewm(span=12,min_periods=12,adjust=False).mean()-p.ewm(span=26,min_periods=26,adjust=False).mean())/p
        m90=p.pct_change(90,fill_method=None);m180=p.pct_change(180,fill_method=None)
        f=pd.DataFrame(dict(date=prices.index,asset_id=aid,close=p.to_numpy(),mom30=p.pct_change(30,fill_method=None).to_numpy(),mom90=m90.to_numpy(),mom180=m180.to_numpy(),
            rel90=((1+m90)/(1+bm90)-1).to_numpy(),rel180=((1+m180)/(1+b.pct_change(180,fill_method=None))-1).to_numpy(),
            sma50_gap=(p/p.rolling(50,min_periods=50).mean()-1).to_numpy(),sma200_gap=(p/p.rolling(200,min_periods=200).mean()-1).to_numpy(),
            rsi14=rsi.to_numpy(),macd_pct=macd.to_numpy(),vol90=(ret.rolling(90,min_periods=90).std()*np.sqrt(365)).to_numpy(),
            drawdown200=(p/p.rolling(200,min_periods=200).max()-1).to_numpy(),btc_mom90=bm90.to_numpy(),btc_sma200_gap=bma.to_numpy(),
            forward_relative=((p.shift(-horizon)/p)/bf-1).to_numpy()))
        f["label_end"]=f.date+pd.Timedelta(days=horizon)
        rows.append(f)
    if not rows: raise ValueError("Provide at least one asset besides the benchmark.")
    return pd.concat(rows,ignore_index=True).replace([np.inf,-np.inf],np.nan)

def split_data(panel,horizon):
    complete=panel.dropna(subset=FEATURES+["forward_relative"]).copy()
    monthly=complete[complete.date.dt.is_month_end].copy()
    days=np.sort(monthly.date.unique())
    if len(days)<24: raise ValueError("Need at least 24 labelled month-end observations before purging; typically several years of history.")
    cut=pd.Timestamp(days[int(.75*len(days))])
    train=monthly[monthly.label_end<cut].copy()
    test=monthly[monthly.date>=cut].copy()
    if train.date.nunique()<12 or test.date.nunique()<5 or train.asset_id.nunique()<8 or len(train)<200:
        raise ValueError("Insufficient eligible data after purging the forward-label overlap; more years/assets required.")
    for x in (train,test):
        x["label"]=(x.forward_relative>0).astype(int)
        if x.label.nunique()!=2: raise ValueError("Both classes required in each period.")
    return train,test,monthly,cut

def estimators():
    return {"Logistic baseline":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=42)),
        "Gradient boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1,random_state=42),
        "Neural network (MLP)":make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),alpha=.02,max_iter=400,random_state=42))}

def eval_scores(test,scores,name):
    x=test[["date","asset_id","label","forward_relative"]].copy();x["score"]=scores
    # Pooled asset/date results, non-compounded, overlapping horizons.
    top=x.sort_values(["date","score"],ascending=[True,False]).groupby("date",group_keys=False).apply(lambda g:g.head(max(1,int(np.ceil(len(g)*.2)))),include_groups=False)
    return {"model":name,"ROC AUC":roc_auc_score(x.label,x.score),"Balanced accuracy":balanced_accuracy_score(x.label,x.score>=.5),
        "Top quintile hit rate":top.label.mean(),"Top quintile mean relative return":top.forward_relative.mean(),"All assets hit rate":x.label.mean()}

@threadpool_limits.wrap(limits=1)
def train_models(panel,horizon):
    train,test,monthly,cut=split_data(panel,horizon)
    preds=[];stats=[];latest_scores=[];fit_warnings=[]
    end=panel.date.max()
    current=panel[(panel.date==end)].dropna(subset=FEATURES).copy()
    for name,est in estimators().items():
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(train[FEATURES],train.label)
        if any(issubclass(w.category,ConvergenceWarning) for w in ws): fit_warnings.append(name+" holdout training did not fully converge")
        p=est.predict_proba(test[FEATURES])[:,1];preds.append(p)
        stats.append(eval_scores(test,p,name))
        # Refit on labels fully available by latest date, not just train.
        full=monthly[monthly.label_end<=end].copy()
        labels=(full.forward_relative>0).astype(int)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always",ConvergenceWarning)
            est.fit(full[FEATURES],labels)
        if any(issubclass(w.category,ConvergenceWarning) for w in ws): fit_warnings.append(name+" latest refit did not fully converge")
        if not current.empty: latest_scores.append(est.predict_proba(current[FEATURES])[:,1])
    stats.append(eval_scores(test,np.mean(preds,axis=0),"Equal-weight ensemble"))
    # Predetermined momentum baseline; AUC and quintile ranks compare ordering.
    # Percentile scores are not probabilities; 0.5 is a relative-rank threshold.
    momentum=test.groupby("date")["rel90"].rank(pct=True).to_numpy()
    stats.append(eval_scores(test,momentum,"90-day momentum baseline"))
    if latest_scores:
        for i,name in enumerate(estimators()): current[name]=latest_scores[i]
        current["Ensemble score"]=np.mean(latest_scores,axis=0)
        current=current.sort_values("Ensemble score",ascending=False)
    else: current["Ensemble score"]=np.nan
    meta={"fit_warnings":fit_warnings,"training_rows":len(train),"test_rows":len(test),"training_last_label":str(train.label_end.max().date()),"test_start":str(cut.date()),"test_end":str(test.date.max().date()),"latest_date":str(end.date()),"assets_train":train.asset_id.nunique(),"assets_test":test.asset_id.nunique(),"labelled_months":monthly.date.nunique()}
    return pd.DataFrame(stats),current,meta
