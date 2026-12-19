import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from urllib.parse import urlparse
from validation_v4 import train,MODEL_NAMES
from mobile_history_v4 import history, indicators, network_activity, cg_catalog
from multifactor_v5 import train_multifactor,score_live,FULL_COLS
from multifactor_feed_v5 import collect_live
from technical_report_v6 import technical_report,scenario,volume_history,volume_summary,timeframe_chart
from scan_pipeline_v3 import markets,enrich,score_snapshot,attach_evidence,targeted_news
from scan_research_v3 import cycle_snapshot,sector_summary,unlock_schedule,research_basket,basket_scenario

st.set_page_config(page_title="AI Crypto Market Intelligence",page_icon="📊",layout="wide")
st.markdown("""
<style>
.block-container{max-width:1600px;padding:1.2rem 1.4rem;}
[data-testid="stSidebar"]{border-right:1px solid #293C54;}
[data-testid="stMetric"]{background:linear-gradient(150deg,#142438,#101B2A 72%);border:1px solid #29415D;border-radius:10px;padding:.7rem 1rem;min-height:80px;}
[data-testid="stMetricValue"]{color:#82BEFF;font-weight:650;font-size:clamp(1.25rem,2vw,1.9rem);}
.hero{padding:20px 24px;border:1px solid #2A405B;border-radius:13px;border-left:4px solid #4B9DFF;background:linear-gradient(110deg,#14273D,#0E1828 62%);}
.hero h1{font-size:clamp(1.4rem,2.4vw,2.15rem);line-height:1.2;margin:.4rem 0;}
.hero p{color:#B5C9E0;margin:0;}
@media(max-width:640px){
.block-container{padding:1rem .75rem;}
.hero{padding:12px 14px;}
.hero h1{font-size:1.35rem;}
[data-testid="stMetric"]{padding:.55rem .65rem;min-height:72px;}
[data-testid="stMetricValue"]{font-size:1.35rem;}
[data-testid="stMetricLabel"]{white-space:normal;}
}
</style>
<div class="hero"><h1>AI Crypto Market Intelligence</h1><p>Crypto research · Steven Amet</p></div>
""",unsafe_allow_html=True)

@st.cache_data(ttl=600,show_spinner=False)
def get_market():return markets()
@st.cache_data(ttl=900,show_spinner=False)
def get_evidence(cmc):return enrich(cmc)
@st.cache_resource(show_spinner=False)
def get_models_v4(window,horizon):return train(window,horizon)
@st.cache_resource(show_spinner=False)
def get_multifactor_models(horizon):return train_multifactor(horizon)
@st.cache_data(ttl=21600,show_spinner=False)
def get_multifactor_feed(universe):return collect_live(universe)
@st.cache_data(ttl=86400,show_spinner=False)
def get_catalog():return cg_catalog()
@st.cache_data(ttl=3600,show_spinner=False)
def asset_history(aid,name,sym):return history(aid,name,sym,catalog_fn=get_catalog)
@st.cache_data(ttl=3600,show_spinner=False)
def get_report_volume(aid,name,sym):return volume_history(aid,name,sym,catalog_fn=get_catalog)
@st.cache_data(ttl=3600,show_spinner=False)
def activity(name,sym):return network_activity(name,sym)
@st.cache_data(ttl=1800,show_spinner=False)
def deep_news(names,asof):return targeted_news(names,asof)
def pct(x,m=100):return f"{x*m:+.1f}%" if pd.notna(x) else "N/A"
def percent(x):return f"{x:.1%}" if pd.notna(x) else "N/A"
def compact(x):return (f"${x/1e9:,.2f}B" if x>=1e9 else f"${x/1e6:,.1f}M") if pd.notna(x) else "N/A"
def score(x):return f"{x:.1f}" if pd.notna(x) else "N/A"

st.caption("Live market research · Educational, not investment advice.")
with st.sidebar:
    st.header("Scan settings")
    horizon=st.selectbox("Investment research horizon",[365,180],format_func=lambda x:f"{x} days",help="Models estimate whether an asset's price outperforms Bitcoin over this period; even an outperformer can lose money.")
    minvol=st.number_input("Minimum 24h volume (USD)",min_value=0,value=1_000_000,step=500_000,help="Liquidity screening assumption; reported volume is not guaranteed executable liquidity.")
    st.caption("Primary: CoinMarketCap top 200. If unavailable, independently ranked CoinGecko data. Quotes cached 10 minutes to respect free rate limits. No paid endpoints.")
    st.caption("Historical learning: 106 altcoins with technical data; 48 with historical network activity, plus BTC benchmark (2017–2026).")
    st.caption("Public news and DefiLlama enrichment are automatically requested.")

if st.button("Run live AI market scan",type="primary",use_container_width=True):
    try:
        # Keep previous successful result visible with explicit timestamp if refresh fails.
        with st.status("Running research scan…",expanded=True) as progress:
            st.write("1. Retrieving the current top 200 market listings")
            raw,notices=get_market()
            cmc=raw.source.eq("CoinMarketCap").all()
            window=90 if cmc and raw.ret_90d.notna().sum()>=30 and raw.loc[raw.asset_id.eq("1"),"ret_90d"].notna().all() else 30
            st.write(f"2. Training/loading the {horizon}-day logistic regression, gradient boosting and neural network")
            models,metrics,meta=get_models_v4(window,horizon)
            st.write("3. Scoring live technicals and supply/liquidity fundamentals")
            ranked=score_snapshot(raw,models,window,minvol)
            st.write("4. Testing models with historical technicals and on-chain fundamentals")
            mf=None; live_meta={"notices":[]}
            try:
                bundle=get_multifactor_models(horizon)
                mf={k:v for k,v in bundle.items() if not k.endswith("_models")}
                st.write("5. Loading verified daily price and network data for today's listings")
                features_today,live_meta=get_multifactor_feed(ranked[["asset_id","name","symbol","eligible"]].sort_values("asset_id").reset_index(drop=True))
                enriched=score_live(features_today,bundle)
                ranked=ranked.merge(enriched,on="asset_id",how="left",validate="one_to_one")
            except Exception as exc:
                live_meta={"notices":[f"Daily multifactor scores unavailable: {type(exc).__name__}: {str(exc)[:120]}"]}
            for col in FULL_COLS+["technical_ai","combined_ai"]:
                if col not in ranked:ranked[col]=np.nan
            for col in ["network_signal","trend_signal","valuation_signal"]:
                if col not in ranked:ranked[col]="Unavailable"
                ranked[col]=ranked[col].fillna("Unavailable")
            if "feature_date" not in ranked:ranked["feature_date"]=pd.NaT
            notices=list(notices)+live_meta.get("notices",[])
            st.write("6. Fetching recent public headlines and protocol evidence")
            evidence,enrich_notices=get_evidence(cmc)
            # Search recent news for the five leading research names in a single request.
            names=tuple(ranked.dropna(subset=["research_score"]).head(5).name)
            extra,errors=deep_news(names,raw["asof"].max())
            enrich_notices=list(enrich_notices)+errors
            if not extra.empty:evidence["news"]=pd.concat([evidence.get("news",pd.DataFrame()),extra],ignore_index=True).drop_duplicates("url")
            ranked,news,protocols,chains=attach_evidence(ranked,evidence)
            st.session_state["scan"]=(raw,ranked,news,protocols,chains,metrics,meta,notices+enrich_notices,horizon,minvol,len(evidence.get("news",[])),mf,live_meta)
            progress.update(label="Research scan complete",state="complete",expanded=False)
    except Exception as exc:
        st.error(f"Scan could not finish: {type(exc).__name__}: {exc}")
        if "scan" in st.session_state:st.warning("Showing previous successful scan, not refreshed.")
if "scan" not in st.session_state or len(st.session_state["scan"])!=13:
    st.info("Run the scan to rank the top 200, then explore fundamentals, price trends and model tests.")
    st.stop()
raw,d,news,protocols,chains,metrics,meta,notices,used_horizon,used_minvol,total_headlines,mf,live_meta=st.session_state["scan"]
if (used_horizon,used_minvol)!=(horizon,minvol):st.info("Run again to apply changed settings.")
stamp=raw["asof"].max()
st.caption(f"{raw.source.iloc[0]} · {stamp:%d %b %Y, %H:%M} UTC · {len(d)} coins · {used_horizon}-day research horizon")
if notices:
    with st.expander("Data availability",expanded=not raw.source.eq("CoinMarketCap").all()):
        for n in notices:st.warning(n)
ens=metrics[metrics.model.eq("Equal-weight ML ensemble")].iloc[0]
base=metrics[metrics.model.str.contains("momentum baseline")].iloc[0]
weak=ens.auc<=base.auc or ens.top20_beat_btc<=base.top20_beat_btc

page=st.selectbox("Research view",["Market overview","Fundamentals","Technicals","Model testing","More research"],key="research_view")
BLUE="#4B9DFF"; TEAL="#4ED6DE"; GREY="#AAB8C8"; PURPLE="#B8A0FF"

def number(x):
    if not pd.notna(x):return "N/A"
    for base_,suffix in [(1e12,"T"),(1e9,"B"),(1e6,"M"),(1e3,"K")]:
        if abs(x)>=base_:return f"{x/base_:,.2f}{suffix}"
    return f"{x:,.2f}" if abs(x)<10 else f"{x:,.0f}"
def usd(x):
    if not pd.notna(x):return "N/A"
    return "$"+number(x) if x>=1 else f"${x:,.6g}"
def ranked_chart(frame,label,value,axis_title,domain=None,fmt=".1f",height_step=31,zero=True):
    """Horizontal chart with plain unrotated labels and a fixed mobile-friendly height."""
    q=frame[[label,value]].dropna().copy()
    if q.empty:st.info("No complete data for this chart.");return
    q=q.sort_values(value,ascending=False)
    axis=alt.Axis(title=axis_title,format=fmt,tickCount=4,grid=True,labelFontSize=11)
    scale=alt.Scale(domain=domain,zero=zero) if domain is not None else alt.Scale(zero=zero)
    plot=alt.Chart(q).mark_bar(cornerRadiusEnd=3,color=BLUE).encode(
        y=alt.Y(f"{label}:N",sort=alt.SortField(field=value,order="descending"),title=None,axis=alt.Axis(labelLimit=125,labelFontSize=11)),
        x=alt.X(f"{value}:Q",axis=axis,scale=scale),
        tooltip=[alt.Tooltip(f"{label}:N",title="Name"),alt.Tooltip(f"{value}:Q",title=axis_title,format=fmt)]
    ).properties(height=max(100,height_step*len(q)))
    st.altair_chart(plot,use_container_width=True)
def price_chart(h,days,show_ma=False,overlay=None,levels=None):
    if h.empty:return
    q=h.loc[h.index.max()-pd.Timedelta(days=days-1):].reset_index()
    cols=["price"]
    if show_ma or overlay=="Moving averages":cols+=["SMA50","SMA100","SMA200"]
    if overlay=="Bollinger Bands":cols+=["BBlower","BBmid","BBupper"]
    if overlay=="Period average":cols+=["period_average"]
    cols=[c for c in cols if c in q and q[c].notna().any()]
    labels={"price":"Price","SMA50":"50-day MA","SMA100":"100-day MA","SMA200":"200-day MA","BBlower":"Lower band","BBmid":"Middle band","BBupper":"Upper band","period_average":"Period average"}
    long=q.melt(id_vars="date",value_vars=cols,var_name="Series",value_name="USD")
    long["Series"]=long["Series"].replace(labels)
    high=long["USD"].max()
    axis_fmt="$~s" if high>=1000 else "$,.2~f" if high>=1 else "$,.8~f" if high>=1e-6 else "$.3~g"
    chart=alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T",title=None,axis=alt.Axis(format="%d %b",tickCount=4,labelAngle=0,labelFontSize=11)),
        y=alt.Y("USD:Q",title="USD",scale=alt.Scale(zero=False),axis=alt.Axis(format=axis_fmt,tickCount=4)),
        color=alt.Color("Series:N",scale=alt.Scale(domain=[labels[c] for c in cols],range=[BLUE,TEAL,GREY,PURPLE][:len(cols)]),legend=alt.Legend(orient="bottom",title=None) if len(cols)>1 else None),
        tooltip=[alt.Tooltip("date:T",format="%d %b %Y",title="Date"),"Series:N",alt.Tooltip("USD:Q",format=",.7g",title="Price in USD")]
    ).properties(height=225)
    if overlay=="Support and resistance" and levels:
        rows=[{"USD":v[0]["price"],"Level":k.title(),"Source":v[0]["source"]} for k,v in levels.items() if v]
        if rows:
            rules=alt.Chart(pd.DataFrame(rows)).mark_rule(strokeDash=[5,4],strokeWidth=1.5).encode(y="USD:Q",color=alt.Color("Level:N",scale=alt.Scale(domain=["Support","Resistance"],range=[TEAL,PURPLE]),legend=alt.Legend(orient="bottom",title=None)),tooltip=["Level:N","Source:N",alt.Tooltip("USD:Q",format=",.7g")])
            chart=(chart+rules).resolve_scale(color="independent")
    st.altair_chart(chart,use_container_width=True)
def exact_usd(x):
    if not pd.notna(x) or not np.isfinite(x):return "N/A"
    # Preserve meaningful precision for sub-dollar assets without milli-dollar suffixes.
    return f"${x:,.2f}" if abs(x)>=100 else f"${x:,.6f}".rstrip("0").rstrip(".") if abs(x)>=.001 else f"${x:.7g}"
def metric_table(rows):
    st.dataframe(pd.DataFrame(rows,columns=["Metric","Value","Meaning"]),hide_index=True,column_config={"Metric":st.column_config.TextColumn("Metric",width="medium"),"Value":st.column_config.TextColumn("Value",width="small"),"Meaning":st.column_config.TextColumn("Meaning",width="large")})
def coin_picker():
    labels=dict(zip(d.asset_id,d.symbol+" — "+d.name))
    ids=list(d.asset_id)
    preferred=st.session_state.get("asset_selected")
    if preferred not in ids:preferred=next((x for x in ["1958","cg:tron"] if x in ids),ids[0])
    aid=st.selectbox("Cryptocurrency",ids,index=ids.index(preferred),format_func=labels.get,key="coin_picker_v4")
    st.session_state["asset_selected"]=aid
    return aid,d.set_index("asset_id").loc[aid]
def history_for(aid,r):
    with st.spinner("Loading daily price history…"):
        h,src,notes=asset_history(aid,str(r["name"]),str(r.symbol))
    return h,src,notes
def safe_link(url):return isinstance(url,str) and urlparse(url).scheme=="https" and bool(urlparse(url).netloc)
def headline_list(n,limit=5):
    for row in n.head(limit).itertuples():
        with st.container(border=True):
            st.write(str(row.headline))
            date=pd.to_datetime(row.published,errors="coerce",utc=True)
            st.caption(f"{row.source} · "+(date.strftime("%d %b %Y") if pd.notna(date) else "Date unavailable"))
            if hasattr(row,"topic") and pd.notna(row.topic):st.caption(str(row.topic))
            if safe_link(row.url):st.link_button("Read source",row.url)

if page=="Market overview":
    st.subheader("Market trend")
    x=cycle_snapshot(d);btc=d[d.asset_id.isin(["1","cg:bitcoin"])]
    eligible=d[d.eligible & ~d.asset_id.isin(["1","cg:bitcoin"])]
    coverage=eligible.ret_30d.dropna()
    a,b=st.columns(2)
    a.metric("Bitcoin 30-day return",pct(x["btc30"],1),help="Change in BTC price in US dollars over the last 30 days.")
    b.metric("Altcoins rising (30d)",percent((coverage>0).mean()) if len(coverage) else "N/A",help="Share of eligible altcoins with positive 30-day USD price returns.")
    st.caption(x["state"]+" · "+str(int(d.research_score.notna().sum()))+" coins passed the research screen.")
    if len(btc):
        br=btc.iloc[0]
        with st.container(border=True):
            st.markdown("**Bitcoin price trend**")
            days=st.selectbox("Chart period",[30,90,180,365],index=1,format_func=lambda n:f"{n} days",key="btc_days")
            h,src,notes=history_for(str(br.asset_id),br)
            if not h.empty:
                price_chart(h,days)
                st.caption(f"Daily USD prices · {src['provider']} · Latest {h.price.last_valid_index():%d %b %Y}")
            else:st.info("Daily history unavailable; current market returns remain available.")
    st.subheader("Top research leads")
    a,b=st.columns(2)
    a.metric("Technical AI coverage",int(d.technical_ai.notna().sum()),help="Coins with verified, complete recent daily price features.")
    b.metric("Combined AI coverage",int(d.combined_ai.notna().sum()),help="Technical-ready coins with observed active-address and transaction trends. Missing data is not zero.")
    if live_meta.get("anchor"):st.caption("Daily model features through "+live_meta["anchor"]+" · other listings retain the snapshot research screen.")
    rankmode=st.selectbox("Rank by",["Research score","Fundamental + technical AI","Technical AI","Returns-only AI","Experimental AI score"],help="Research score covers most eligible listings. The two new AI ranks use separate verified daily-data cohorts. A 70/100 model score is not a forecast gain or calibrated probability.")
    by={"Research score":"research_score","Fundamental + technical AI":"combined_ai","Technical AI":"technical_ai","Returns-only AI":"ml_score","Experimental AI score":"experimental_ai_rank"}[rankmode]
    scale=100 if by in ("ml_score","technical_ai","combined_ai") else 1
    ordered=d.sort_values(by,ascending=False,na_position="last")
    o=ordered.dropna(subset=[by]).head(8).copy()
    o["Coin"]=o.symbol.where(~o.symbol.duplicated(keep=False),o.symbol+" "+o.asset_id)
    o["Score"]=o[by]*scale
    ranked_chart(o,"Coin","Score","Score / 100",[0,100],".0f")
    st.caption("Higher rank = stronger screening signal, not expected future return.")
    if mf is not None:
        comp=mf["comparison"].set_index("model")
        combo,mom=comp.loc["Fundamental + technical"],comp.loc["Momentum"]
        if combo.auc<=mom.auc or combo.hit<=mom.hit:st.caption("Combined AI has not cleared both validation benchmarks. Research score remains the default; see Model testing.")
        else:st.caption("Combined AI cleared both benchmarks in this holdout; further independent testing is needed.")
    elif weak:st.caption("Returns-only AI has not beaten simple momentum. Research score is the default.")
    query=st.text_input("Find a coin",placeholder="e.g. TRX or TRON")
    listed=ordered[ordered.name.str.contains(query,case=False,regex=False,na=False)|ordered.symbol.str.contains(query,case=False,regex=False,na=False)] if query else ordered.head(15)
    display=listed.assign(Coin=listed.symbol+" · "+listed.name,Score=listed[by]*scale)
    st.dataframe(display[["Coin","Score","ret_7d","ret_30d"]],hide_index=True,column_config={"Coin":st.column_config.TextColumn("Coin",width="medium"),"Score":st.column_config.NumberColumn("Score",format="%.1f"),"ret_7d":st.column_config.NumberColumn("7d %",format="%.1f"),"ret_30d":st.column_config.NumberColumn("30d %",format="%.1f")})
    st.caption("Use Fundamentals or Technicals to examine a specific coin.")
    with st.expander("Screen by research evidence"):
        profile=st.selectbox("Research lens",["Growing network + above both averages","Growing network, not above both averages","Above both moving averages","Early technical recovery","Price strength but declining network","Below own historical valuation ratio"])
        masks={"Growing network + above both averages":d.network_signal.eq("Growing")&d.trend_signal.eq("Above both averages"),
               "Growing network, not above both averages":d.network_signal.eq("Growing")&~d.trend_signal.eq("Above both averages")&~d.trend_signal.eq("Unavailable"),
               "Above both moving averages":d.trend_signal.eq("Above both averages"),
               "Early technical recovery":d.trend_signal.eq("Early recovery"),
               "Price strength but declining network":d.trend_signal.isin(["Above both averages","Early recovery"])&d.network_signal.eq("Declining"),
               "Below own historical valuation ratio":d.valuation_signal.eq("Below own historical ratio")}
        q=d[masks[profile]&d.eligible].copy()
        st.caption(f"{len(q)} verified matches. These are descriptive evidence screens, not validated buy signals; unavailable data is not a negative classification.")
        if profile=="Below own historical valuation ratio":st.caption("Market cap per 30-day-average active address is below its preceding 180-day median. This is relative valuation, not proof of intrinsic undervaluation.")
        if not q.empty:
            q=q.sort_values("combined_ai",ascending=False,na_position="last").assign(Coin=lambda x:x.symbol,AI=lambda x:x.combined_ai*100)
            st.dataframe(q[["Coin","network_signal","trend_signal","AI"]],hide_index=True,column_config={"network_signal":"Network","trend_signal":"Trend","AI":st.column_config.NumberColumn("Combined AI",format="%.1f")})
        else:st.info("No matches with the required data.")
    with st.expander("Download and full ranking"):
        st.download_button("Download all 200 market research rows",ordered.to_csv(index=False),"crypto_live_research.csv","text/csv")
        st.dataframe(ordered[["symbol","name","research_score","combined_ai","technical_ai","network_signal","trend_signal","valuation_signal","experimental_ai_rank","ml_score",*MODEL_NAMES,"momentum_score","fundamental_score","ret_7d","ret_30d","ret_90d","market_cap","volume_24h","float_proxy","headline_matches","protocol_records","exclusion_reason"]],hide_index=True)
elif page=="Fundamentals":
    aid,r=coin_picker()
    st.subheader(f"{r['name']} fundamentals")
    st.caption(str(r.sector)+" · Current market and protocol evidence")
    a,b=st.columns(2)
    a.metric("Network trend",r.network_signal,help="Both active-address and transaction 30-day trends must be positive for Growing; both negative for Declining. Mixed otherwise.")
    b.metric("Combined AI score",score(r.combined_ai*100),help="Experimental combined ML score out of 100; requires actual technical and observed activity data, not a probability or price target.")
    if pd.notna(r.feature_date):
        st.caption(f"Model data as of {r.feature_date:%d %b %Y}; network inputs start from the preceding completed day.")
        with st.expander("Fundamental features used by the AI"):
            def log_pct(v):return pct(np.expm1(v)) if pd.notna(v) else "N/A"
            metric_table([("Active addresses growth",log_pct(r.address_growth),"Latest 30-day average vs prior 30 days."),("Transactions growth",log_pct(r.tx_growth),"Latest 30-day average vs prior 30 days."),("Supply growth",log_pct(r.supply_growth),"Circulating supply change over 90 days; not maximum dilution."),("Valuation vs own history",log_pct(r.valuation_gap),"Market cap per active address vs its trailing 180-day median; not intrinsic value.")])
            st.caption("Both activity-growth inputs are required. Missing valuation/supply features are imputed using training-only medians with missingness indicators. Different chains account for activity differently.")
    a,b=st.columns(2)
    a.metric("Market cap",usd(r.market_cap),help="Current price × circulating token supply. Measures market size, not intrinsic value.")
    b.metric("Fully diluted value",usd(r.fdv),help="Provider valuation assuming fully diluted supply; supply methodologies vary.")
    a,b=st.columns(2)
    a.metric("24h trading volume",usd(r.volume_24h),help="Reported gross volume across sources, not guaranteed executable liquidity.")
    b.metric("Market cap / FDV",percent(r.float_proxy),help="Circulating valuation share proxy. Lower ratios suggest a larger potential dilution gap; not an unlock schedule.")
    if pd.notna(r.float_proxy):
        st.write(f"At the quoted valuations, market cap is {r.float_proxy:.0%} of FDV. "+("A substantial valuation gap deserves a review of emissions and unlocks." if r.float_proxy<.5 else "Review actual token issuance, vesting and value capture; a high ratio does not rule out dilution."))
    with st.expander("Token supply and liquidity"):
        metric_table([("Circulating supply",number(r.circulating_supply),"Tokens estimated to be circulating."),("Total supply",number(r.total_supply),"Existing tokens according to provider."),("Maximum supply",number(r.max_supply),"Reported maximum, where known."),("Daily turnover",percent(r.turnover_24h),"Volume ÷ market cap; a liquidity proxy.")])
    st.subheader("Network activity")
    with st.spinner("Loading available on-chain metrics…"):act,am,an=activity(str(r["name"]),str(r.symbol))
    if am:
        a,b=st.columns(2)
        for col,k,title,help_ in [(a,"AdrActCnt","Daily active addresses","Average active addresses, not unique people."),(b,"TxCnt","Daily transactions","Average daily transactions; activity is not necessarily economic value.")]:
            v=am["metrics"].get(k,{})
            col.metric(title,number(v.get("mean",np.nan)),delta=pct(v.get("change",np.nan)) if pd.notna(v.get("change",np.nan)) else None,help=help_+" Last 30 days vs preceding 30 days.")
        fees=am["metrics"].get("FeeTotUSD",{})
        if pd.notna(fees.get("mean",np.nan)):st.metric("Average daily network fees",usd(fees["mean"]),delta=pct(fees.get("change",np.nan)) if pd.notna(fees.get("change",np.nan)) else None,help="Network transaction fees in USD; not necessarily token-holder revenue.")
        st.caption(f"Coin Metrics Community · 30-day averages through {am['end']}; change against preceding 30 days (at least 24 observations per window).")
        available=[k for k in ["AdrActCnt","TxCnt","FeeTotUSD"] if k in act and act[k].notna().sum()>=14]
        if available:
            choice=st.selectbox("Network trend",available,format_func=lambda k:{"AdrActCnt":"Active addresses","TxCnt":"Transactions","FeeTotUSD":"Network fees (USD)"}[k])
            a7=act[choice].rolling(7,min_periods=7).mean().rename("7-day average")
            st.line_chart(a7,color=TEAL,height=195)
    else:st.info("No recent exact-matched network activity. Missing data does not mean zero activity.")
    st.subheader("Protocol economics")
    p=protocols[protocols.asset_id==aid] if "asset_id" in protocols else pd.DataFrame()
    ch=chains[chains.asset_id==aid] if "asset_id" in chains else pd.DataFrame()
    if not ch.empty:
        st.metric("Chain TVL",usd(ch.iloc[0].chain_tvl_usd),help="Value locked in DeFi contracts, not revenue or token value.")
    if not p.empty:
        options=list(p.index)
        sel=st.selectbox("Associated protocol",options,format_func=lambda i:str(p.loc[i,"protocol"]))
        pp=p.loc[sel]
        a,b=st.columns(2)
        a.metric("Protocol TVL",usd(pp.protocol_tvl_usd),help="Total value locked according to DefiLlama.")
        b.metric("Fees · 30 days",usd(pp.fees_30d_usd),help="Fees paid to the protocol; not necessarily cash flow to the token.")
        a,b=st.columns(2)
        a.metric("Revenue · 30 days",usd(pp.revenue_30d_usd),help="Protocol revenue per provider definition; not necessarily token-holder income.")
        b.metric("TVL change · 7 days",pct(pp.tvl_change_7d_pct,1))
        if safe_link(pp.website):st.link_button("Protocol website",pp.website)
        with st.expander("Source detail"):st.dataframe(p,hide_index=True)
    if p.empty and ch.empty:st.info("No direct DefiLlama provider-ID match for this asset.")
    st.caption("TVL, protocol fees and revenue are not automatically earnings attributable to the token holder.")
    st.subheader("News and catalysts")
    n=news[news.asset_id.eq(aid)]
    if not n.empty:headline_list(n,5)
    else:st.info("No matched headlines in the retrieved market feeds.")
    if st.button("Search this coin's last 30 days of news"):
        with st.spinner("Searching recent headlines…"):
            extra,errors=deep_news((str(r["name"]),str(r.symbol)),stamp)
        st.session_state["asset_extra_news"]=(aid,stamp,extra,errors)
    if "asset_extra_news" in st.session_state:
        selected,seen_at,extra,errors=st.session_state["asset_extra_news"]
        if selected==aid and seen_at==stamp:
            for err in errors:st.warning(err)
            if extra.empty:st.info("No search results retrieved.")
            else:
                st.caption(f"{len(extra)} search results; confirm relevance in source.")
                headline_list(extra,5)
                if len(extra)>5:
                    with st.expander("More headlines"):headline_list(extra.iloc[5:],20)
    st.caption("Search covers a 30-day window where available. Headlines are not verified sentiment or a proven catalyst.")
    with st.expander("Compare fundamentals across coins"):
        choices=list(d.asset_id)
        picked=st.multiselect("Choose up to 3 coins",choices,default=[aid],max_selections=3,format_func=lambda x:d.set_index("asset_id").loc[x,"symbol"])
        if picked:
            q=d[d.asset_id.isin(picked)].copy()
            what=st.selectbox("Compare metric",["Market cap","Market cap / FDV","24h volume","24h turnover"])
            col={"Market cap":"market_cap","Market cap / FDV":"float_proxy","24h volume":"volume_24h","24h turnover":"turnover_24h"}[what]
            q=q.assign(Coin=q.symbol+" · "+q.name,Value=q[col])
            ranked_chart(q,"Coin","Value",what,fmt=".0%" if what in ["Market cap / FDV","24h turnover"] else "$~s")
            st.dataframe(q[["symbol","market_cap","fdv","float_proxy","volume_24h"]],hide_index=True,column_config={"float_proxy":st.column_config.NumberColumn("Cap / FDV",format="percent")})
elif page=="Technicals":
    aid,r=coin_picker();st.subheader(f"{r['name']} price and trend")
    a,b=st.columns(2)
    a.metric("Current price",usd(r.price));b.metric("30-day USD return",pct(r.ret_30d,1))
    a,b=st.columns(2)
    a.metric("7-day USD return",pct(r.ret_7d,1));b.metric("90-day USD return",pct(r.ret_90d,1))
    h,src,notes=history_for(aid,r)
    if h.empty:
        st.info("Daily history unavailable for a verified match. Live snapshot returns are still shown.")
        if notes:
            with st.expander("History availability"):
                for n in notes:st.write(n)
    else:
        report=technical_report(h)
        if report is None:st.info("No usable daily price observations for the report.")
        else:
            z=report["history"];latest=report["latest"];align=report["alignment"]
            timeframe=st.selectbox("Chart timeframe",["Daily","Weekly","Monthly"],help="Weekly and monthly use only completed period-end closes.")
            if timeframe=="Daily":
                days=st.selectbox("Chart period",[30,90,180,365],index=1,format_func=lambda n:f"{n} days",key="daily_chart_days")
                overlay=st.selectbox("Chart overlay",["Price only","Moving averages","Support and resistance","Bollinger Bands"],help="Choose one overlay to keep the chart readable.")
                price_chart(z,days,overlay=overlay,levels=report["levels"])
            else:
                q=timeframe_chart(z.price,timeframe)
                if q.price.notna().any():
                    price_chart(q,365,overlay="Period average")
                    st.caption("Completed period-end prices with the "+("8-week" if timeframe=="Weekly" else "6-month")+" moving average. Daily report below still uses completed daily closes.")
                else:st.info("Not enough history for a completed period.")
            st.caption(f"{src['provider']} · {src['identity']} · Completed daily history through {latest.name:%d %b %Y}. Levels use daily close references, not intraday high/low prices.")
            if safe_link(src.get("source_url")):st.link_button("Price data source",src["source_url"])
            st.subheader("Technical analysis report card")
            st.markdown("**"+align["stance"]+"**")
            if align["available"]:
                st.caption(f"{align['up']} bullish · {align['down']} bearish · {align['neutral']} neutral out of {align['available']} available directional signals.")
            st.caption("Rule-based alignment, not a probability or a buy/sell recommendation. The signals are correlated and have not been independently backtested.")
            st.markdown("**Trend across timeframes**")
            for label,t in report["trends"].items():
                when=f" · through {t['date']:%d %b %Y}" if t["date"] is not None else ""
                units={"Daily":"days","Weekly":"weeks","Monthly":"months"}[label]
                st.write(f"**{label}:** {t['direction']} · {t['window']} {units} moving average{when}")
            st.caption("Rising = close above a rising average; falling = close below a falling average; otherwise mixed. Only completed weeks/months are counted.")
            with st.expander("50, 100 and 200-day moving averages",expanded=True):
                for n in (50,100,200):
                    v=latest["SMA"+str(n)]
                    gap=pct(latest.price/v-1) if pd.notna(v) and v>0 else "N/A"
                    st.write(f"**{n}-day MA:** {exact_usd(v)} · {gap} price distance")
                st.caption("Positive distance means the completed daily price is above the average. A falling price can remain below these averages for a long time.")
            st.markdown("**Momentum and volatility**")
            a,b=st.columns(2);a.metric("RSI (14 days)",score(latest.RSI14),help="Simple 14-day average gains and losses; 0–100.")
            b.metric("30-day volatility",percent(latest.volatility30),help="Annualised standard deviation of past 30 daily returns, using 365 days.")
            rsi=latest.RSI14
            note="Above 70: often called overbought." if pd.notna(rsi) and rsi>=70 else "Below 30: often called oversold." if pd.notna(rsi) and rsi<=30 else "Between 30 and 70." if pd.notna(rsi) else "Insufficient complete price history."
            st.caption("RSI: "+note+" Extreme readings can persist; neither is an automatic reversal signal.")
            mh=latest.MACDhist
            st.write("**MACD (12, 26, 9):** "+("Above signal line · positive momentum alignment." if pd.notna(mh) and mh>0 else "Below signal line · negative momentum alignment." if pd.notna(mh) and mh<0 else "At signal line." if pd.notna(mh) else "Unavailable."))
            bb=latest.BBmid
            if pd.notna(bb):
                pos="Above upper band" if latest.price>latest.BBupper else "Below lower band" if latest.price<latest.BBlower else "Inside bands"
                st.write(f"**Bollinger Bands (20, 2):** {pos}.")
                st.caption(f"Lower {exact_usd(latest.BBlower)} · middle {exact_usd(bb)} · upper {exact_usd(latest.BBupper)}. Bands widen as volatility increases; an outside close does not guarantee reversal.")
            else:st.write("Bollinger Bands unavailable.")
            st.caption(f"90-day drawdown: {pct(latest.drawdown90)} from the highest close in that window.")
            with st.expander("Momentum indicator detail"):
                st.write(f"MACD {exact_usd(latest.MACD)} · signal {exact_usd(latest.MACDsignal)} · difference {exact_usd(mh)}")
                st.line_chart(z[["MACD","MACDsignal"]].tail(90),height=180)
                st.line_chart(z.RSI14.tail(90),color=TEAL,height=160)
                st.caption("MACD is the 12-day EMA minus the 26-day EMA; signal is its 9-day EMA. EMAs restart after missing days. RSI uses simple averages (not Wilder smoothing).")
            st.subheader("Support and resistance")
            a,b=st.columns(2)
            for col,k in [(a,"support"),(b,"resistance")]:
                with col:
                    st.markdown("**"+k.title()+"**")
                    for i,x in enumerate(report["levels"][k],1):
                        st.write(f"**{i}. {exact_usd(x['price'])}**")
                        st.caption(x["source"])
                    if not report["levels"][k]:st.write("No observed level")
            st.caption("Nearest distinct prior closing extremes and confirmed swing points; a price may pass straight through any level.")
            st.markdown("**Chart structure:** "+report["pattern"][0])
            st.caption(report["pattern"][1])
            with st.expander("Fibonacci retracement levels"):
                f=report["fib"]
                if f:
                    st.caption(f"90-day close range · {f['direction']} from {exact_usd(f['start'])} ({f['start_date']:%d %b}) to {exact_usd(f['end'])} ({f['end_date']:%d %b}).")
                    for ratio,value in f["levels"]:st.write(f"**{ratio:.1%}:** {exact_usd(value)}")
                    st.caption("Arithmetic reference zones measured back toward the first extreme, including the conventional 50% midpoint. Not predicted bounce prices.")
                else:st.info("A complete, non-flat 90-day closing range is required.")
            with st.expander("Volume and participation"):
                with st.spinner("Loading free historical reported volume…"):
                    vd,vs,vn=get_report_volume(aid,str(r["name"]),str(r.symbol))
                v=volume_summary(vd,latest.name)
                if v:
                    a,b=st.columns(2);a.metric("7-day average volume",usd(v["recent"]));b.metric("7d vs prior 7d",pct(v["change"]))
                    st.write(v["note"])
                    st.line_chart(vd.loc[:v["date"],"volume"].tail(30),height=160,color=TEAL)
                    st.caption(f"CoinGecko historical 24h reported volume snapshots through {v['date']:%d %b %Y}. Matched provider daily price change: {pct(v['price_change'])}. Gross turnover alone cannot distinguish buyers from sellers or actual order flow.")
                else:st.info("Historical volume is unavailable or has gaps. Current 24-hour market volume: "+usd(r.volume_24h)+". No volume trend inferred.")
            st.subheader("Conditional price scenario")
            mode=st.selectbox("Scenario type",["Pullback and reclaim","Breakout and retest"],help="Illustrative long-only scenario. Not an order, optimized entry or forecast.")
            plan=scenario(report,mode)
            if "reason" in plan:st.info(plan["reason"])
            else:
                st.caption("Watch condition: "+plan["trigger"]+" Reference prices based on completed daily history; actual fills can differ.")
                a,b=st.columns(2)
                a.metric("Reference entry",exact_usd(plan["entry"]),help=plan["entry_source"])
                b.metric("Risk / stop level",exact_usd(plan["stop"]),help="Illustrative invalidation level 1.5 times the observed daily-return standard deviation below reference entry.")
                a,b=st.columns(2)
                a.metric("Reference target",exact_usd(plan["target"]),help=plan["target_source"] or "No higher observed resistance level.")
                b.metric("Reward / risk",f"{plan['rr']:.2f} : 1" if pd.notna(plan["rr"]) else "N/A",help="Potential move to reference resistance divided by move to stop; before fees, spreads and slippage.")
                st.caption(f"Illustrative price risk: {plan['risk_pct']:.2%}. A hypothetical 2:1 reward/risk arithmetic target would be {exact_usd(plan['two_r'])}; not a forecast or price level validated by the market.")
            st.caption("No automated trades, leverage or position sizing. Stops may not execute at the displayed level, particularly in volatile or illiquid markets. These scenarios have not been backtested.")
    with st.expander("How it compares with Bitcoin"):
        st.metric(f"{meta['window']}-day relative return",pct(r[f"rel_{meta['window']}d"]))
        st.caption("Relative return compares growth factors, not percentage-point differences. For example, a coin down 10% while BTC falls 20% has outperformed BTC but still lost money in USD.")
        st.write(f"**Current momentum score:** {score(r.momentum_score)} / 100. Calculated from trailing BTC-relative returns.")
    if pd.notna(r.technical_ai):
        st.metric("Technical AI score",score(r.technical_ai*100),help="Experimental ranking score from the model trained on returns, moving averages, RSI, volatility and drawdown.")
        st.caption(f"Model daily anchor: {r.feature_date:%d %b %Y}. Source-specific availability may differ from the selected chart.")
    else:st.caption("Technical AI unavailable for this listing; verified complete daily model inputs are required.")
    st.caption("The validated technical AI uses returns, 50/200-day averages, RSI, volatility and drawdown. MACD, Bollinger Bands, multi-timeframe alignment, volume, levels and scenarios are additional descriptive research, not validated model inputs.")
elif page=="Model testing":
    if mf is not None:
        st.subheader("Do fundamentals improve the AI?")
        comp=mf["comparison"].set_index("model")
        full=comp.loc["Fundamental + technical"]; technical=comp.loc["Technicals"]; momentum=comp.loc["Momentum"]
        if full.auc<=momentum.auc or full.hit<=momentum.hit:
            st.warning("Not on both measures in this holdout. The combined AI is experimental; it has not earned promotion over momentum.")
        else:
            st.info("The combined AI exceeded momentum on both measures in this holdout only. More independent testing is needed.")
        a,b=st.columns(2)
        a.metric("Combined AI AUC",f"{full.auc:.2f}",help="0.50 is random discrimination; 1.00 is perfect.")
        b.metric("Technical AI AUC",f"{technical.auc:.2f}",help="Same network-covered test observations; model uses price features only.")
        a,b=st.columns(2)
        a.metric("Combined AI hit rate",percent(full.hit),help="Fraction of top-fifth selections that beat Bitcoin over the chosen horizon.")
        b.metric("Momentum hit rate",percent(momentum.hit),help="Simple 90-day relative momentum, exact same historical observations.")
        st.caption(f"Same {mf['adoption_meta']['test_rows']:,} unseen coin-date observations · {mf['adoption_meta']['test_assets']} altcoins · {used_horizon}-day horizon.")
        st.write(f"**Interpretation:** Combined AI selected {full.hit:.1%} winners vs {momentum.hit:.1%} for momentum. Technical-only AI achieved {technical.hit:.1%} on these same coins. Even a coin beating BTC may lose money in dollars.")
        st.subheader("Compare the models")
        choice=st.selectbox("Measure",["Ranking quality (AUC)","Hit rate","Mean BTC-relative return","Mean USD return"])
        field={"Ranking quality (AUC)":"auc","Hit rate":"hit","Mean BTC-relative return":"relative","Mean USD return":"absolute"}[choice]
        q=mf["comparison"].assign(Model=lambda x:x.model.replace({"Fundamental + technical":"Combined AI","Returns only":"Returns AI","Technicals":"Technical AI"}),Value=lambda x:x[field])
        ranked_chart(q,"Model","Value",choice,[0,1] if field in ("auc","hit") else None,".2f" if field=="auc" else ".0%")
        st.caption("All four models assessed on identical network-covered coins, dates and outcomes. Returns are means of overlapping selections, not a compounded or cost-adjusted portfolio.")
        st.subheader("Test performance over time")
        cohort=mf["cohorts"]
        cohort=cohort[cohort.strategy.isin(["Fundamental + technical","Technicals","Momentum"])].copy()
        cohort["strategy"]=cohort.strategy.replace({"Fundamental + technical":"Combined AI","Technicals":"Technical AI"})
        chart=alt.Chart(cohort).mark_line(point=True,strokeWidth=2).encode(
            x=alt.X("quarter:T",axis=alt.Axis(format="%b %y",tickCount=4,labelAngle=0),title=None),
            y=alt.Y("hit_rate:Q",axis=alt.Axis(format=".0%",tickCount=4),scale=alt.Scale(domain=[0,1]),title="Hit rate"),
            color=alt.Color("strategy:N",scale=alt.Scale(domain=["Combined AI","Technical AI","Momentum"],range=[BLUE,PURPLE,TEAL]),legend=alt.Legend(orient="bottom",title=None)),
            tooltip=[alt.Tooltip("quarter:T",format="%b %Y"),"strategy:N",alt.Tooltip("hit_rate:Q",format=".1%"),alt.Tooltip("n:Q",title="Selections")]
        ).properties(height=225)
        st.altair_chart(chart,use_container_width=True)
        st.caption("Quarterly pooled hit rates on the unseen test period only. No cumulative performance or trading costs.")
        with st.expander("Technical-only model: broader coverage"):
            bm=mf["broad_comparison"].set_index("model")
            t,m=bm.iloc[0],bm.iloc[1]
            a,b=st.columns(2)
            a.metric("Technical AI AUC",f"{t.auc:.2f}");b.metric("Momentum AUC",f"{m.auc:.2f}")
            a,b=st.columns(2);a.metric("Technical AI hit rate",percent(t.hit));b.metric("Momentum hit rate",percent(m.hit))
            st.caption(f"Separate sample: {mf['technical_meta']['test_assets']} altcoins and {mf['technical_meta']['test_rows']:,} test observations. This model powers the Technical AI live ranking; not directly comparable to the smaller fundamental cohort.")
        st.subheader("How we train and test")
        a=mf["adoption_meta"];t=mf["technical_meta"]
        st.markdown(f"""**1. Train:** {a['train_rows']:,} monthly coin-date observations, {a['train_start']} to {a['train_end']}. Returns, moving-average distances, RSI, volatility, drawdown, network activity and optional token supply/valuation.

**2. Leave a gap:** Training outcomes finish by {a['train_labels_end']}, before test dates start. No future returns or current-day on-chain observations enter historical inputs.

**3. Test:** {a['test_rows']:,} untouched observations, {a['test_start']}–{a['test_end']}. Compare the same dates/coins against returns-only AI, technical AI and momentum.

**4. Live inference:** Refit on completed labels, then apply identical feature calculations to the latest shared daily anchor. Refit is never used to recalculate the held-out results.""")
        a1,b1=st.columns(2);a1.metric("Technical training universe",t["assets"]);b1.metric("Fundamental training universe",a["assets"])
        with st.expander("Individual AI models and limitations"):
            st.dataframe(mf["individual"][["model","auc","hit","relative","absolute"]].style.format({"auc":"{:.3f}","hit":"{:.1%}","relative":"{:+.1%}","absolute":"{:+.1%}"}),hide_index=True)
            for warning in mf["warnings"]:st.warning(warning)
            st.write("Historical sample includes older and newer assets, including some distressed assets, but is not a historical top-200 membership reconstruction. Missing or delisted outcomes can bias results. Network metrics are retrospective (not release-vintage archives), chain-specific and lagged a day. Supply and valuation are optional; missing optional fields get training-only median imputation with missingness indicators. Headline sentiment, protocol TVL and fees are not validated historical inputs. No future price prediction, trading costs or calibrated probabilities.")
            st.markdown("Source: [Coin Metrics Community](https://github.com/coinmetrics/data), CC BY-NC 4.0, non-commercial research.")
    else:
        st.info("The expanded historical model is unavailable for this scan. Below is the previous returns-only validation.")
        st.subheader("Did the AI identify better coins?")
        if weak:st.warning("Not yet. The combined AI failed to beat the simple momentum comparator on both holdout measures.")
        else:st.info("The combined AI exceeded the comparator on these measures. Further independent validation is still required.")
        a,b=st.columns(2)
        a.metric("AI ranking quality (AUC)",f"{ens.auc:.2f}",help="0.50 is random ranking; 1.00 is perfect.")
        b.metric("Momentum baseline (AUC)",f"{base.auc:.2f}",help="Simple trailing relative-strength rank, tested on exactly the same held-out observations.")
        a,b=st.columns(2)
        a.metric("AI hit rate",percent(ens.top20_beat_btc),help="Fraction of AI's top 20% research selections that beat Bitcoin over the chosen future horizon.")
        b.metric("Momentum hit rate",percent(base.top20_beat_btc))
        st.write(f"**Interpretation:** Of the top fifth of coins ranked by the AI at each historical test date, {ens.top20_beat_btc:.0%} subsequently beat Bitcoin over {used_horizon} days. Simple momentum achieved {base.top20_beat_btc:.0%}. AUC near 0.50 indicates weak discrimination. Neither result is a guaranteed trading return.")
        st.subheader("Model comparison")
        label_map={"Logistic regression":"Logistic","Gradient boosting":"Boosting","Neural network (MLP)":"Neural net","Equal-weight ML ensemble":"AI ensemble",base.model:"Momentum"}
        selected_metric=st.selectbox("Compare",["Ranking quality (AUC)","Hit rate","Mean BTC-relative return","Mean USD return"])
        field={"Ranking quality (AUC)":"auc","Hit rate":"top20_beat_btc","Mean BTC-relative return":"top20_relative_return","Mean USD return":"top20_absolute_return"}[selected_metric]
        q=metrics.assign(Model=metrics.model.map(label_map),Value=metrics[field])
        ranked_chart(q,"Model","Value",selected_metric,[0,1] if field in ["auc","top20_beat_btc"] else None,".2f" if field=="auc" else ".0%")
        st.caption({"auc":"AUC: 0.50 ≈ random ranking; 1.00 = perfect ordering.","top20_beat_btc":"Hit rate of the top fifth against BTC; a coin can win relative to BTC and still lose money.","top20_relative_return":"Average forward BTC-relative return of top-fifth research picks; overlapping periods, not compounded.","top20_absolute_return":"Average forward USD price return of top-fifth picks; no costs or trading simulation."}[field])
        st.subheader("Test performance over time")
        cohort=pd.DataFrame(meta["cohorts"])
        chart=alt.Chart(cohort).mark_line(point=True,strokeWidth=2).encode(
            x=alt.X("quarter:T",axis=alt.Axis(format="%b %y",tickCount=4,labelAngle=0),title="Test quarter"),
            y=alt.Y("hit_rate:Q",axis=alt.Axis(format=".0%",tickCount=4),scale=alt.Scale(domain=[0,1]),title="Hit rate"),
            color=alt.Color("strategy:N",scale=alt.Scale(domain=["ML ensemble","Simple momentum"],range=[BLUE,TEAL]),legend=alt.Legend(orient="bottom",title=None)),
            tooltip=[alt.Tooltip("quarter:T",format="%b %Y"),"strategy:N",alt.Tooltip("hit_rate:Q",format=".1%"),alt.Tooltip("n:Q",title="Selections")]
        ).properties(height=225)
        st.altair_chart(chart,use_container_width=True)
        st.caption(f"Each point pools top-fifth selections from that quarter's held-out starting dates and counts those beating BTC after {used_horizon} days. Not cumulative returns.")
        st.subheader("How we train and test")
        st.markdown(f"""**1. Train:** {meta['training_rows']:,} observations from {meta['training_start']} to {meta['training_anchor_end']}. Models learn from actual past returns.

    **2. Leave a gap:** Training outcomes finish by {meta['train_labels_end']}, before the test begins. This avoids future-label overlap.

    **3. Test:** {meta['holdout_rows']:,} previously unseen observations, starting {meta['holdout_start']} through {meta['holdout_end']}. Compare against simple momentum.

    **4. Run live:** Refit on all completed historical labels, then calculate current scores from live returns. Historical holdout results are not recalculated using this refit.""")
        a,b=st.columns(2);a.metric("Historical altcoins",meta["assets"]);b.metric("Training observations",f"{meta['training_rows']:,}")
        with st.expander("Full model results and limitations"):
            st.dataframe(metrics.style.format({"auc":"{:.3f}","balanced_accuracy":"{:.1%}","top20_beat_btc":"{:.1%}","top20_relative_return":"{:+.1%}","top20_absolute_return":"{:+.1%}","universe_beat_btc":"{:.1%}"}),hide_index=True)
            for w in meta["warnings"]:st.warning(w)
            st.write("The sample is limited; price data can suffer survivorship and missing-delisted-outcome bias. Training uses historical price returns, not point-in-time fundamentals or news. The test windows overlap, and there is no trading-cost or liquidity simulation. Scores are not calibrated probabilities.")
            st.markdown("Source: [Coin Metrics Community](https://github.com/coinmetrics/data), CC BY-NC 4.0, noncommercial research.")
elif page=="More research":
    st.subheader("Sector and portfolio research")
    x=cycle_snapshot(d);st.write("**Cycle snapshot:** "+x["state"])
    t=sector_summary(d)
    if t.relative_coverage.ge(3).any():
        q=t[t.relative_coverage>=3].rename(columns={"sector":"Sector","median_relative_90d":"Relative return"})
        ranked_chart(q,"Sector","Relative return","90d vs BTC",fmt=".0%")
    st.caption("Sector medians are from the current universe, not historical sector indices.")
    with st.expander("Illustrative basket and price shocks"):
        slots=st.slider("Number of research slots",5,30,10);cap=st.slider("Maximum assets per sector",1,10,3)
        basket,cash=research_basket(d.assign(opportunity_score=d.research_score),slots,cap)
        st.dataframe(basket,hide_index=True,column_config={"weight":st.column_config.NumberColumn("Illustrative weight",format="percent")})
        st.caption(f"Unallocated: {cash:.0%}. Equal-weight illustration, not allocation advice.")
        if len(basket):
            shock=st.slider("Market price shock (%)",-100,100,-30)/100
            sector=st.selectbox("Additional shock sector",sorted(basket.sector.unique()))
            additional=st.slider("Additional sector shock (pp)",-100,100,-20)/100
            st.metric("Hypothetical stressed basket return",pct(basket_scenario(basket,shock,sector,additional)))
    with st.expander("Verified token unlocks"):
        st.download_button("Unlock CSV template","asset_id,unlock_date,tokens_unlocked,source_url\n","unlock_template.csv","text/csv")
        event=st.file_uploader("Upload independently verified unlocks",type="csv")
        if event:
            try:st.dataframe(unlock_schedule(pd.read_csv(event,dtype={"asset_id":str}),raw,stamp,90),hide_index=True)
            except Exception as exc:st.error(str(exc))
        st.caption("No automated unlock provider. Uploaded events are compared with current circulating supply; missing coverage remains unknown.")
    with st.expander("Macro and securities"):
        st.download_button("Macro CSV template","date,series,value,source_url\n","macro_template.csv","text/csv")
        macro=st.file_uploader("Upload sourced macro or securities series",type="csv")
        if macro:
            try:
                m=pd.read_csv(macro)
                if set(["date","series","value","source_url"])-set(m):raise ValueError("CSV requires date,series,value,source_url")
                m["date"]=pd.to_datetime(m.date,utc=True,errors="raise").dt.tz_convert(None)
                m["value"]=pd.to_numeric(m.value,errors="raise")
                if m.empty or len(m)>100000 or m[["date","series","value","source_url"]].isna().any().any() or (~np.isfinite(m.value)).any() or m.duplicated(["date","series"]).any() or not m.source_url.astype(str).str.startswith("https://").all():raise ValueError("Provide unique date/series rows, finite values and HTTPS source links.")
                series=st.selectbox("Macro series",sorted(m.series.unique()))
                m=m[m.series==series].sort_values("date")
                st.line_chart(m.set_index("date").value,color=TEAL)
            except Exception as exc:st.error(str(exc))
    st.download_button("Download raw market quotes",raw.to_csv(index=False),"raw_market_quotes.csv","text/csv")
