import streamlit as st
import pandas as pd
import numpy as np
from data import fetch_market,clean_market,chain_fundamentals,protocol_fundamentals,demo_market,demo_history
from screen import rank_market
from model import features,train_models,FEATURES
from research import add_sectors,cycle_snapshot,sector_summary,unlock_schedule,fetch_headlines,search_headlines,research_basket,basket_scenario

st.set_page_config(page_title="AI Crypto Market Intelligence",page_icon="📊",layout="wide")
st.markdown("""
<style>
.block-container{max-width:1600px;padding:1.6rem 2rem;}
[data-testid="stSidebar"]{border-right:1px solid #293C54;}
[data-testid="stMetric"]{background:linear-gradient(150deg,#142438,#101B2A 72%);border:1px solid #29415D;border-radius:10px;padding:.7rem 1rem;min-height:96px;}
[data-testid="stMetricValue"]{color:#82BEFF;font-weight:650;font-size:clamp(1.25rem,2vw,1.9rem);}
.hero{padding:20px 24px;border:1px solid #2A405B;border-radius:13px;border-left:4px solid #4B9DFF;background:linear-gradient(110deg,#14273D,#0E1828 62%);}
.hero h1{font-size:clamp(1.4rem,2.4vw,2.15rem);line-height:1.2;margin:.4rem 0;}
.hero p{color:#B5C9E0;margin:0;}
@media(max-width:800px){.block-container{padding:.8rem;}}
</style>
<div class="hero"><h1>AI Crypto Market Intelligence</h1><p>Long-horizon opportunity research · Steven Amet</p></div>
""",unsafe_allow_html=True)
st.caption("Research prototype · No trading, accounts or paid APIs · Rankings are research signals, not buy/sell recommendations.")
page=st.sidebar.radio("Research section",["Market overview","Market cycles & sectors","Asset research","Catalysts & news","ML model lab","Portfolio scenarios","Data & methodology"])
mode=st.sidebar.selectbox("Market data source",["Fictional demo","CoinMarketCap — live snapshot","Upload market snapshot"])
minvol=st.sidebar.number_input("Minimum 24h volume (USD)",min_value=0,value=1_000_000,step=500_000,help="Research liquidity screen, not proof of executable liquidity.")
@st.cache_data(ttl=900,show_spinner=False)
def cached_market(): return fetch_market(200)
@st.cache_data(ttl=3600,show_spinner=False)
def cached_tvl(): return chain_fundamentals()
@st.cache_data(ttl=3600,show_spinner=False)
def cached_protocols(): return protocol_fundamentals()
@st.cache_data(ttl=900,show_spinner=False)
def get_headlines(): return fetch_headlines()
raw=None
if mode=="Fictional demo":
    raw=demo_market()
elif mode=="CoinMarketCap — live snapshot":
    st.sidebar.caption("Keyless CMC public API, cached 15 minutes; no paid fallback.")
    if st.sidebar.button("Fetch / refresh live data",type="primary"):
        try:
            with st.spinner("Retrieving CoinMarketCap listings…"):
                cached_market.clear();st.session_state["live_market"]=cached_market()
        except Exception as exc:
            st.session_state.pop("live_market",None);st.error(f"Market data unavailable: {exc}")
    raw=st.session_state.get("live_market")
else:
    file=st.sidebar.file_uploader("Current market snapshot CSV",type="csv")
    if file:
        try: raw=clean_market(pd.read_csv(file,dtype={"asset_id":str}))
        except Exception as exc: st.error(str(exc))
if raw is not None:
    scored=add_sectors(rank_market(raw,minvol))
    if mode=="Fictional demo": st.warning("Fictional example assets, prices, returns and model results. Not actual crypto rankings.")
    else: st.caption(f"Rows as of {raw['asof'].min()} to {raw['asof'].max()} · Source: {', '.join(raw.source.unique().astype(str))}")
else:
    scored=None

def explain():
    st.markdown("""
**Screen methodology**

- 50% relative momentum: percentile of 30-day and 90-day performance versus the benchmark (40% and 60% within this component).
- 25% turnover: rank of reported 24-hour volume / market capitalisation.
- 25% circulating valuation proxy: rank of market cap / fully diluted value.
- Identified stablecoins, wrapped/pegged assets and low-volume assets are excluded. Missing inputs remain unranked.

This is an illustrative, untrained heuristic, not a probability or forecast. High reported turnover can be inflated. FDV ratios are not unlock schedules or proof of token value capture. Sector-specific protocol metrics remain separate rather than treating all tokens like equities.
""")

if page in ("Market overview","Asset research"):
    if scored is None:
        st.info("Fetch live data or upload a CSV to continue. The ML lab can be used independently.");st.stop()
    count=scored.opportunity_score.notna().sum()
    a,b,c,d,e=st.columns(5)
    a.metric("Universe",len(scored))
    b.metric("Eligible",int(scored.eligible.sum()),help="Passes initial type, price, market cap and volume filters.")
    c.metric("Scored",int(count),help="Eligible with all required inputs; missing means unknown.")
    d.metric("BTC 90d",f"{scored.loc[scored.asset_id.isin(['1','DEMO-BTC']),'ret_90d'].iloc[0]:.1f}%" if scored.asset_id.isin(['1','DEMO-BTC']).sum()==1 else "N/A")
    e.metric("Positive 90d",f"{(scored.loc[scored.eligible,'ret_90d'].dropna()>0).mean():.0%}" if scored.loc[scored.eligible,'ret_90d'].notna().any() else "N/A",help="Share of eligible assets with available positive 90-day USD price returns.")
    if page=="Market overview":
        a,b=st.columns([1.4,1])
        with a:
            with st.container(border=True):
                st.subheader("Top research leads",help="Relative percentile screen; not expected returns.")
                top=scored.dropna(subset=["opportunity_score"]).head(15)
                if len(top):
                    st.bar_chart(top.assign(label=top.symbol+" · "+top.asset_id).set_index("label")["opportunity_score"],height=260,color="#4B9DFF",y_label="Screen score / 100")
                else: st.info("Not enough complete eligible records.")
        with b:
            with st.container(border=True):
                st.subheader("90-day relative momentum")
                if len(top):
                    st.bar_chart(top.assign(label=top.symbol+" · "+top.asset_id).set_index("label")["rel_90d"]*100,height=260,color="#4ED6DE",y_label="% versus BTC")
                else: st.info("Benchmark or return data missing.")
        st.subheader("Research universe")
        cols=["rank","asset_id","symbol","name","sector","opportunity_score","momentum_score","liquidity_score","float_score","market_cap","volume_24h","ret_30d","ret_90d","float_proxy","risk_flag","eligible","exclusion_reason"]
        st.dataframe(scored[cols],hide_index=True,use_container_width=True,
            column_config={"opportunity_score":st.column_config.NumberColumn("Research score",format="%.1f",help="Untrained weighted percentile rank of momentum, turnover and float proxy."),
            "float_proxy":st.column_config.NumberColumn("Market cap / FDV",format="percent",help="Approximate circulating valuation share; check actual unlocks."),
            "ret_30d":st.column_config.NumberColumn("30d return %",format="%.1f"),"ret_90d":st.column_config.NumberColumn("90d return %",format="%.1f")})
        st.download_button("Download ranked universe",scored.to_csv(index=False),"crypto_research_screen.csv","text/csv")
        with st.expander("How the screening score works"): explain()
        if mode=="CoinMarketCap — live snapshot":
            st.subheader("Protocol fundamentals — free DefiLlama data")
            st.caption("Separate evidence table, matched by exact provider CMC ID. Multiple protocols for one token are displayed separately. Fees and revenue do not necessarily accrue to token holders.")
            if st.button("Fetch protocol TVL, fees & revenue"):
                try:
                    with st.spinner("Retrieving available protocol metrics…"):
                        st.session_state["protocols"]=cached_protocols()
                except Exception as exc: st.error(f"Protocol data unavailable: {exc}")
            if "protocols" in st.session_state:
                protocols,notices=st.session_state["protocols"]
                for notice in notices: st.warning(notice)
                joined=protocols.merge(scored[["asset_id","symbol","rank"]],on="asset_id",how="inner").sort_values("rank")
                st.caption(f"{joined.asset_id.nunique()} of {len(scored)} assets matched; {len(joined)} protocol records. Missing values are not zero.")
                st.dataframe(joined[["asset_id","symbol","protocol","category","protocol_tvl_usd","fees_30d_usd","revenue_30d_usd","tvl_change_7d_pct","retrieved_at"]],hide_index=True)
                st.download_button("Download protocol evidence",joined.to_csv(index=False),"protocol_evidence.csv","text/csv")
    else:
        labels=dict(zip(scored.asset_id,scored.symbol+" — "+scored.name+" ("+scored.asset_id+")"))
        aid=st.selectbox("Asset",list(labels),format_func=labels.get)
        r=scored.set_index("asset_id").loc[aid]
        st.subheader(labels[aid])
        a,b,c=st.columns(3)
        a.metric("Market cap / FDV",f"{r.float_proxy:.1%}" if pd.notna(r.float_proxy) else "N/A",help="Valuation-based dilution proxy, not a dated unlock schedule.")
        b.metric("24h turnover",f"{r.turnover_24h:.1%}" if pd.notna(r.turnover_24h) else "N/A")
        c.metric("90d relative return",f"{r.rel_90d:+.1%}" if pd.notna(r.rel_90d) else "N/A")
        st.write("**Screen flag:**",r.risk_flag)
        st.write("**Research sector:**",r.sector)
        st.write("**Tags:**",r.tags or "Not supplied")
        st.subheader("Fundamental evidence")
        if mode=="CoinMarketCap — live snapshot":
            if st.button("Retrieve available chain TVL from DefiLlama"):
                try: st.session_state["tvl"]=cached_tvl()
                except Exception as exc: st.error(f"TVL unavailable: {exc}")
            if "tvl" in st.session_state:
                match=st.session_state["tvl"].query("asset_id == @aid")
                if match.empty: st.info("No unique exact CMC ID association from the chain provider.")
                else: st.dataframe(match,hide_index=True)
            st.caption("Chain TVL is not protocol revenue, token-holder revenue or an equity valuation. Source: DefiLlama; retrieved time shown.")
            if st.button("Retrieve associated protocol fees and revenue"):
                try: st.session_state["protocols"]=cached_protocols()
                except Exception as exc: st.error(f"Protocol data unavailable: {exc}")
            if "protocols" in st.session_state:
                protocols,notices=st.session_state["protocols"]
                for notice in notices: st.warning(notice)
                match=protocols[protocols.asset_id==aid]
                if match.empty: st.info("No exact CMC ID association in the protocol data.")
                else: st.dataframe(match[["protocol","category","protocol_tvl_usd","fees_30d_usd","revenue_30d_usd","website","methodology","retrieved_at"]].astype(str),hide_index=True)
            st.caption("No token value accrual is inferred from protocol revenue. Review methodology and attribution.")
        else: st.caption("Live DefiLlama lookups are only enabled in CoinMarketCap mode to prevent mixing fictional and actual assets.")
        st.markdown("**Due diligence checklist**")
        for task in ["Review circulating supply and verified unlock calendar","Check sector-specific fees, revenue and value accruing to token holders","Investigate active users, adoption and competition","Review concentration, security incidents and governance","Document catalysts and counter-evidence"]:
            st.write("• "+task)
        notes=st.text_area("Research notes & evidence URLs",key=f"research_{aid}",height=180)
        st.download_button("Download research notes",f"{labels[aid]}\n\n{notes}","research_notes.txt","text/plain")
        with st.expander("Input metrics and source"): st.dataframe(r.to_frame("Value").astype(str))
elif page=="Market cycles & sectors":
    if scored is None:
        st.info("Fetch a current snapshot to analyse the market.");st.stop()
    st.header("Market cycle & sector rotation")
    x=cycle_snapshot(scored)
    st.subheader(x["state"],help="Illustrative snapshot rule: both BTC 30d and 90d positive & breadth ≥60% signals broad positive trend; both negative & breadth ≤40% signals broad negative trend. Other combinations are mixed; not a bull-run timing forecast.")
    def pct(x,m=100): return f"{x*m:.1f}%" if pd.notna(x) else "N/A"
    a,b,c,d=st.columns(4)
    a.metric("BTC 30d",pct(x["btc30"],1))
    b.metric("BTC 90d",pct(x["btc90"],1))
    c.metric("Altcoin breadth",pct(x["breadth"]),help="Share of eligible non-BTC assets with a positive 90d price return.")
    d.metric("Alts beating BTC",pct(x["alt_outperformance"]),help="Share with positive 90-day relative return.")
    st.caption(f"90-day return coverage: {x['coverage']} of {x['eligible']} eligible ex-BTC assets. BTC share of the displayed snapshot market cap: {pct(x['sample_btc_share'])}; not total-market dominance.")
    t=sector_summary(scored)
    with st.container(border=True):
        st.subheader("Sector relative strength",help="Median 90-day asset return relative to BTC within each heuristic sector. Not a time-series sector index.")
        chart=t[t.relative_coverage>=3].dropna(subset=["median_relative_90d"])
        if not chart.empty: st.bar_chart(chart.set_index("sector").median_relative_90d*100,color="#4B9DFF",y_label="% vs BTC")
        else: st.info("Insufficient sector coverage.")
    st.dataframe(t,hide_index=True,column_config={"median_relative_90d":st.column_config.NumberColumn("Median relative 90d",format="percent"),"share_beat_btc":st.column_config.NumberColumn("Beat BTC",format="percent")})
    st.caption("Sector assignments use a fixed first-match tag hierarchy; overlapping classifications are simplified. Unclassified assets stay visible. A snapshot of today's universe can have selection bias.")
    st.download_button("Download sector analysis",t.to_csv(index=False),"sector_analysis.csv","text/csv")
    st.subheader("Macro and cross-asset context")
    st.caption("Optional monthly or daily, date-stamped observations from a verified source: interest rates, dollar index, equity indices or gold. Kept separate from crypto price models; do not treat mixed units as directly comparable.")
    st.download_button("Macro CSV template","date,series,value,source_url\n","macro_template.csv","text/csv")
    macro=st.file_uploader("Upload macro / securities series CSV",type="csv")
    if macro:
        try:
            m=pd.read_csv(macro)
            if set(["date","series","value","source_url"])-set(m): raise ValueError("CSV requires date,series,value,source_url.")
            m["date"]=pd.to_datetime(m.date,utc=True,errors="raise").dt.tz_convert(None)
            m["value"]=pd.to_numeric(m.value,errors="raise")
            if m.empty or len(m)>100000 or m[["date","series","value","source_url"]].isna().any().any() or (~np.isfinite(m.value)).any() or m.duplicated(["date","series"]).any() or not m.source_url.astype(str).str.startswith("https://").all(): raise ValueError("Provide unique date/series rows, finite values and HTTPS source links.")
            series=st.selectbox("Macro series",sorted(m.series.unique()))
            m=m[m.series==series].sort_values("date")
            st.line_chart(m.set_index("date").value,color="#4ED6DE")
            st.dataframe(m.tail(10),hide_index=True)
        except Exception as exc: st.error(str(exc))
elif page=="Catalysts & news":
    st.header("Catalysts, token unlocks & news")
    st.caption("Separate evidence from ranking. No automatic sentiment claims or inferred unlocks.")
    if mode=="Fictional demo":
        st.info("Switch to a real snapshot to import a verified unlock calendar. Fictional assets are never matched to live news.")
    elif scored is not None:
        st.subheader("Upcoming token unlocks")
        st.caption("Upload independently verified amounts from project vesting documentation or another permitted public source. No coverage does not mean no unlocks. Percentage uses circulating supply at the market snapshot, not projected future supply.")
        st.download_button("Unlock CSV template","asset_id,unlock_date,tokens_unlocked,source_url\n","unlock_template.csv","text/csv")
        event=st.file_uploader("Verified unlock CSV",type="csv")
        horizon=st.selectbox("Forward calendar days",[30,90,180,365],index=1)
        if event:
            try:
                ev=unlock_schedule(pd.read_csv(event,dtype={"asset_id":str}),raw,raw["asof"].max(),horizon)
                if ev.empty: st.info("No imported events in the selected window; missing coverage is unknown.")
                else:
                    st.caption(f"{len(ev)} imported events; {ev.symbol.notna().sum()} matched market rows. Verify source and current circulating supply.")
                    st.dataframe(ev,hide_index=True,column_config={"pct_of_snapshot_circulating":st.column_config.NumberColumn("Unlock / circulating supply",format="percent"),"source_url":st.column_config.LinkColumn("Evidence")})
                    st.download_button("Download unlock review",ev.to_csv(index=False),"unlock_review.csv","text/csv")
            except Exception as exc: st.error(str(exc))
    st.subheader("Latest crypto headlines")
    st.caption("Public RSS title/link metadata from Cointelegraph, CoinDesk and Ethereum Foundation. Search exact phrases manually; no matching, sentiment predictions or paywalled article scraping.")
    if st.button("Fetch public headlines"):
        try:
            with st.spinner("Refreshing public news feeds…"):
                st.session_state["headlines"]=get_headlines()
        except Exception as exc: st.error(f"Feeds unavailable: {exc}")
    if "headlines" in st.session_state:
        headlines,notices=st.session_state["headlines"]
        for notice in notices: st.warning(notice)
        query=st.text_input("Filter headlines (e.g. Bitcoin, regulation, upgrade)")
        h=search_headlines(headlines,query)
        st.caption(f"{len(h)} headlines matched. Read original sources for context.")
        st.dataframe(h,hide_index=True,column_config={"url":st.column_config.LinkColumn("Article")})
elif page=="Portfolio scenarios":
    if scored is None:
        st.info("Fetch a market snapshot first.");st.stop()
    st.header("Illustrative research basket")
    st.caption("A sector-diversified watchlist example from the unvalidated screen, not an investment allocation recommendation. Excludes BTC from the sample basket; any unfilled weight stays unallocated.")
    n=st.slider("Number of research slots",5,30,10)
    cap=st.slider("Maximum assets per sector",1,10,3)
    basket,cash=research_basket(scored,n,cap)
    a,b,c=st.columns(3)
    a.metric("Selected research leads",len(basket))
    b.metric("Unallocated weight",f"{cash:.0%}")
    c.metric("Represented sectors",basket.sector.nunique())
    st.dataframe(basket,hide_index=True,column_config={"weight":st.column_config.NumberColumn("Illustrative weight",format="percent")})
    if not basket.empty:
        st.bar_chart(basket.groupby("sector").weight.sum()*100,color="#4B9DFF",y_label="Illustrative weight %")
        st.subheader("Deterministic price shock")
        market_shock=st.slider("Common market shock (%)",-100,100,-30)/100
        sector=st.selectbox("Sector subject to extra shock",sorted(basket.sector.unique()))
        additional=st.slider("Additional sector shock (percentage points)",-100,100,-20)/100
        change=basket_scenario(basket,market_shock,sector,additional)
        st.metric("Hypothetical basket return",f"{change:+.1%}",help="Sum of illustrative weights × shocked price returns; unallocated weight unchanged, individual losses floored at -100%.")
        st.caption("User-defined stress, not probability or forecast. No historical covariance, execution, fees, liquidity or stablecoin risks modelled.")
        st.download_button("Download research basket",basket.to_csv(index=False),"research_basket.csv","text/csv")
elif page=="ML model lab":
    st.header("180 / 365-day relative-outperformance model")
    st.caption("Models use past daily price features only. The fundamental screen above is separate until time-stamped historical fundamentals are available.")
    demo=st.radio("History input",["Synthetic demonstration","Upload real daily price history"],horizontal=True)
    horizon=st.selectbox("Forward horizon (calendar days)",[180,365])
    file=st.file_uploader("Historical close CSV: date, asset_id, close",type="csv",disabled=demo.startswith("Synthetic"))
    benchmark=st.text_input("Benchmark asset ID",value="DEMO-BTC" if demo.startswith("Synthetic") else "1",key="bench_"+demo)
    st.caption("Use BTC, or explicitly select a benchmark present in the same quote currency. Prices must use a consistent complete UTC-day close convention.")
    if st.button("Train & evaluate models",type="primary"):
        st.session_state.pop("ml_report",None)
        try:
            if demo.startswith("Synthetic"): history=demo_history()
            elif file: history=pd.read_csv(file,dtype={"asset_id":str})
            else: raise ValueError("Upload multi-year daily price history.")
            with st.spinner("Building lagged features and evaluating chronological holdout…"):
                panel=features(history,benchmark,horizon)
                metrics,current,meta=train_models(panel,horizon)
            st.session_state["ml_report"]=(metrics,current,meta,demo,horizon,benchmark)
        except Exception as exc: st.error(str(exc))
    if "ml_report" in st.session_state:
        metrics,current,meta,used,h,b=st.session_state["ml_report"]
        st.caption(f"Completed run: {used} · {h} days · Benchmark {b}")
        if used.startswith("Synthetic"): st.warning("Synthetic test only — performance has no implication for real markets.")
        a,b1,c,d=st.columns(4)
        a.metric("Training observations",meta["training_rows"]);b1.metric("Holdout observations",meta["test_rows"])
        c.metric("Test assets",meta["assets_test"]);d.metric("Holdout start",meta["test_start"])
        st.subheader("Out-of-sample comparison")
        st.dataframe(metrics.style.format({"ROC AUC":"{:.3f}","Balanced accuracy":"{:.1%}","Top quintile hit rate":"{:.1%}","Top quintile mean relative return":"{:+.1%}","All assets hit rate":"{:.1%}"}),hide_index=True)
        if meta.get("fit_warnings"): st.warning("Model convergence diagnostics: " + "; ".join(meta["fit_warnings"]))
        st.caption(f"Training labels ended by {meta['training_last_label']}; test anchors through {meta['test_end']}. Forward windows overlap, so these are observational diagnostics, not compounded portfolio returns. Scores are not calibrated probabilities.")
        st.subheader(f"Latest model scores · {meta['latest_date']}")
        if current.empty: st.info("No complete asset features on the latest panel date.")
        else:
            st.dataframe(current[["asset_id","Ensemble score","Logistic baseline","Gradient boosting","Neural network (MLP)","mom90","rel90","rsi14","sma200_gap","vol90","drawdown200"]],hide_index=True)
            st.download_button("Download model scores",current.to_csv(index=False),"model_scores.csv","text/csv")
    with st.expander("Model definitions and limitations"):
        st.markdown("""
- Label: future price ratio to BTC, divided by its starting ratio, minus 1. Positive means outperformance (even if both fall).
- Inputs: 30/90/180-day momentum, 90/180-day BTC-relative return, SMA50 and SMA200 gaps, simple 14-day RSI, normalised MACD line, 90-day annualised volatility, 200-day peak drawdown and BTC market trend.
- Month-end observations split chronologically. Training labels must end strictly before the first holdout date. Scaling is fitted only on training data.
- Fit logistic regression, gradient boosted trees and a small multilayer perceptron separately; fixed equal-weight score combination. Compare against a simple 90-day relative momentum baseline (within-date percentile score; its 0.5 threshold is a rank, not a probability).
- Missing/delisted outcomes are omitted, not assumed zero. Supply historical universes and delisting outcomes before treating this as investable evidence. Price returns exclude fees, slippage and costs.
""")
else:
    st.header("Sources and methodology")
    explain()
    st.markdown("""
- **CoinMarketCap:** current market snapshot endpoint, no API key. Data may be stale, rate limited or restricted by provider terms.
- **DefiLlama:** optional chain and protocol TVL, 30-day fees and revenue via exact provider IDs; no paid endpoint.
- **Historical price panel:** upload your own verified daily series. Included CLI downloads Binance public monthly USDT spot archives using researcher-verified mappings. No exchange accounts, orders or private keys.
- **Scheduled collection:** run `python collect.py` manually or schedule locally to archive point-in-time market snapshots; no automatic scheduler in the app.
- Current top-200 constituents cannot be copied backwards into a historical universe as if known then. Live fundamentals are not retroactively included in the technical model.
""")
    if raw is not None: st.download_button("Download raw market snapshot",raw.to_csv(index=False),"market_snapshot.csv","text/csv")
    st.download_button("Daily history CSV template","date,asset_id,close\n","history_template.csv","text/csv")
    st.download_button("Identity mapping CSV template","asset_id,pair,identity_source\n","asset_mapping_template.csv","text/csv")
