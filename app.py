import streamlit as st
import pandas as pd
import numpy as np
from live_model import train,MODEL_NAMES
from scan_pipeline_v3 import markets,enrich,score_snapshot,attach_evidence,targeted_news
from scan_research_v3 import cycle_snapshot,sector_summary,unlock_schedule,research_basket,basket_scenario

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
<div class="hero"><h1>AI Crypto Market Intelligence</h1><p>Long-horizon crypto opportunity research · Steven Amet</p></div>
""",unsafe_allow_html=True)

@st.cache_data(ttl=600,show_spinner=False)
def get_market():return markets()
@st.cache_data(ttl=900,show_spinner=False)
def get_evidence(cmc):return enrich(cmc)
@st.cache_resource(show_spinner=False)
def get_models(window,horizon):return train(window,horizon)
@st.cache_data(ttl=1800,show_spinner=False)
def deep_news(names,asof):return targeted_news(names,asof)
def pct(x,m=100):return f"{x*m:+.1f}%" if pd.notna(x) else "N/A"
def percent(x):return f"{x:.1%}" if pd.notna(x) else "N/A"
def compact(x):return (f"${x/1e9:,.2f}B" if x>=1e9 else f"${x/1e6:,.1f}M") if pd.notna(x) else "N/A"
def score(x):return f"{x:.1f}" if pd.notna(x) else "N/A"

st.caption("Real market data only. Research rankings are not financial recommendations or return forecasts.")
with st.sidebar:
    st.header("Scan settings")
    horizon=st.selectbox("Investment research horizon",[365,180],format_func=lambda x:f"{x} days",help="Models estimate whether an asset's price outperforms Bitcoin over this period; even an outperformer can lose money.")
    minvol=st.number_input("Minimum 24h volume (USD)",min_value=0,value=1_000_000,step=500_000,help="Liquidity screening assumption; reported volume is not guaranteed executable liquidity.")
    st.caption("Primary: CoinMarketCap top 200. If unavailable, independently ranked CoinGecko data. Quotes cached 10 minutes to respect free rate limits. No paid endpoints.")
    st.caption("Historical learning: Coin Metrics Community data (2017–2026; 51 assets including BTC).")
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
            models,metrics,meta=get_models(window,horizon)
            st.write("3. Scoring live technicals and supply/liquidity fundamentals")
            ranked=score_snapshot(raw,models,window,minvol)
            st.write("4. Fetching recent public headlines and protocol evidence")
            evidence,enrich_notices=get_evidence(cmc)
            # Search recent news for the five leading research names in a single request.
            names=tuple(ranked.dropna(subset=["research_score"]).head(5).name)
            extra,errors=deep_news(names,raw["asof"].max())
            enrich_notices=list(enrich_notices)+errors
            if not extra.empty:evidence["news"]=pd.concat([evidence.get("news",pd.DataFrame()),extra],ignore_index=True).drop_duplicates("url")
            ranked,news,protocols,chains=attach_evidence(ranked,evidence)
            st.session_state["scan"]=(raw,ranked,news,protocols,chains,metrics,meta,notices+enrich_notices,horizon,minvol,len(evidence.get("news",[])))
            progress.update(label="Research scan complete",state="complete",expanded=False)
    except Exception as exc:
        st.error(f"Scan could not finish: {type(exc).__name__}: {exc}")
        if "scan" in st.session_state:st.warning("Showing previous successful scan, not refreshed.")
if "scan" not in st.session_state:
    st.info("Press Run live AI market scan to retrieve the latest listings, calculate the real-data ML scores, and research available fundamentals and headlines. No example assets or synthetic results are shown.")
    st.stop()
raw,d,news,protocols,chains,metrics,meta,notices,used_horizon,used_minvol,total_headlines=st.session_state["scan"]
if (used_horizon,used_minvol)!=(horizon,minvol):st.info("Settings changed. Run again to apply.")
stamp=raw["asof"].max()
st.caption(f"Quote source: {raw.source.iloc[0]} · Latest quote: {stamp:%Y-%m-%d %H:%M UTC} · {used_horizon}-day horizon · {meta['window']}-day feature window")
if notices:
    with st.expander("Source availability / fallback diagnostics",expanded=not raw.source.eq("CoinMarketCap").all()):
        for n in notices:st.warning(n)
ens=metrics[metrics.model.eq("Equal-weight ML ensemble")].iloc[0]
base=metrics[metrics.model.str.contains("momentum baseline")].iloc[0]
if ens.auc<=base.auc or ens.top20_beat_btc<=base.top20_beat_btc:
    st.warning(f"Validation: the ML ensemble did not outperform the simple momentum comparator on both holdout measures (AUC {ens.auc:.3f} vs {base.auc:.3f}; top-quintile hit rate {ens.top20_beat_btc:.1%} vs {base.top20_beat_btc:.1%}). Default rank therefore uses transparent current technical and fundamental proxies. Experimental AI rank is available for comparison.")
else:st.info("Models are exploratory: the holdout is not a full trading backtest. The evidence-first rank remains the default.")
a,b,c,e,f=st.columns(5)
a.metric("Live universe",len(d))
b.metric("ML scored",int(d.ml_score.notna().sum()),help="Eligible non-BTC assets with complete trailing returns.")
c.metric("Research-ranked",int(d.research_score.notna().sum()),help="Requires model inputs plus liquidity and circulating valuation proxy.")
e.metric("Protocol coverage",int((d.protocol_records>0).sum()),help="Exact source-provider ID association only; absence is unknown.")
f.metric("Asset-linked headlines",len(news),help="Matches from retrieved RSS within 30 days, not comprehensive news coverage.")
ranktab,detailtab,cycletab,modeltab,porttab=st.tabs(["Opportunity scanner","Asset research","Cycles & sectors","Model validation","Scenarios & data"])
with ranktab:
    st.subheader("Long-horizon research leads")
    ranking=st.radio("Ranking view",["Evidence-first (default)","Experimental AI composite","ML ensemble only"],horizontal=True)
    by={"Evidence-first (default)":"research_score","Experimental AI composite":"experimental_ai_rank","ML ensemble only":"ml_score"}[ranking]
    if ranking!="Evidence-first (default)":st.caption("Experimental ranking only. Model outputs are uncalibrated classifier scores; do not interpret as return probabilities.")
    ordered=d.sort_values(by,ascending=False,na_position="last")
    o=ordered.dropna(subset=[by]).head(15)
    a,b=st.columns([1.3,1])
    with a:
        with st.container(border=True):
            st.subheader("Top 15 ranked research leads")
            if len(o):st.bar_chart(o.assign(asset=o.symbol+" · "+o.asset_id).set_index("asset")[by],color="#4B9DFF",height=285,y_label="ML score" if by=="ml_score" else "Score / 100")
            else:st.info("No complete scored assets.")
    with b:
        with st.container(border=True):
            st.subheader(f"{meta['window']}-day return versus Bitcoin")
            if len(o):st.bar_chart(o.assign(asset=o.symbol+" · "+o.asset_id).set_index("asset")[f"rel_{meta['window']}d"]*100,color="#4ED6DE",height=285,y_label="% vs BTC")
            else:st.info("No complete returns.")
    query=st.text_input("Filter universe by name or ticker")
    display=ordered[ordered.name.str.contains(query,case=False,regex=False,na=False)|ordered.symbol.str.contains(query,case=False,regex=False,na=False)] if query else ordered
    cols=["rank","symbol","name","sector","research_score","experimental_ai_rank","ml_score",*MODEL_NAMES,"momentum_score","fundamental_score","ret_7d","ret_30d","ret_90d","market_cap","volume_24h","float_proxy","headline_matches","protocol_records","exclusion_reason"]
    st.dataframe(display[cols],hide_index=True,column_config={
        "research_score":st.column_config.NumberColumn("Evidence score /100",format="%.1f",help="50% momentum percentile + 50% combined liquidity/float percentile."),
        "experimental_ai_rank":st.column_config.NumberColumn("AI composite /100",format="%.1f",help="50% ML percentile + 20% technical + 30% supply/liquidity; unvalidated composite."),
        "ml_score":st.column_config.NumberColumn("ML ensemble",format="%.3f",help="Equal mean of classifier scores; not calibrated probability."),
        **{n:st.column_config.NumberColumn(n,format="%.3f") for n in MODEL_NAMES},
        "float_proxy":st.column_config.NumberColumn("Market cap / FDV",format="percent"),
        "headline_matches":st.column_config.NumberColumn("Matched headlines",help="Headline search, not sentiment; zero matches is not no news."),
        "protocol_records":st.column_config.NumberColumn("Protocol records")})
    st.download_button("Download all market research",ordered.to_csv(index=False),"crypto_live_research.csv","text/csv")
    st.caption("Eligible research leads exclude identifiable stable/wrapped assets and low volume. News, protocol evidence and unlocks are displayed rather than numerically weighted until historical evidence is available.")
with detailtab:
    st.subheader("Asset-level research and evidence")
    labels=dict(zip(d.asset_id,d.symbol+" — "+d.name+" ("+d.asset_id+")"))
    choices=list(d.asset_id)
    aid=st.selectbox("Select a cryptocurrency",choices,format_func=labels.get)
    r=d.set_index("asset_id").loc[aid]
    a,b,c,e=st.columns(4)
    a.metric("Evidence rank",score(r.research_score));b.metric("AI composite",score(r.experimental_ai_rank));c.metric("Market cap",compact(r.market_cap));e.metric("90d return",pct(r.ret_90d,1))
    a,b,c,e=st.columns(4)
    a.metric("7d return",pct(r.ret_7d,1));b.metric("30d return",pct(r.ret_30d,1));c.metric("24h turnover",percent(r.turnover_24h));e.metric("Market cap / FDV",percent(r.float_proxy),help="Circulating valuation proxy, not a future unlock calendar.")
    st.markdown("#### Why this asset appears")
    if pd.notna(r.ml_score):
        st.write(f"The real-trained classifiers give scores of {r[MODEL_NAMES[0]]:.3f} (logistic regression), {r[MODEL_NAMES[1]]:.3f} (gradient boosting) and {r[MODEL_NAMES[2]]:.3f} (neural network). Their equal mean is {r.ml_score:.3f}. These are uncalibrated signals relative to BTC, not forecast returns.")
    else:st.info("No ML score: benchmark, eligibility or required historic-return inputs missing.")
    if pd.notna(r.research_score):st.write(f"The evidence score reflects a technical percentile of {r.momentum_score:.1f}/100 and liquidity/supply percentile of {r.fundamental_score:.1f}/100. {meta['window']}-day relative price return: {pct(r[f'rel_{meta["window"]}d'])}.")
    st.write(f"**Sector:** {r.sector}  ·  **Supply review:** {r.risk_flag}")
    if r.exclusion_reason:st.warning(r.exclusion_reason)
    st.markdown("#### Fundamental evidence")
    p=protocols[protocols.asset_id==aid] if "asset_id" in protocols else pd.DataFrame()
    ch=chains[chains.asset_id==aid] if "asset_id" in chains else pd.DataFrame()
    if not ch.empty:st.dataframe(ch,hide_index=True)
    if not p.empty:
        st.dataframe(p[["protocol","category","protocol_tvl_usd","fees_30d_usd","revenue_30d_usd","tvl_change_7d_pct","website","methodology","retrieved_at"]],hide_index=True,column_config={"website":st.column_config.LinkColumn("Protocol source")})
    if p.empty and ch.empty:st.info("No exact provider ID match for this asset in retrieved DeFi data; lack of coverage is not negative evidence.")
    st.caption("Protocol fees, protocol revenue and TVL do not necessarily accrue to token holders. Values may be unavailable.")
    st.markdown("#### Recent asset-related news (last 30 days)")
    n=news[news.asset_id.eq(aid)]
    if not n.empty:st.dataframe(n[["published","source","headline","topic","url"]],hide_index=True,column_config={"url":st.column_config.LinkColumn("Read source")})
    else:st.info("No direct asset-name/verified alias matches in retrieved headlines. This does not establish an absence of news.")
    st.caption(f"Lookback 30 days; {total_headlines} feed/search records retrieved before filtering. Automatically searches the top five evidence-ranked names and matches available headlines across all assets. Keyword topic tags are research prompts, not sentiment or verified catalyst impact; RSS history may be shorter than 30 days.")
    if st.button("Search this asset's last 30 days of news"):
        with st.spinner("Searching news headlines…"):
            extra,errors=deep_news((str(r["name"]),str(r.symbol)),stamp)
        st.session_state["asset_extra_news"]=(aid,stamp,extra,errors)
    if "asset_extra_news" in st.session_state:
        selected,seen_at,extra,errors=st.session_state["asset_extra_news"]
        if selected==aid and seen_at==stamp:
            for err in errors:st.warning(err)
            if extra.empty:st.info("No search results retrieved.")
            else:
                st.caption("Additional search results; text matching can include unrelated items. Read original articles.")
                st.dataframe(extra,hide_index=True,column_config={"url":st.column_config.LinkColumn("Read source")})
    st.markdown("#### Risks and follow-up")
    st.write("Review token unlock dates, liquidity, concentration, token holder value capture, competition, security and counter-evidence. News context should be read at the originating source.")
with cycletab:
    st.subheader("Market regime and sector strength")
    x=cycle_snapshot(d);st.write("**Cycle snapshot:** "+x["state"])
    a,b,c,e=st.columns(4)
    a.metric("BTC 30d",pct(x["btc30"],1));b.metric("BTC 90d",pct(x["btc90"],1));c.metric("Positive altcoin breadth",percent(x["breadth"]));e.metric("Altcoins beating BTC",percent(x["alt_outperformance"]))
    t=sector_summary(d)
    if t.relative_coverage.ge(3).any():st.bar_chart(t[t.relative_coverage>=3].set_index("sector").median_relative_90d*100,color="#4B9DFF",y_label="% vs BTC")
    st.dataframe(t,hide_index=True,column_config={"median_relative_90d":st.column_config.NumberColumn("Median relative 90d",format="percent"),"share_beat_btc":st.column_config.NumberColumn("Beat BTC",format="percent")})
    st.caption("Rule-based snapshot, not a cycle prediction. Tags are heuristic and may be absent in fallback mode.")
with modeltab:
    st.subheader("Real historical out-of-sample validation")
    a,b,c,e=st.columns(4)
    a.metric("Historical alt assets",meta["assets"]);b.metric("Training observations",meta["training_rows"]);c.metric("Holdout observations",meta["holdout_rows"]);e.metric("Holdout starts",meta["holdout_start"])
    st.dataframe(metrics.style.format({"auc":"{:.3f}","balanced_accuracy":"{:.1%}","top20_beat_btc":"{:.1%}","top20_relative_return":"{:+.1%}","top20_absolute_return":"{:+.1%}","universe_beat_btc":"{:.1%}"}),hide_index=True)
    st.caption(f"Train labels end {meta['train_labels_end']} before first holdout anchor {meta['holdout_start']}. Holdout anchors end {meta['holdout_end']}, final refit uses completed labels through {meta['last_label_date']}. Overlapping horizons are not compounded portfolio returns.")
    for warning in meta["warnings"]:st.warning(warning)
    st.markdown("**Training method.** Real Coin Metrics Community PriceUSD history for 51 historical assets including BTC, not selected from today's top 200. Features: trailing log price returns, benchmark returns and relative returns over 7/30/90 days (7/30 fallback). Target: future relative price return greater than zero. Holdout is chronological and purged for forward-label overlap. Models were refit only after holdout diagnostics. Live market quotes are intraday while training prices use UTC reference closes. Historical sample is limited and can suffer survivorship and missing-delisted-outcome bias. Current fundamentals and news are not backfilled into price-model training. No calibrated probabilities, independent confirmation of alpha or realistic execution backtest.")
    st.markdown("Data: [Coin Metrics Community](https://github.com/coinmetrics/data), CC BY-NC 4.0; derived training panel is only for noncommercial educational use.")
with porttab:
    st.subheader("Illustrative research basket")
    slots=st.slider("Number of research slots",5,30,10);cap=st.slider("Maximum assets per sector",1,10,3)
    basket,cash=research_basket(d.assign(opportunity_score=d.research_score),slots,cap)
    st.dataframe(basket,hide_index=True,column_config={"weight":st.column_config.NumberColumn("Illustrative weight",format="percent")})
    st.caption(f"Unallocated: {cash:.0%}. Equal-weight watchlist illustration, not allocation advice.")
    if len(basket):
        shock=st.slider("Common market price shock (%)",-100,100,-30)/100
        sector=st.selectbox("Additional shock sector",sorted(basket.sector.unique()))
        additional=st.slider("Additional sector shock (pp)",-100,100,-20)/100
        st.metric("Hypothetical stressed basket return",pct(basket_scenario(basket,shock,sector,additional)))
    st.subheader("Verified token unlocks")
    st.download_button("Unlock CSV template","asset_id,unlock_date,tokens_unlocked,source_url\n","unlock_template.csv","text/csv")
    event=st.file_uploader("Upload independently verified unlocks",type="csv")
    if event:
        try:st.dataframe(unlock_schedule(pd.read_csv(event,dtype={"asset_id":str}),raw,stamp,90),hide_index=True)
        except Exception as exc:st.error(str(exc))
    st.caption("No automated unlock provider. Uploaded events are compared with current circulating supply; missing coverage remains unknown.")
    st.subheader("Macro / securities context")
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
            st.line_chart(m.set_index("date").value,color="#4ED6DE");st.dataframe(m.tail(10),hide_index=True)
        except Exception as exc:st.error(str(exc))
    st.caption("Separate macro evidence, not used in the crypto model.")
    st.download_button("Download raw market quotes",raw.to_csv(index=False),"raw_market_quotes.csv","text/csv")
