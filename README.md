# AI Crypto Market Intelligence & Opportunity Scanner

**Author: Steven Amet** | Python · scikit-learn · Streamlit · No paid APIs

A long-horizon crypto research prototype with two deliberately distinct workflows:

1. **Current top-200 research screen**: market and token supply proxies, price momentum and liquidity, with source timestamps. This is a fixed, explainable heuristic, not a trained forecast.
2. **Technical machine learning lab**: train logistic regression, gradient boosted trees and a small multilayer perceptron on a verified multi-year daily price panel. Estimate relative outperformance of BTC over 180 or 365 calendar days. No claim is made that these models forecast a future bull run.

## Quick start

Python 3.10+ and a terminal (JupyterLab terminal is fine).

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first screen contains **200 entirely fictional example assets**. The synthetic training panel has 40 fictional alt assets plus a fictional benchmark over six years. Synthetic tests only verify functionality. Choose CoinMarketCap mode and click Fetch / refresh live data for real market listings. The system never switches to a paid plan or endpoint. No API key, card, wallet or trading account is required. Public feeds have availability, rate and usage restrictions; terms may change.

## Research screen

Uses the documented keyless CoinMarketCap listings endpoint with USD quotes and market-cap rank. The source may return fewer than 200; coverage and timestamps are visible. Only known stable/wrapped/pegged tags and selected symbols are filtered; manually review exclusions and remaining assets.

Score (0–100 cross-sectional percentile scale, not a probability): 50% BTC-relative 30/90-day momentum, 25% 24-hour reported volume / market capitalisation, 25% market cap / FDV as a circulating valuation proxy. Scores require all inputs and an eligible, valid, positive market cap, price and liquidity screen. The default $1m 24h volume filter is a design assumption, adjustable by the user. High turnover can reflect speculative activity or wash trading. The float proxy does not forecast token emissions; verify actual token supply, unlocks and token value accrual. Market cap and FDV are not company book or enterprise value.

Asset research shows source inputs, due diligence checklist, editable research notes, and optional DefiLlama chain TVL (unique direct CMC ID) and protocol TVL, 30-day fees and protocol revenue (exact CMC and DefiLlama protocol IDs). Related protocols are shown separately, never summed as a token valuation. The source may have incomplete coverage. TVL is not revenue or a token-holder claim; protocol revenue is not automatically attributed to token holders. The V2 calendar accepts researcher-verified unlocks, not an automatically generated unlock forecast; no automatic on-chain adoption, sentiment, developer activity or token-holder revenue estimates are made.

## Market cycles, catalysts and scenario research (V2)

- **Market regime:** illustrative positive / negative / mixed snapshot using BTC 30/90-day returns and eligible altcoin 90-day breadth (60% / 40% cutoffs). Not a cycle-timing forecast. Sample BTC market-cap share is not global market dominance.
- **Sector rotation:** single research grouping from a fixed first-match tag hierarchy. Sector medians and share beating BTC over 90 days; fewer than three observed returns omitted from the chart. These are current-cohort cross sections, not historical sector indices; multi-sector tokens may be misclassified.
- **Token unlocks:** upload independently verified `asset_id,unlock_date,tokens_unlocked,source_url`; compare amounts against current circulating supply. Dates measured from the quote snapshot. No auto unlock provider or hypothetical zero coverage. Combine verified same-date tranches before uploading.
- **News:** opt-in fixed public RSS sources (Cointelegraph, CoinDesk, Ethereum Foundation), cached 15 minutes; displays headlines, dates and links only, with literal phrase search. No article scraping, automated sentiment or hallucinated summary. Sources can fail or change; unavailable feeds are reported.
- **Macro and securities context:** upload sourced `date,series,value,source_url` series for rates, dollar, indices, stocks, gold or other benchmarks. Inputs are charted separately, not merged into the crypto model. No paid market/fundamental endpoints.
- **Portfolio scenarios:** equal-weight research slots, configurable sector count cap, unfilled slots unallocated, user-defined uniform and extra sector shocks. This is a deterministic stress illustration, not portfolio optimisation, trade advice or a historical backtest.
- **Model comparison:** chronological out-of-sample results also include a simple 90-day BTC-relative momentum rank baseline; its balanced-accuracy cutoff is a rank threshold rather than a probability. Models must demonstrate incremental value over simple momentum in real historical data.

## Technical model

Upload a CSV with `date,asset_id,close`. Every daily price must use the **same quote currency (or stablecoin pair) and UTC close convention**. Keep consistent unique provider IDs throughout. Use BTC as benchmark (CMC ID `1` for actual CMC-based input IDs). Include historical assets even if they later fell out of the top 200. Denote migrations/delistings explicitly and reconcile return histories before use.

### Download public exchange data (optional, local machine only)

The `download_history.py` CLI downloads daily spot-price monthly archives from Binance's documented public archive. It requires a researcher-verified mapping CSV: `asset_id,pair,identity_source`. Use official listing or contract verification; symbol matches alone are unsafe. Example of a single mapping row for Bitcoin (verify current exchange listing and ID yourself):

```csv
asset_id,pair,identity_source
1,BTCUSDT,https://coinmarketcap.com/currencies/bitcoin/
```

Add at least 8 other verified assets with sufficient multi-year histories. Include historical/delisted instruments, not only today's winners. Use matching USDT spot pairs for every asset to avoid currency inconsistencies; BTC-relative price ratios cancel the shared quote currency algebraically, but venue, spread, data and stablecoin risks remain.

```bash
python download_history.py --mapping asset_mapping.csv --start 2020-01 --end 2025-12 --output history.csv
```

Up to 50 mappings per batch, completed months only, cached archives, no automatic retry beyond missing-file skips. Combine separate non-overlapping asset batches if needed. Avoid redistributing raw vendor archives without permissions. The archive loader handles millisecond and microsecond timestamps. Some assets have missing histories, redenominations or delistings. Verify identity and completeness. Endpoint availability and provider terms may vary.

## Model design

- 13 technical/regime features: 30/90/180-day momentum, BTC-relative 90/180-day return, price versus 50/200-day SMA, simple RSI(14), MACD line divided by price, 90-day annualised volatility, drawdown from trailing 200-day peak, and BTC trend. Historical data must be present; no filling price gaps.
- Label: future price ratio to BTC divided by initial price ratio, minus 1, for 180 or 365 days. Class 1 means positive relative return; this can occur even if both assets lose money.
- Month-end observation anchors. Chronological 75/25 date split with training labels strictly completed before first holdout anchor. Minimum sample checks. Test predictions are generated before model refit.
- Logistic baseline, histogram gradient boosting, MLP (32/16 hidden units) and fixed equal-score ensemble. Scaling occurs inside train-only pipelines. No hyperparameter search on the test period.
- ROC AUC, balanced accuracy, top-quintile hit rate and mean relative return; overlapping horizons are not a compounded or investable backtest. Scores are not calibrated probabilities.
- Once evaluation is finished, a new full-labelled-data fit produces the latest-date rank for assets with complete features. This is a model output, not proof of future outperformance.
- Upload a historic universe that includes failures and delisting outcomes. The current model omits unobserved future prices, so selection and survivorship bias can remain substantial. Same-close signal-to-return modelling is not a realistic execution simulation.
- Current fundamental snapshot is never used retrospectively for model training. Adding genuine point-in-time DeFi and token fundamentals is the next research phase.

## Data collection

```bash
python collect.py
```

Saves a timestamped top-200 snapshot in ignored local folder `market_snapshots/`. Run manually or schedule locally with cron/Task Scheduler. No scheduled jobs are created automatically. The application also allows CSV exports.

## Project structure

```text
app.py                   Streamlit research interface
data.py                  Market and chain data connectors, synthetic fixtures
screen.py                Transparent snapshot heuristic
model.py                 Price features and ML evaluation
research.py              Regime, sectors, unlocks, news, scenarios
test_research.py          Enhancement unit tests
download_history.py      Public exchange archive downloader
collect.py               Optional current snapshot collector
test_model.py            Offline validation
test_ui.py               Streamlit smoke checks
.streamlit/config.toml   Portfolio navy/blue style
requirements.txt
```

Run `python -m unittest -v test_model.py test_research.py test_ui.py` for offline tests.

## Roadmap

- Collect point-in-time top-200 membership and independently sourced protocol metrics, token-holder revenue and unlock schedules.
- Improve sector tagging with reviewed classifications and point-in-time sector membership.
- Multiple purged walk-forward folds, non-overlapping holding periods, transaction costs, benchmark top-N momentum, market-cap portfolios and BTC/ETH; account for delisted returns and portfolio liquidity.
- Walk-forward regime modelling and historical risk simulations beyond the current snapshot and deterministic stresses.
- Optional securities extension for stocks and ETFs, with separate accounting/fundamental features and appropriate benchmarks.
- Public Streamlit demo uses synthetic fixtures; users can opt in to provider requests. Do not expose private investment holdings or redistribute vendor feeds contrary to terms.

## Deploy on Streamlit Community Cloud

Repository: [StevenAmet/crypto-market-intelligence](https://github.com/StevenAmet/crypto-market-intelligence).
Choose the repository, branch `main`, and entrypoint `app.py` in https://share.streamlit.io/. No secrets or payment information required. Streamlit free hosting has resource limits; the default demo is fictional and provider calls are opt-in. Scheduled snapshot collection is local, not a background cloud job.

## Official data references

- CoinMarketCap: https://coinmarketcap.com/api/documentation/pro-api-reference/cryptocurrency
- Binance public market archive: https://github.com/binance/binance-public-data
- DefiLlama API: https://api-docs.defillama.com/
- Public RSS: https://cointelegraph.com/rss · https://www.coindesk.com/arc/outboundfeeds/rss/ · https://blog.ethereum.org/feed.xml

**Disclaimer:** Educational research only. No financial recommendation or live execution. Historical asset coverage, source identity and fee assumptions must be independently verified before investment use.
