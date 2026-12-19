# AI Crypto Market Intelligence

**Steven Amet** | Python · Streamlit · scikit-learn · Free public research data

A live long-horizon cryptocurrency opportunity research platform. Press **Run live AI market scan**: fetch the current top 200, train/load three real-history classifiers and calculate current market, supply/liquidity and technical evidence, then retrieve source-linked DeFi and recent news evidence. No fictional assets are served by the app. No orders, accounts, API credentials or paid services.

## Deploy and run

Streamlit Community Cloud: repository `StevenAmet/crypto-market-intelligence`, branch `main`, entrypoint `app.py`. Locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

CoinMarketCap's documented keyless listings endpoint is primary. Public endpoints share rate pools; quotes are cached 10 minutes, one bounded 429 backoff, then a clearly labelled independent CoinGecko market universe if CMC remains unavailable. CoinGecko has no matching 90-day return field, so uses the 7/30-day model. If both feeds fail, show failure (or clearly dated prior successful session output), never synthetic data. Missing incomplete or stale quotes remain unranked. Stable/wrapped/pegged exclusion is heuristic and weaker with missing sector tags.

## Mobile-friendly research views

After the scan, choose Market overview, Fundamentals, Technicals, Model testing or More research. Main charts are horizontal with short labels; price and quarterly trend charts have full width.

- Market overview: Bitcoin daily-price trend, current breadth, top eight research leads, compact search and downloadable full table.
- Fundamentals: market cap, FDV, turnover and token supply; selected asset's direct-ID DefiLlama protocol/chain data; on-demand Coin Metrics network active addresses, transactions and available network fees (30-day averages versus previous 30 days, minimum 24 of 30 observations). Missing data remain unknown. Headlines are presented with source links. Compare up to three assets.
- Technicals: real daily USD price history, selectable lookback, simple 50/200-day moving averages, simple 14-day RSI, annualised 30-day volatility and 90-day drawdown. Data requested on demand from Coin Metrics Community after an exact reference-code/full-name match; CoinGecko fallback uses a direct source ID or unique exact name + symbol catalog match (verify identity). Data gaps are not forward-filled. These indicators supplement the existing price-return ML model; they are not yet trained features.
- Model testing: chronological training/test timeline; compact comparison of AUC, top-quintile hit rate and mean relative/absolute outcomes; quarter-by-quarter held-out top-quintile hit rates versus simple momentum, calculated before final refit, not compounded portfolio returns.
- More research retains sector context, scenario basket, verified unlock uploads and macro context.

## Real historical machine learning

Bundled noncommercial derived training panel is built from Coin Metrics Community daily **PriceUSD** data for 51 predefined historical assets including Bitcoin (2017–2026). Includes older and distressed assets, not merely today's top 200. Exact sample and raw coverage in `training_provenance.json`. Training features and label definitions in `live_model.py`; recreate with `build_training.py` from individually verified provider JSON files. The panel stores derived log returns and forward outcome rows; no raw vendor prices or API credentials.

- 180/365-day forward BTC-relative price return classification; relative outperformance may still mean an absolute loss.
- 7/30/90-day log momentum, BTC returns, and relative returns from trailing daily closes; 7/30-day variant for sources missing 90 days. Current quotes intraday vs historic daily close.
- Standardised logistic regression; histogram gradient boosted classifier; CPU-only MLP (32/16 hidden units). Equal-weight ensemble. Chronological date-based 75/25 split, purge training samples whose label would overlap the first held-out date; refit only after holdout diagnostics.
- Five comparable results including 90d (or 30d) simple relative momentum baseline. Holdout ROC AUC, balanced accuracy, top-quintile hit rate and mean relative/absolute returns.
- In the initial real-history test, the ensemble underperformed the momentum comparator on AUC and hit rate. The default rank is therefore evidence-first, not a purported AI alpha model. Classifier results are uncalibrated scores, not probabilities.
- Historical sample is limited and can suffer survivorship/delisting, quote-source, selection and missing-outcome bias. Overlapping holding windows are not a compounded, tradeable backtest. Price returns exclude fees, slippage and costs. No point-in-time historical fundamental/news features are retroactively invented.

## Scoring and evidence

Evidence-first ranking (0–100 percentiles): 50% 30/90-day relative momentum (7/30 fallback), 25% 24h reported turnover vs market cap, 25% market cap/FDV circulating valuation proxy. **Experimental AI composite:** 50% ML percentile, 20% technical percentile, 30% combined turnover/float percentile. Choose any ranking to compare. Require complete inputs, eligibility and non-BTC asset. Missing evidence is unknown, not zero. No claim that these weights are optimised or forecasts.

Each asset displays model outputs and reasons, live returns, market cap, volume, supply proxy, exact-provider-ID DefiLlama protocol/chain TVL, available fees and revenue, links and topic-tagged news. Protocol fees/revenue/TVL do not necessarily accrue to token holders.

Public RSS sources: Cointelegraph, CoinDesk, Ethereum Foundation, Decrypt, The Block, CryptoSlate, Bitcoin Magazine. In addition, a best-effort public Google News RSS title/link search for five leading research names runs automatically, with an optional 30-day search for any selected asset. All results are filtered to a 30-day date window; source feeds may only include the latest subset, search can be unavailable or noisy, and exact-name/alias matches are not verified asset relevance. No article-body scraping, AI hallucinated summaries, sentiment claims or numerical news weight without a historical validation dataset. Read original sources for context.

Market regime and sector cross sections, deterministic research-basket shocks, upload verified unlock schedules and macro/securities series. These are separate research context, not validated signals. Further research: point-in-time token fundamentals and catalysts, richer price technicals, systematic walk-forward evaluation, actual transaction-cost and delisting-aware portfolio backtests.

## Data attribution and limitations

- CoinMarketCap keyless docs: https://coinmarketcap.com/api/documentation/pro-api-reference/keyless-public-api
- CoinGecko: https://docs.coingecko.com/reference/coins-markets
- Coin Metrics Community historical data and derived panel: https://github.com/coinmetrics/data — **CC BY-NC 4.0** https://creativecommons.org/licenses/by-nc/4.0/ . Used for noncommercial educational research only. Derived log returns/labels, month-end filtering, and model evaluation by Steven Amet portfolio project. Do not use the bundled panel commercially.
- DefiLlama: https://api-docs.defillama.com/
- News: links to respective public sources. No article body redistribution.
- Public APIs can rate-limit or change. No automatic upgrade or paid fallback.

## Tests

`python -m unittest -v test_model.py test_research.py test_live_scan.py test_mobile_history.py test_ui.py`

Offline fixture data is used only for tests, not as app data. Actual historical models use the bundled real-derived dataset. Educational project; not financial advice or a guarantee of any investment opportunity.
