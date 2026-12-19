# AI Crypto Market Intelligence

**Live dashboard:** https://crypto-market-intelligence-sa.streamlit.app/

**Steven Amet** | Python · Streamlit · scikit-learn · Free public research data

A live long-horizon cryptocurrency opportunity research platform. Press **Run live AI market scan**: fetch the current top 200, train/load logistic regression, gradient boosting and neural network ensembles with real historical technical and on-chain data, calculate market and supply/liquidity evidence, then retrieve source-linked DeFi and recent news evidence. No fictional assets are served by the app. No orders, accounts, API credentials or paid services.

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
- Technicals: real daily USD price history, selectable lookback, simple 50/200-day moving averages, simple 14-day RSI, annualised 30-day volatility and 90-day drawdown. Data requested on demand from Coin Metrics Community after an exact reference-code/full-name match; CoinGecko fallback uses a direct source ID or unique exact name + symbol catalog match (verify identity). Data gaps are not forward-filled. The same indicators are now trained features of the multifactor model.
- Model testing: chronological training/test timeline; matched-sample comparison of returns-only, technical-only, combined fundamental/technical AI and momentum using AUC, top-quintile hit rate and mean relative/absolute outcomes; quarter-by-quarter held-out top-quintile hit rates versus simple momentum, calculated before final refit, not compounded portfolio returns.
- More research retains sector context, scenario basket, verified unlock uploads and macro context.

## Technical analysis report card (V6)

Open **Technicals**, select a verified cryptocurrency and choose daily, weekly or monthly completed-period charts. The enhanced report uses deterministic calculations (no language model or paid service):

- Multi-timeframe trend: close versus rising/falling 20-day, 8-week and 6-month averages respectively, excluding partial periods.
- 50/100/200-day simple moving-average distances; simple 14-day RSI; standard 12/26/9 EMA MACD; 20-day Bollinger Bands (two population standard deviations); 30-day annualised volatility and 90-day drawdown. EMAs restart after missing days.
- Distinct close-based support and resistance from prior 20/60/90/180-day extremes and 3-day confirmed swing pivots (180-day window). Nearest levels must be at least 0.2% from the reference close; nearby levels are clustered within 0.75%. Pattern rules detect 20-day closing breakouts/breakdowns, possible double tops/bottoms, swing structure and tight ranges; these are not candlestick patterns.
- Fibonacci retracement references from the chronological 90-day closing extremes, including the conventional 50% midpoint.
- Historical CoinGecko daily reported 24-hour volume snapshots: recent seven observations versus the preceding seven, plus matched price direction. Gross volume cannot determine buyer/seller aggression. Exact source ID or unique full-name/symbol match; missing/stale/gapped information is not filled or inferred. Cached one hour; no automatic paid fallback.
- Technical **alignment** (strong bullish/bullish/mixed/bearish/strong bearish) from the three timeframe trend directions, three MA distances and MACD histogram. At least five observable votes; strong alignment when net signed votes / available votes exceed 0.71 in magnitude, directional at 0.29. This is correlated rule agreement, not a calibrated probability or validated buy/sell signal.
- Conditional illustrative **pullback/reclaim** or **breakout/retest** scenarios with observed entry reference, volatility-buffered invalidation level (1.5 times the daily standard deviation of past 30 returns below entry), next observed higher resistance, reward/risk and arithmetic 2:1 reference. No optimal entries, price predictions, order execution, position sizing or leverage. The target is unavailable if no higher reference exists; execution, fees, slippage and gaps can invalidate the illustrative ratio.

The V6 indicators, patterns and trade scenarios are **descriptive technical research, not a backtested strategy or additional trained ML features**. The V5 validated model, broad snapshot scan and historical testing are unchanged. Prices are aggregated reference closes, not executable bid/ask or intraday candle highs/lows. Technical analysis can generate false signals.

References: [MACD method](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/macd), [technical analysis concepts](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/what-is-technical-analysis), [Fibonacci concepts](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/fibonacci-retracement), [CoinGecko market chart API](https://docs.coingecko.com/reference/endpoint-overview).

## Multifactor AI (V5)

The new training panel contains **106 altcoins with technical history and 48 with activity history**, plus the BTC benchmark. 7,544 monthly labeled observations (3,925 with core activity features before horizon-specific filtering), covering daily records from 2017 through 18 December 2026. Data are from Coin Metrics Community; the compressed derived panel is split across versioned text files for deployment. `multifactor_provenance.json` lists each asset, metric availability, data dates, and panel coverage. The historical sample is a fixed research universe including older/distressed and newer assets, not a reconstruction of historical top-200 membership.

### Features

| Group | Inputs |
|---|---|
| Returns | Trailing 7/30/90-day log returns, BTC returns, BTC-relative returns |
| Technicals | Distance from 50/200-day moving averages, 14-day simple RSI, annualised 30-day volatility, 90-day drawdown |
| Required network fundamentals | Log growth in 30-day average active addresses and transactions versus preceding 30 days (at least 24 observations per window) |
| Optional fundamentals | 90-day circulating supply growth; log market cap per 30-day average active address versus its preceding 180-day median |

Network observations are lagged one day before the feature anchor. Technicals use completed historical daily closes and require complete price indicator windows. No forward-filling price gaps; both activity-growth inputs required for combined AI; optional inputs use train-only median imputation with missingness indicators. Active addresses are not people; transactions and valuation ratios have different meanings across chains, and circulating supply growth does not represent maximum dilution. Valuation below an asset's own historical ratio is not intrinsic undervaluation.

### Validation and live inference

- 180/365-day forward BTC-relative classification; same date split and strictly purged label windows. Feature calculations are trailing and shared between training and live inference.
- Compare returns-only, technical-only, combined AI (three independently fitted algorithms, equal-weight ensemble), and 90-day momentum on identical network-covered test observations. A separate technical-only model is trained and evaluated on the broader price-history universe.
- AUC, top-20% hit rate, mean USD/BTC-relative return and quarterly holdout hit rates. Full-data refit only after measurement.
- Example 365-day holdout from the committed panel (results may vary slightly by library version): network-covered cohort 1,129 observations, 44 assets; returns-only AUC 0.501, technical 0.579, combined 0.535, momentum 0.541. Combined hit rate 18.8% versus momentum 20.9%. Broader technical model AUC 0.576 versus 0.550 momentum; hit rate 20.4% versus 16.4%. This is evidence for more research, not a profitable strategy; the same broader technical model did not beat momentum at 180 days.
- Live: one batch-based free Coin Metrics catalog and daily-data request workflow (cached six hours), exact CM code + name matches only, common recent completed BTC date. Technical and combined scores are separate ranks and not calibrated probabilities. All other eligible listings retain the returns/liquidity/supply snapshot research screen. Optional evidence screens distinguish growing adoption, technical recovery, declining activity with price strength, and valuation ratio below own history.
- Recent public news and current DeFi/fee metrics remain **separate research evidence**, not historically trained inputs. Current network labels require actual observed activity, not missing-data speculation.
- Scope limitations: retrospective historical data may be revised, not point-in-time release vintages; biased sample and missing delisted outcomes; overlapping horizons; no fees/slippage, portfolio compounding or calibration. No proof of causal signals or future alpha.

To rebuild from source (free coverage may change; committed panel is the tested snapshot):

```bash
python collect_multifactor_v5.py ./cm-history
python build_multifactor_v5.py ./cm-history
```

## Original returns-only model (coverage fallback)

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

Market regime and sector cross sections, deterministic research-basket shocks, upload verified unlock schedules and macro/securities series. These are separate research context, not validated signals. Further research: archival point-in-time token fundamentals and catalysts, systematic walk-forward evaluation, actual transaction-cost and delisting-aware portfolio backtests.

## Data attribution and limitations

- CoinMarketCap keyless docs: https://coinmarketcap.com/api/documentation/pro-api-reference/keyless-public-api
- CoinGecko: https://docs.coingecko.com/reference/coins-markets
- Coin Metrics Community historical data and derived panel: https://github.com/coinmetrics/data — **CC BY-NC 4.0** https://creativecommons.org/licenses/by-nc/4.0/ . Used for noncommercial educational research only. Derived log returns/labels, month-end filtering, and model evaluation by Steven Amet portfolio project. Do not use the bundled panel commercially.
- DefiLlama: https://api-docs.defillama.com/
- News: links to respective public sources. No article body redistribution.
- Public APIs can rate-limit or change. No automatic upgrade or paid fallback.

## Tests

`python -m unittest -v test_model.py test_research.py test_live_scan.py test_mobile_history.py test_multifactor.py test_technical_report_v6.py test_ui.py`

Offline fixture data is used only for tests, not as app data. Actual historical models use the bundled real-derived dataset. Educational project; not financial advice or a guarantee of any investment opportunity.
