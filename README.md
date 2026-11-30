# 📊 Stress Test Indicator

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Pandas TA](https://img.shields.io/badge/Analysis-Pandas__TA-orange)](https://github.com/twopirllc/pandas-ta)
[![Precision](https://img.shields.io/badge/Precision-1--Minute%20Granularity-red)]()

> **"A Backtester tells you 'What would have happened'. This Scanner tells you 'What is likely to happen'."**


---

## 📜 The Manifesto: Why This Tool Exists

As a Quant Developer, I faced a recurring problem. I would design an indicator, put it into a backtester, and get a beautiful equity curve. But when I deployed it to live trading, it failed.

**Why?**
Because standard backtesters are **result-oriented**. They simulate a fixed strategy (e.g., "Buy at X, Sell at Y"). They mask the *inherent quality* of the signal behind money management rules.

I realized I didn't need a Strategy Tester. I needed a **Signal Auditor**.
I needed to know: *"When this arrow appears, does the price physically move in my favor? Or is it just noise?"*

This tool was built to **aggregate statistics** across thousands of signals to reveal the **raw probability distribution** of future price movements. It allows you to evaluate an indicator's "Edge" in its purest form, before you even think about risk management.

---

## 🛡️ The Methodology: Stress Testing

**Stress Test Indicator** performs a deep-dive forensic analysis on every signal.

1.  **Signal Generation:** It calculates indicators on your chosen timeframe (e.g., 1H, 4H).
2.  **Micro-Granularity Drill-Down:** It locates that exact moment in the **1-minute data**.
3.  **The "Future Cone":** It looks forward 3, 6, 12... 96 bars and records *everything* that happened:
    *   How far did it go up? (MFE)
    *   How deep did it crash? (MAE)
    *   Did it offer a chance to take profit before the crash?

This approach allows for **Indicator Engineering**. You stop guessing parameters. You run the scan, look at the data, and see: *"Aha, RSI(14) has a 48% win rate, but RSI(9) has 62%."*

![Analysis Dashboard](screen.png)
*Figure 1: The Dashboard. Visualizing the statistical probability of success across different time horizons.*

---

## 📊 The Data Dictionary: Understanding the Output

The `stress_results.csv` file is the heart of this project. It contains the aggregated DNA of every strategy tested. Here is the complete guide to every column:

| Column | Description & Usage |
|:---|:---|
| **timeframe** | The timeframe where the signal was generated (e.g., `15min`, `1h`). <br> *Usage: Compare if a strategy works better on Scalping (5m) or Swing (4h) frames.* |
| **indicator** | The specific technical indicator algorithm used (e.g., `rsi`, `macd`, `bbands`). |
| **params_json** | **The Configuration DNA.** The exact parameters used (e.g., `{"length": 14, "scalar": 100}`). <br> *Usage: Crucial for optimization. Allows you to pinpoint exactly WHICH settings created the edge.* |
| **horizon** | The forecast window in bars (e.g., `12`). <br> *Usage: Tells you how long the "predictive power" of the signal lasts.* |
| **signal_count** | The sample size. Total valid signals found in history. <br> *Usage: Confidence level. 10 signals = Luck. 1000 signals = Statistically Significant Edge.* |
| **mean_plus** | **Mean Favorable Excursion (MFE).** The average % profit potential of the signal. <br> *Usage: Your baseline expectation. If this is < 0.2%, spread/fees will eat your profit.* |
| **best_plus** | The single best trade return recorded in the sample. <br> *Usage: Shows the "Black Swan" upside potential (the Jackpot trade).* |
| **mean_drawdown** | **Mean Adverse Excursion (MAE).** The average % the price goes against you. <br> *Usage: The "Pain Threshold". You must be mentally prepared to see this loss on screen.* |
| **worst_drawdown** | **The Stress Test.** The absolute worst price drop immediately after entry. <br> *Usage: Stop Loss Sizing. If your SL is tighter than this, you would have been liquidated.* |
| **tp_50pct** | The profit level reached in ≥ **50%** of cases. <br> *Usage: A high-probability, conservative Take Profit target (Coin flip).* |
| **tp_80pct** | The profit level reached in ≥ **80%** of cases. <br> *Usage: The "Bread and Butter" target. Ideal for automated scalping bots.* |
| **tp_90pct** | The profit level reached in ≥ **90%** of cases. <br> *Usage: Sniper entry. Very small profit, but extremely high hit rate.* |
| **tp_100pct** | The profit level reached in **100%** of cases (Minimum MFE). <br> *Usage: The guaranteed move. Often 0 or negative if some trades go straight down.* |
| **mean_min_take**| The average profit available **before** the drawdown started. <br> *Usage: Timing optimization. Tells you if you should take profit quickly or hold.* |
| **max_min_take** | The maximum profit available **before** the drawdown started. <br> *Usage: Identifies "Perfect Entry" scenarios where price never looked back.* |

---

## 🛠️ Installation & Usage

### 1. Setup Environment
```bash
git clone https://github.com/nssanta/Stress-Test-Indicator.git
cd Stress-Test-Indicator
pip install -r requirements.txt
```

### 2. Run the Scanner
Place your `BTCUSDT_1m.csv` file in the root folder (not tracked in git). Expected format: semicolon-delimited (`;`) Binance 1m klines CSV with columns `Open time;Open;High;Low;Close;Volume;Close time;Quote asset volume;Number of trades;Taker buy base asset volume;Taker buy quote asset volume;Ignore`.
```bash
python stress_pipeline.py
```
*The engine resamples 1m data to target TFs, calculates all indicators, and runs the stress matrix.*

### 3. Analyze the "Golden Combinations"
```bash
python analyze_results.py
```
*Outputs the top performing strategies based on Risk/Reward ratios.*

---

## ⚠️ Disclaimer
*This software is a research tool for quantitative analysis. It provides statistical probabilities, not financial guarantees. Past performance is not indicative of future results.*
