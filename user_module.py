import pandas as pd
from typing import Dict, List, Optional, Tuple, Union


def resample_candles(df: pd.DataFrame, timeframe: str = '5min') -> pd.DataFrame:
    """
    Performs resampling of candlestick data to the specified timeframe.

    :param df: DataFrame with datetime index and columns: 'Open', 'High', 'Low', 'Close', 'Volume', 'Quote asset volume', 'Number of trades', 'Taker buy base asset volume'.
    :param timeframe: Target timeframe (e.g., '5min', '1H').
    :return: DataFrame with aggregated columns and 'Open time'/'Close time' fields.
    """
    # Check required columns
    required = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'Quote asset volume', 'Number of trades',
        'Taker buy base asset volume'
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Index must be datetime
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        raise ValueError("Index must be datetime64")

    # Filter anomalous dates (before 2010 and > +365 days from now)
    start_bound = pd.Timestamp('2010-01-01', tz='UTC')
    end_bound = pd.Timestamp.now(tz='UTC') + pd.Timedelta(days=365)
    bad_mask = df.index.isna() | (df.index < start_bound) | (df.index > end_bound)
    if bad_mask.any():
        df = df[~bad_mask].copy()
    if df.empty:
        raise ValueError("DataFrame is empty after date filtering")

    # Aggregation rules
    agg = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
        'Quote asset volume': 'sum',
        'Number of trades': 'sum',
        'Taker buy base asset volume': 'sum'
    }

    # Resample and drop NaN
    res = df.resample(timeframe).agg(agg).dropna()

    # Add period end
    delta = pd.Timedelta(timeframe) - pd.Timedelta(milliseconds=1)
    res['Close time'] = res.index + delta

    # Reset index and rename
    res = res.reset_index().rename(columns={'index': 'Open time'})
    return res


def resample_all_dataframes(
    dataframes: Dict[str, dict],
    timeframe: str = '5min'
) -> Dict[str, pd.DataFrame]:
    """
    Batch resamples a set of DataFrames from process_file() results.

    :param dataframes: Dictionary of results with coin names as keys.
    :param timeframe: Timeframe for resampling (e.g., '5min').
    :return: Dictionary of new DataFrames, key format: "<coin>_<timeframe>".
    """
    new_dfs: Dict[str, pd.DataFrame] = {}
    for coin, res in dataframes.items():
        df = res.get('df')
        if df is None or df.empty:
            print(f"Skipped {coin}: no data")
            continue
        if not pd.api.types.is_datetime64_any_dtype(df.index):
            print(f"Skipped {coin}: index is not datetime")
            continue

        try:
            rs = resample_candles(df, timeframe)
            key = coin.replace('_1m', f'_{timeframe}') if '_1m' in coin else f"{coin}_{timeframe}"
            new_dfs[key] = rs
            print(f"{key}: {len(rs)} candles, from {rs['Open time'].iat[0]} to {rs['Open time'].iat[-1]}")
        except Exception as e:
            print(f"Error resampling {coin}->{timeframe}: {e}")
    return new_dfs


def evaluate_trading_signals(
    df_btc_1m: pd.DataFrame, 
    signals_btc_10min: pd.DataFrame, 
    signal_timeframe_str: str = '10min', 
    horizons_to_evaluate: Optional[List[int]] = None, 
    return_metrics: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame], None]:
    """
    Evaluates trading signals on historical data by calculating performance metrics.
    
    Analyzes BUY/SELL signals over specified time horizons, calculating max drawdown,
    favorable movement (MFE), and minimum take-profit before drawdown for each signal.

    :param df_btc_1m: Dataset with 1-minute BTCUSDT candles. Must contain 'Open time', 'Open', 'High', 'Low', 'Close'.
    :param signals_btc_10min: Dataset with signals (default 10min). Must contain 'Open time', 'buy_signal', 'sell_signal'.
    :param signal_timeframe_str: Timeframe of the signal dataset (e.g., '10min', '1h').
    :param horizons_to_evaluate: List of horizons in bars of signal_timeframe_str. Default: [3, 6, 12, 24, 48, 96].
    :param return_metrics: If True, returns both summary and detailed metrics DataFrame.
    :return: DataFrame with summary metrics per horizon, or (summary, detailed) tuple, or None.
    """
    # Set default horizons if not provided
    if horizons_to_evaluate is None:
        horizons_to_evaluate = [3, 6, 12, 24, 48, 96]

    # Copy input datasets
    base_df_1m = df_btc_1m.copy()
    signals_df = signals_btc_10min.copy()

    # --- Validate and prepare base_df_1m ---
    if isinstance(base_df_1m.index, pd.DatetimeIndex):
        # Reset datetime index to 'Open time' column
        base_df_1m = base_df_1m.reset_index(names=['Open time'])
    elif 'Open time' not in base_df_1m.columns:
        raise ValueError("base_df_1m must have 'Open time' column or datetime index.")

    # Convert 'Open time' to datetime and check for NaT
    base_df_1m['Open time'] = pd.to_datetime(base_df_1m['Open time'], errors='coerce')
    if base_df_1m['Open time'].isna().any():
        print("[WARNING] Found invalid dates (NaT) in 'Open time' base_df_1m. Removing rows with NaT.")
        base_df_1m = base_df_1m.dropna(subset=['Open time']).reset_index(drop=True)

    # --- Validate and prepare signals_df ---
    if 'Open time' not in signals_df.columns:
        raise ValueError("signals_df must have 'Open time' column.")

    # Convert 'Open time' to datetime
    signals_df['Open time'] = pd.to_datetime(signals_df['Open time'], errors='coerce')
    if signals_df['Open time'].isna().any():
        print("[WARNING] Found invalid dates (NaT) in 'Open time' signals_df. Removing rows with NaT.")
        signals_df = signals_df.dropna(subset=['Open time']).reset_index(drop=True)

    # Print date ranges
    print(f"[INFO] base_df_1m date range: {base_df_1m['Open time'].min()} to {base_df_1m['Open time'].max()}")
    print(f"[INFO] signals_df date range: {signals_df['Open time'].min()} to {signals_df['Open time'].max()}")

    # Check for simultaneous BUY and SELL signals
    conflicting_signals = signals_df[(signals_df['buy_signal'] == True) & (signals_df['sell_signal'] == True)]
    if not conflicting_signals.empty:
        print(f"[WARNING] Found {len(conflicting_signals)} rows with simultaneous BUY and SELL signals. Prioritizing BUY.")

    # Create signal column (1 for BUY, -1 for SELL, 0 for None)
    signals_df["signal"] = 0

    # Set BUY signals
    signals_df.loc[signals_df['buy_signal'] == True, "signal"] = 1

    # Set SELL signals (only where no BUY signal exists)
    signals_df.loc[(signals_df['sell_signal'] == True) & (signals_df['buy_signal'] != True), "signal"] = -1

    # Print signal counts
    print(f"[INFO] Total rows in signals_df: {len(signals_df)}")
    print(f"[INFO] BUY signals count: {signals_df['buy_signal'].sum()}")
    print(f"[INFO] SELL signals count: {signals_df['sell_signal'].sum()}")
    print(f"[INFO] Active signals count (signal != 0): {len(signals_df[signals_df['signal'] != 0])}")

    # Filter only active signals
    active_signals = signals_df[signals_df["signal"] != 0].copy()
    if active_signals.empty:
        print("[INFO] No active signals to evaluate.")
        return None

    # Sort both DataFrames by time
    base_df_1m = base_df_1m.sort_values('Open time').reset_index(drop=True)
    active_signals = active_signals.sort_values('Open time').reset_index(drop=True)

    # Calculate scaling factor for horizons
    base_timeframe_seconds = 60  # 1 minute in seconds
    try:
        signal_timeframe_delta = pd.to_timedelta(signal_timeframe_str)
        signal_timeframe_seconds = signal_timeframe_delta.total_seconds()
        if signal_timeframe_seconds <= 0 or signal_timeframe_seconds < base_timeframe_seconds:
            print(f"[WARNING] signal_timeframe_str ({signal_timeframe_str}) invalid or less than base_timeframe ({base_timeframe_seconds}s). Using scale_factor = 1.")
            scale_factor = 1
        else:
            scale_factor = int(signal_timeframe_seconds / base_timeframe_seconds)
    except Exception as e:
        print(f"[ERROR] Failed to calculate scale factor for timeframe '{signal_timeframe_str}'. Using scale_factor = 1. Error: {e}")
        scale_factor = 1

    results = []  # List to store metrics for each signal
    open_col = "Open"  # Entry price
    high_col = "High"  # Max price
    low_col = "Low"    # Min price

    # Process each active signal individually
    for idx, signal_row in active_signals.iterrows():
        signal_time = signal_row['Open time']
        direction = signal_row['signal']  # 1 for BUY, -1 for SELL

        # Find matching bar index in 1m data
        matching_rows = base_df_1m[base_df_1m['Open time'] == signal_time]
        if matching_rows.empty:
            # Skip if exact signal time not found in 1m data
            continue

        # Get index of the first matching row
        base_idx = matching_rows.index[0]

        # Use signal bar open price as entry price
        entry_price = base_df_1m.loc[base_idx, open_col]

        # Evaluate each horizon
        for h_target in horizons_to_evaluate:
            # Convert horizon to 1m bars
            h_base = h_target * scale_factor

            # Check if enough data exists for this horizon
            if base_idx + h_base > len(base_df_1m):
                continue

            # Create evaluation window slice
            evaluation_window = base_df_1m.iloc[base_idx : base_idx + h_base]
            if evaluation_window.empty:
                continue

            # Get max and min price in window
            max_price_window = evaluation_window[high_col].max()
            min_price_window = evaluation_window[low_col].min()

            # Calculate Max Plus (MFE)
            # BUY: (max_price - entry) / entry
            # SELL: (entry - min_price) / entry
            potential_max_plus = (max_price_window - entry_price) / entry_price if direction == 1 else (entry_price - min_price_window) / entry_price
            max_plus_per_signal = max(0, potential_max_plus) * 100  # Always non-negative

            # Calculate Max Drawdown (MAE)
            # BUY: (min_price - entry) / entry
            # SELL: (entry - max_price) / entry
            potential_max_drawdown = (min_price_window - entry_price) / entry_price if direction == 1 else (entry_price - max_price_window) / entry_price
            max_drawdown_per_signal = min(0, potential_max_drawdown) * 100  # Always non-positive

            # --- Calculate minimum take-profit before drawdown ---
            highs = evaluation_window[high_col].values
            lows = evaluation_window[low_col].values
            n_bars = len(highs)

            mfe_up_to_drawdown = 0.0
            if direction == 1:  # BUY
                # Avoid same-bar effect: check drawdown relative to previous peak
                peak = entry_price
                prev_peak = peak
                mfe_running = 0.0
                drawdown_started = False
                # Start from the first candle after entry
                for j in range(1, n_bars):
                    # 1) Check drawdown relative to previous peak BEFORE updating peak with current candle
                    if lows[j] < prev_peak:
                        mfe_up_to_drawdown = mfe_running
                        drawdown_started = True
                        break
                    # 2) Update peak with current high
                    if highs[j] > peak:
                        peak = highs[j]
                        mfe_running = max(mfe_running, (peak - entry_price) / entry_price)
                        # Updated peak becomes support for next candle
                        prev_peak = peak
                if not drawdown_started:
                    # Drawdown not triggered in window - take accumulated MFE
                    mfe_up_to_drawdown = mfe_running

            else:  # SELL
                # Similar logic for SELL
                trough = entry_price
                prev_trough = trough
                mfe_running = 0.0
                drawdown_started = False
                for j in range(1, n_bars):
                    if highs[j] > prev_trough:
                        mfe_up_to_drawdown = mfe_running
                        drawdown_started = True
                        break
                    if lows[j] < trough:
                        trough = lows[j]
                        mfe_running = max(mfe_running, (entry_price - trough) / entry_price)
                        prev_trough = trough
                if not drawdown_started:
                    mfe_up_to_drawdown = mfe_running

            # Convert to percentage
            min_take_percent = max(0.0, mfe_up_to_drawdown) * 100

            # Append results
            results.append({
                "time": signal_time,
                "signal": direction,
                "horizon": h_target,
                "max_drawdown_per_signal": max_drawdown_per_signal,
                "max_plus_per_signal": max_plus_per_signal,
                "min_take_before_drawdown": min_take_percent
            })

    # Convert list to DataFrame
    if results:
        metrics_df = pd.DataFrame(results)

        # Map signal to string for readability
        metrics_df['signal'] = metrics_df['signal'].map({1: 'BUY', -1: 'SELL'})

        # Print summary
        print("\nSummary Metrics (evaluated on 1m data, entry at Open):")
        summary_df = metrics_df.groupby("horizon").agg(
            mean_drawdown=("max_drawdown_per_signal", "mean"),
            worst_drawdown=("max_drawdown_per_signal", "min"),
            mean_plus=("max_plus_per_signal", "mean"),
            best_plus=("max_plus_per_signal", "max"),
            mean_min_take=("min_take_before_drawdown", "mean"),
            max_min_take=("min_take_before_drawdown", "max"),
            signal_count=("signal", "count")
        )

        # Calculate Take Profit levels (by MFE) for probabilities
        grouped_mfe = metrics_df.groupby("horizon")["max_plus_per_signal"]
        summary_df['tp_50pct'] = grouped_mfe.quantile(0.5)   # >= 50% probability
        summary_df['tp_80pct'] = grouped_mfe.quantile(0.2)   # >= 80% probability
        summary_df['tp_90pct'] = grouped_mfe.quantile(0.1)   # >= 90% probability
        summary_df['tp_100pct'] = grouped_mfe.quantile(0.0)  # >= 100% probability (min)

        # Reorder columns
        ordered_cols = [
            'mean_drawdown', 'worst_drawdown',
            'mean_plus', 'best_plus',
            'tp_50pct', 'tp_80pct', 'tp_90pct', 'tp_100pct',
            'mean_min_take', 'max_min_take',
            'signal_count'
        ]
        summary_df = summary_df[ordered_cols]

        # Sort by mean plus descending
        print(summary_df.sort_values("mean_plus", ascending=False).to_string())

        if return_metrics:
            return summary_df, metrics_df
        return summary_df
    else:
        print("[INFO] No data for evaluation results after processing signals.")
        return None