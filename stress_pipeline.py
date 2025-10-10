# === cell: Imports and Configuration ===
import sys
import json
import inspect
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from user_module import resample_candles, evaluate_trading_signals

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# Configuration
CSV_FILE = "BTCUSDT_1m.csv"
TIMEFRAMES = [3, 5, 10, 15, 30, 60, 120, 240]  # minutes
HORIZONS = [3, 6, 12, 24, 48, 96]
INDICATORS_LIST_FILE = "indicators_list.json"
RESULTS_FILE = "stress_results.csv"

print(f"[INFO] Python: {sys.version}")
print(f"[INFO] pandas: {pd.__version__}, numpy: {np.__version__}, pandas_ta: {getattr(ta, '__version__', 'unknown')}")
print(f"[INFO] Timeframes: {TIMEFRAMES}")
print(f"[INFO] Evaluation Horizons: {HORIZONS}\n")


# === cell: 1m Data Loading and Preparation ===
def load_and_prepare_1m_data(csv_path: str) -> pd.DataFrame:
    """
    Loads and prepares 1-minute BTCUSDT data.
    
    :param csv_path: Path to the CSV file.
    :return: Prepared DataFrame with datetime index.
    """
    print(f"[INFO] Loading {csv_path}...")
    df = pd.read_csv(csv_path, sep=';')
    
    print(f"[INFO] Original columns: {df.columns.tolist()}")
    print(f"[INFO] Original data size: {len(df)} rows")
    
    # Convert time from ms to datetime UTC
    df['Open time'] = pd.to_datetime(df['Open time'], unit='ms', utc=True)
    df['Close time'] = pd.to_datetime(df['Close time'], unit='ms', utc=True)
    
    # Remove NaT and duplicates
    df = df.dropna(subset=['Open time']).drop_duplicates(subset=['Open time']).sort_values('Open time')
    
    # Set index
    df = df.set_index('Open time')
    
    # Convert OHLCV to float
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 
                    'Quote asset volume', 'Number of trades', 
                    'Taker buy base asset volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna(subset=numeric_cols[:5])  # Remove rows with NaN in OHLCV
    
    print(f"[INFO] After preparation: {len(df)} rows")
    print(f"[INFO] Data range: {df.index.min()} - {df.index.max()}")
    print(f"[INFO] Index monotonicity check: {df.index.is_monotonic_increasing}")
    
    return df


# === cell: Resampling via user_module.resample_candles ===
def resample_all_timeframes(df_1m: pd.DataFrame, timeframes: List[int]) -> Dict[int, pd.DataFrame]:
    """
    Resamples 1m data to all specified timeframes.
    
    :param df_1m: 1-minute data DataFrame.
    :param timeframes: List of timeframes in minutes.
    :return: Dictionary mapping timeframe (int) to resampled DataFrame.
    """
    resampled = {}
    
    for tf_minutes in timeframes:
        tf_str = f"{tf_minutes}min"
        print(f"\n[INFO] Resampling to {tf_str}...")
        
        try:
            df_resampled = resample_candles(df_1m, tf_str)
            resampled[tf_minutes] = df_resampled
            
            print(f"[INFO] {tf_str}: {len(df_resampled)} candles")
            print(f"[INFO] Range: {df_resampled['Open time'].iloc[0]} - {df_resampled['Open time'].iloc[-1]}")
        except Exception as e:
            print(f"[ERROR] Error resampling {tf_str}: {e}")
    
    return resampled


# === cell: pandas_ta Integration and Indicator Collection ===
def collect_indicators_list() -> List[Dict[str, Any]]:
    """
    Collects list of available indicators from pandas_ta.
    
    :return: List of dictionaries containing indicator metadata.
    """
    print("\n[INFO] Collecting indicator list from pandas_ta...")
    
    indicators = []
    
    # Main indicator categories in pandas_ta
    indicator_categories = {
        'overlap': ['sma', 'ema', 'wma', 'dema', 'tema', 'vwma', 'hma'],
        'momentum': ['rsi', 'macd', 'stoch', 'cci', 'roc', 'mom', 'ao', 'ppo'],
        'volatility': ['bbands', 'atr', 'natr', 'kc', 'donchian'],
        'volume': ['obv', 'ad', 'adosc', 'cmf', 'mfi', 'pvo'],
        'trend': ['adx', 'aroon', 'psar', 'supertrend', 'vortex']
    }
    
    for category, ind_list in indicator_categories.items():
        for ind_name in ind_list:
            if hasattr(ta, ind_name):
                func = getattr(ta, ind_name)
                try:
                    sig = inspect.signature(func)
                    params = {k: str(v.default) if v.default != inspect.Parameter.empty else None 
                             for k, v in sig.parameters.items() if k not in ['close', 'high', 'low', 'open', 'volume']}
                    
                    indicators.append({
                        'name': ind_name,
                        'category': category,
                        'function': ind_name,
                        'default_params': params
                    })
                except Exception as e:
                    print(f"[WARNING] Failed to get signature for {ind_name}: {e}")
    
    print(f"[INFO] Collected {len(indicators)} indicators")
    
    # Save list
    with open(INDICATORS_LIST_FILE, 'w', encoding='utf-8') as f:
        json.dump(indicators, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Indicator list saved to {INDICATORS_LIST_FILE}")
    
    return indicators


# === cell: Unifying Signal Generation Rules by Category ===
def generate_signals_for_indicator(df: pd.DataFrame, indicator_info: Dict[str, Any], 
                                   tf_minutes: int) -> Optional[pd.DataFrame]:
    """
    Generates trading signals for a specific indicator.
    
    :param df: Input DataFrame.
    :param indicator_info: Dictionary with indicator metadata.
    :param tf_minutes: Timeframe in minutes.
    :return: DataFrame with columns: Open time, buy_signal, sell_signal (shifted +1 bar) or None.
    """
    ind_name = indicator_info['name']
    category = indicator_info['category']
    
    try:
        # Prepare DataFrame with datetime index for pandas_ta
        df_calc = df.copy()
        if 'Open time' in df_calc.columns:
            df_calc = df_calc.set_index('Open time')
        
        # Calculate indicator
        if ind_name == 'sma':
            result = ta.sma(df_calc['Close'], length=14)
            fast = ta.sma(df_calc['Close'], length=7)
            slow = ta.sma(df_calc['Close'], length=21)
            buy_signal = (fast > slow) & (fast.shift(1) <= slow.shift(1))
            sell_signal = (fast < slow) & (fast.shift(1) >= slow.shift(1))
            
        elif ind_name == 'ema':
            fast = ta.ema(df_calc['Close'], length=12)
            slow = ta.ema(df_calc['Close'], length=26)
            buy_signal = (fast > slow) & (fast.shift(1) <= slow.shift(1))
            sell_signal = (fast < slow) & (fast.shift(1) >= slow.shift(1))
            
        elif ind_name == 'rsi':
            rsi = ta.rsi(df_calc['Close'], length=14)
            buy_signal = (rsi < 30) & (rsi.shift(1) >= 30)
            sell_signal = (rsi > 70) & (rsi.shift(1) <= 70)
            
        elif ind_name == 'macd':
            macd_result = ta.macd(df_calc['Close'])
            if macd_result is not None and not macd_result.empty:
                macd_line = macd_result.iloc[:, 0]
                signal_line = macd_result.iloc[:, 1]
                buy_signal = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
                sell_signal = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))
            else:
                return None
                
        elif ind_name == 'stoch':
            stoch_result = ta.stoch(df_calc['High'], df_calc['Low'], df_calc['Close'])
            if stoch_result is not None and not stoch_result.empty:
                k_line = stoch_result.iloc[:, 0]
                buy_signal = (k_line < 20) & (k_line.shift(1) >= 20)
                sell_signal = (k_line > 80) & (k_line.shift(1) <= 80)
            else:
                return None
                
        elif ind_name == 'cci':
            cci = ta.cci(df_calc['High'], df_calc['Low'], df_calc['Close'], length=20)
            buy_signal = (cci < -100) & (cci.shift(1) >= -100)
            sell_signal = (cci > 100) & (cci.shift(1) <= 100)
            
        elif ind_name == 'bbands':
            bb = ta.bbands(df_calc['Close'], length=20, std=2)
            if bb is not None and not bb.empty:
                lower = bb.iloc[:, 0]
                mid = bb.iloc[:, 1]
                upper = bb.iloc[:, 2]
                buy_signal = (df_calc['Close'] < lower) & (df_calc['Close'].shift(1) >= lower.shift(1))
                sell_signal = (df_calc['Close'] > upper) & (df_calc['Close'].shift(1) <= upper.shift(1))
            else:
                return None
                
        elif ind_name == 'mfi':
            mfi = ta.mfi(df_calc['High'], df_calc['Low'], df_calc['Close'], df_calc['Volume'], length=14)
            buy_signal = (mfi < 20) & (mfi.shift(1) >= 20)
            sell_signal = (mfi > 80) & (mfi.shift(1) <= 80)
            
        elif ind_name == 'adx':
            adx_result = ta.adx(df_calc['High'], df_calc['Low'], df_calc['Close'], length=14)
            if adx_result is not None and not adx_result.empty:
                adx_val = adx_result.iloc[:, 0]
                dmp = adx_result.iloc[:, 1] if adx_result.shape[1] > 1 else None
                dmn = adx_result.iloc[:, 2] if adx_result.shape[1] > 2 else None
                if dmp is not None and dmn is not None:
                    buy_signal = (adx_val > 25) & (dmp > dmn) & (dmp.shift(1) <= dmn.shift(1))
                    sell_signal = (adx_val > 25) & (dmn > dmp) & (dmn.shift(1) <= dmp.shift(1))
                else:
                    return None
            else:
                return None
        
        else:
            # For other indicators - simple rule: cross with own SMA
            func = getattr(ta, ind_name)
            result = func(df_calc['Close'])
            
            if result is None or (isinstance(result, pd.DataFrame) and result.empty):
                return None
            
            if isinstance(result, pd.DataFrame):
                indicator_line = result.iloc[:, 0]
            else:
                indicator_line = result
            
            indicator_sma = indicator_line.rolling(window=5).mean()
            buy_signal = (indicator_line > indicator_sma) & (indicator_line.shift(1) <= indicator_sma.shift(1))
            sell_signal = (indicator_line < indicator_sma) & (indicator_line.shift(1) >= indicator_sma.shift(1))
        
        # Create Signals DataFrame
        signals_df = pd.DataFrame({
            'Open time': df_calc.index,
            'buy_signal': buy_signal.fillna(False),
            'sell_signal': sell_signal.fillna(False)
        }).reset_index(drop=True)
        
        # Remove conflicting signals (Priority to BUY)
        conflict_mask = signals_df['buy_signal'] & signals_df['sell_signal']
        if conflict_mask.any():
            signals_df.loc[conflict_mask, 'sell_signal'] = False
        
        # Filter only active signals
        active_signals = signals_df[signals_df['buy_signal'] | signals_df['sell_signal']].copy()
        
        if active_signals.empty:
            return None
        
        # === Anti-lookahead: shift +1 bar ===
        tf_delta = pd.Timedelta(minutes=tf_minutes)
        active_signals['Open time'] = active_signals['Open time'] + tf_delta
        
        # Remove signals that went beyond available data
        max_time = df_calc.index.max()
        active_signals = active_signals[active_signals['Open time'] <= max_time]
        
        if active_signals.empty:
            return None
        
        return active_signals
        
    except Exception as e:
        print(f"[ERROR] Signal generation error for {ind_name}: {e}")
        return None


# === cell: Stress Test via evaluate_trading_signals ===
def run_stress_test(df_1m: pd.DataFrame, signals_df: pd.DataFrame, 
                    tf_minutes: int, indicator_info: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """
    Runs stress test for generated signals.
    
    :param df_1m: 1-minute data.
    :param signals_df: DataFrame with signals.
    :param tf_minutes: Timeframe in minutes.
    :param indicator_info: Indicator metadata.
    :return: Summary DataFrame with metrics or None.
    """
    ind_name = indicator_info['name']
    tf_str = f"{tf_minutes}min"
    
    try:
        # Call evaluate_trading_signals
        result = evaluate_trading_signals(
            df_btc_1m=df_1m,
            signals_btc_10min=signals_df,
            signal_timeframe_str=tf_str,
            horizons_to_evaluate=HORIZONS,
            return_metrics=False
        )
        
        if result is not None:
            # Add context
            result = result.reset_index()  # horizon was index, make it a column
            result['timeframe'] = tf_minutes
            result['indicator'] = ind_name
            result['params_json'] = json.dumps(indicator_info.get('default_params', {}))
            
        return result
        
    except Exception as e:
        print(f"[ERROR] Stress test error for {ind_name} on {tf_str}: {e}")
        return None


# === cell: Main Loop over All TFs x All Indicators, Metric Aggregation ===
def main():
    """Main pipeline function."""
    
    # 1. Load 1m Data
    df_1m = load_and_prepare_1m_data(CSV_FILE)
    
    # 2. Resampling
    resampled_dfs = resample_all_timeframes(df_1m, TIMEFRAMES)
    
    # 3. Collect Indicator List
    indicators = collect_indicators_list()
    
    # 4. Prepare Results
    results_list = []
    total_combinations = len(TIMEFRAMES) * len(indicators)
    processed = 0
    skipped = 0
    
    print(f"\n{'='*80}")
    print(f"[INFO] Starting Stress Test: {len(TIMEFRAMES)} TFs x {len(indicators)} Indicators = {total_combinations} Combinations")
    print(f"{'='*80}\n")
    
    # 5. Loop over Timeframes and Indicators
    for tf_minutes in TIMEFRAMES:
        if tf_minutes not in resampled_dfs:
            print(f"[WARNING] Skipping TF {tf_minutes}min: no resampled data")
            continue
        
        df_resampled = resampled_dfs[tf_minutes]
        
        print(f"\n{'='*80}")
        print(f"[INFO] Processing Timeframe: {tf_minutes}min ({len(df_resampled)} candles)")
        print(f"{'='*80}")
        
        for idx, indicator_info in enumerate(indicators, 1):
            ind_name = indicator_info['name']
            
            print(f"\n[{processed+1}/{total_combinations}] TF={tf_minutes}min, Indicator={ind_name} ({idx}/{len(indicators)})")
            
            try:
                # Generate Signals
                signals_df = generate_signals_for_indicator(df_resampled, indicator_info, tf_minutes)
                
                if signals_df is None or signals_df.empty:
                    print(f"  -> No signals, skipping")
                    skipped += 1
                    processed += 1
                    continue
                
                print(f"  -> Signals: {len(signals_df)} (BUY: {signals_df['buy_signal'].sum()}, SELL: {signals_df['sell_signal'].sum()})")
                
                # Stress Test
                summary_df = run_stress_test(df_1m, signals_df, tf_minutes, indicator_info)
                
                if summary_df is not None and not summary_df.empty:
                    results_list.append(summary_df)
                    print(f"  [OK] Stress test complete: {len(summary_df)} horizons")
                    
                    # Incremental Save
                    file_exists = Path(RESULTS_FILE).exists()
                    summary_df.to_csv(RESULTS_FILE, mode='a', header=not file_exists, index=False, encoding='utf-8')
                    print(f"  [OK] Results added to {RESULTS_FILE}")
                else:
                    print(f"  -> Stress test returned no results")
                    skipped += 1
                
            except Exception as e:
                print(f"  [ERROR] Error: {e}")
                skipped += 1
            
            processed += 1
    
    # 6. Save Final Statistics
    print(f"\n{'='*80}")
    print(f"[INFO] Processing Complete")
    print(f"[INFO] Total Processed: {processed}/{total_combinations}")
    print(f"[INFO] Skipped: {skipped}")
    print(f"{'='*80}\n")
    
    # Show top stats
    if results_list and Path(RESULTS_FILE).exists():
        print(f"[INFO] Results saved to {RESULTS_FILE}")
        
        # Read all results
        final_results = pd.read_csv(RESULTS_FILE)
        print(f"[INFO] Total records: {len(final_results)}")
        
        # Show Top 10 by mean_plus
        if 'mean_plus' in final_results.columns:
            print(f"\n{'='*80}")
            print("[INFO] TOP-10 Combinations by mean_plus:")
            print(f"{'='*80}")
            top10 = final_results.nlargest(10, 'mean_plus')[['timeframe', 'indicator', 'horizon', 'mean_plus', 'signal_count']]
            print(top10.to_string(index=False))
    else:
        print("[WARNING] No results to save!")
    
    print("\n[INFO] Pipeline Finished!")


# === cell: Entry Point ===
if __name__ == "__main__":
    main()