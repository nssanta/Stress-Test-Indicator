import pandas as pd


def main():
    """
    Analyzes the results of the stress test from 'stress_results.csv' and prints top performing combinations.
    """
    try:
        df = pd.read_csv('stress_results.csv')
    except FileNotFoundError:
        print("Error: 'stress_results.csv' not found. Run the pipeline first.")
        return

    print(f'Total records: {len(df)}')
    print(f'Unique indicators: {df["indicator"].nunique()}')
    print(f'Unique timeframes: {df["timeframe"].nunique()}')
    print(f'Unique horizons: {df["horizon"].nunique()}')

    print(f'\nIndicators: {sorted(df["indicator"].unique())}')
    print(f'Timeframes: {sorted(df["timeframe"].unique())}')

    print(f'\nTOP-10 Combinations by mean_plus:')
    if 'mean_plus' in df.columns:
        top10 = df.nlargest(10, 'mean_plus')[['timeframe', 'indicator', 'horizon', 'mean_plus', 'worst_drawdown', 'signal_count']]
        print(top10.to_string(index=False))

    print(f'\nTOP-10 Combinations by best mean_plus/worst_drawdown ratio:')
    if 'worst_drawdown' in df.columns and 'mean_plus' in df.columns:
        # Avoid division by zero
        df['ratio'] = df.apply(lambda row: row['mean_plus'] / abs(row['worst_drawdown']) if row['worst_drawdown'] != 0 else 0, axis=1)
        top10_ratio = df.nlargest(10, 'ratio')[['timeframe', 'indicator', 'horizon', 'mean_plus', 'worst_drawdown', 'ratio', 'signal_count']]
        print(top10_ratio.to_string(index=False))

if __name__ == "__main__":
    main()