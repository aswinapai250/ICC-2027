import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
import xgboost as xgb

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FEATURE_COLS = ['elo_diff', 'form_diff', 'experience_diff', 'head2head_team1_winrate']
START_TEST_YEAR = 2012

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, "data", "match_features.csv")
    output_file = os.path.join(base_dir, "data", "backtest_predictions.csv")

    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist.")
        return

    # 1. Load CSV, parse date, drop NaN target
    df = pd.read_csv(input_file, parse_dates=['date'])
    total_rows = len(df)
    df = df.dropna(subset=['team1_won']).copy()
    dropped = total_rows - len(df)
    df['team1_won'] = df['team1_won'].astype(int)
    print(f"Dropped {dropped} rows with NaN target (ties/no-results) out of {total_rows} total.")

    # Determine year range
    df['year'] = df['date'].dt.year
    max_year = df['year'].max()
    print(f"Walk-forward backtest: {START_TEST_YEAR} to {max_year}\n")

    # Per-year table header
    print(f"{'Year':>6}  {'Train':>6}  {'Test':>5}  {'Acc':>7}  {'LogLoss':>8}  {'Brier':>7}")
    print("-" * 50)

    all_predictions = []

    # 4. Rolling walk-forward loop
    for year in range(START_TEST_YEAR, max_year + 1):
        train_mask = df['date'] < pd.Timestamp(f'{year}-01-01')
        test_mask = (df['date'] >= pd.Timestamp(f'{year}-01-01')) & \
                    (df['date'] <= pd.Timestamp(f'{year}-12-31'))

        train_df = df[train_mask]
        test_df = df[test_mask]

        if len(train_df) < 20 or len(test_df) < 20:
            print(f"{year:>6}  {'SKIPPED':>6}  (train={len(train_df)}, test={len(test_df)} — below 20-row minimum)")
            continue

        X_train = train_df[FEATURE_COLS]
        y_train = train_df['team1_won']
        X_test = test_df[FEATURE_COLS]
        y_test = test_df['team1_won']

        # Train fresh model for this year
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            eval_metric='logloss',
            random_state=42,
        )
        model.fit(X_train, y_train, verbose=False)

        # Predict
        pred_proba = model.predict_proba(X_test)[:, 1]
        pred_class = model.predict(X_test)

        # Metrics for this year
        acc = accuracy_score(y_test, pred_class)
        ll = log_loss(y_test, pred_proba)
        brier = brier_score_loss(y_test, pred_proba)

        print(f"{year:>6}  {len(train_df):>6}  {len(test_df):>5}  {acc:>7.4f}  {ll:>8.4f}  {brier:>7.4f}")

        # Record per-row predictions
        year_preds = pd.DataFrame({
            'date': test_df['date'].values,
            'year': year,
            'predicted_proba': pred_proba,
            'predicted_class': pred_class,
            'actual': y_test.values,
            'elo_diff': test_df['elo_diff'].values,
        })
        all_predictions.append(year_preds)

    # 5. Concatenate all out-of-fold predictions
    if not all_predictions:
        print("\nNo years had enough data for backtesting.")
        return

    combined = pd.concat(all_predictions, ignore_index=True)

    # 6. Aggregate metrics on the combined pool
    overall_acc = accuracy_score(combined['actual'], combined['predicted_class'])
    overall_ll = log_loss(combined['actual'], combined['predicted_proba'])
    overall_brier = brier_score_loss(combined['actual'], combined['predicted_proba'])

    # Naive Elo baseline: predict team1 wins when elo_diff > 0, else team2
    elo_baseline_pred = (combined['elo_diff'] > 0).astype(int)
    elo_baseline_acc = accuracy_score(combined['actual'], elo_baseline_pred)

    # Majority-class baseline
    majority_class = combined['actual'].mode()[0]
    majority_baseline_acc = (combined['actual'] == majority_class).mean()

    print("\n" + "=" * 55)
    print("AGGREGATE BACKTEST SUMMARY (all years combined)")
    print("=" * 55)
    print(f"Combined test rows:          {len(combined)}")
    print(f"Years covered:               {START_TEST_YEAR} – {max_year}")
    print("-" * 55)
    print(f"Overall accuracy:            {overall_acc:.4f}")
    print(f"Overall log loss:            {overall_ll:.4f}")
    print(f"Overall Brier score:         {overall_brier:.4f}")
    print("-" * 55)
    print(f"Naive Elo baseline accuracy: {elo_baseline_acc:.4f}  (predict higher-Elo team)")
    print(f"Majority-class baseline:     {majority_baseline_acc:.4f}  (always predict class {majority_class})")
    print("=" * 55)

    # 7. Save combined predictions
    combined.to_csv(output_file, index=False)
    print(f"\nPer-match predictions saved to: {output_file}")


if __name__ == '__main__':
    main()
