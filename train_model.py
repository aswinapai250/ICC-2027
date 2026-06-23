import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
import xgboost as xgb

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FEATURE_COLS = ['elo_diff', 'form_diff', 'experience_diff', 'head2head_team1_winrate']
CUTOFF_DATE = '2025-12-14'

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(base_dir, "data", "match_features.csv")

    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} does not exist.")
        return

    # 1. Load CSV, parse date
    df = pd.read_csv(input_file, parse_dates=['date'])
    total_rows = len(df)

    # 2. Drop rows where team1_won is NaN (ties / no-results)
    df_clean = df.dropna(subset=['team1_won']).copy()
    dropped = total_rows - len(df_clean)
    print(f"Dropped {dropped} rows with NaN target (ties/no-results) out of {total_rows} total.")

    # 3. Features and target
    X = df_clean[FEATURE_COLS]
    y = df_clean['team1_won'].astype(int)

    # 4. Chronological split at CUTOFF_DATE
    cutoff = pd.Timestamp(CUTOFF_DATE)
    train_mask = df_clean['date'] < cutoff
    test_mask = df_clean['date'] >= cutoff

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"\nTrain set: {len(X_train)} rows  (before {CUTOFF_DATE})")
    print(f"Test set:  {len(X_test)} rows  (on/after {CUTOFF_DATE})")

    # 5. Train plain XGBClassifier
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric='logloss',

        random_state=42,
    )
    model.fit(X_train, y_train)

    # 6. Evaluate on train and test
    # Train metrics
    train_pred = model.predict(X_train)
    train_proba = model.predict_proba(X_train)[:, 1]
    train_acc = accuracy_score(y_train, train_pred)
    train_logloss = log_loss(y_train, train_proba)
    train_brier = brier_score_loss(y_train, train_proba)

    # Test metrics
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    test_acc = accuracy_score(y_test, test_pred)
    test_logloss = log_loss(y_test, test_proba)
    test_brier = brier_score_loss(y_test, test_proba)

    # 7. Print summary
    print("\n" + "=" * 50)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Rows dropped (NaN target):  {dropped}")
    print(f"Train rows:                 {len(X_train)}")
    print(f"Test rows:                  {len(X_test)}")
    print(f"Cutoff date:                {CUTOFF_DATE}")
    print("-" * 50)
    print(f"Train accuracy:             {train_acc:.4f}")
    print(f"Train log loss:             {train_logloss:.4f}")
    print(f"Train Brier score:          {train_brier:.4f}")
    print("-" * 50)
    print(f"Test accuracy:              {test_acc:.4f}")
    print(f"Test log loss:              {test_logloss:.4f}")
    print(f"Test Brier score:           {test_brier:.4f}")
    print("-" * 50)
    print("Feature importances (gain):")
    importances = model.feature_importances_
    for feat, imp in sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True):
        print(f"  {feat:30s}  {imp:.4f}")
    print("=" * 50)


if __name__ == '__main__':
    main()
