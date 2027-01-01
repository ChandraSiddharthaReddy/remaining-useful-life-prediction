"""
Remaining Useful Life (RUL) prediction for turbofan engines.

Place NASA C-MAPSS FD001 files in the project folder:
  train_FD001.txt, test_FD001.txt, RUL_FD001.txt
If they are absent, a clearly labelled synthetic demonstration is used.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
COLUMNS = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
FEATURES = ["cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]


def load_nasa_data():
    train_path, test_path, rul_path = (ROOT / "train_FD001.txt", ROOT / "test_FD001.txt", ROOT / "RUL_FD001.txt")
    if not (train_path.exists() and test_path.exists() and rul_path.exists()):
        return None
    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMNS)
    final_rul = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    max_cycle = train.groupby("engine_id")["cycle"].max()
    train["RUL"] = train.apply(lambda row: max_cycle.loc[row["engine_id"]] - row["cycle"], axis=1)
    test_max = test.groupby("engine_id")["cycle"].max()
    test["RUL"] = test.apply(lambda row: test_max.loc[row["engine_id"]] - row["cycle"], axis=1)
    test = test.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1).sort_values("engine_id")
    if len(test) != len(final_rul):
        raise ValueError("The number of test engines does not match RUL_FD001.txt.")
    test["RUL"] = final_rul
    return train, test


def make_demo_data():
    rng = np.random.default_rng(42)
    rows = []
    for engine in range(1, 121):
        lifespan = int(rng.integers(120, 221))
        baseline = rng.normal(0, 0.3, 21)
        for cycle in range(1, lifespan + 1):
            degradation = cycle / lifespan
            sensors = baseline + rng.normal(0, 0.12, 21)
            sensors[1] += 1.8 * degradation
            sensors[4] += 2.2 * degradation
            sensors[10] -= 1.4 * degradation
            rows.append([engine, cycle, *rng.normal(0, 0.2, 3), *sensors, lifespan - cycle])
    return pd.DataFrame(rows, columns=COLUMNS + ["RUL"])


def main():
    loaded = load_nasa_data()
    if loaded:
        train, test = loaded
        print("Using NASA C-MAPSS FD001 dataset.")
        X_train, y_train = train[FEATURES], train["RUL"]
        X_test, y_test = test[FEATURES], test["RUL"]
    else:
        print("NASA files not found; using synthetic demo data (not real engine measurements).")
        data = make_demo_data()
        X = data[FEATURES]
        y = data["RUL"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    model = RandomForestRegressor(n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    predictions = np.maximum(0, model.predict(X_test))
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    joblib.dump({"model": model, "features": FEATURES}, ROOT / "rul_model.pkl")
    pd.DataFrame({"actual_RUL": np.asarray(y_test), "predicted_RUL": predictions}).to_csv(ROOT / "rul_predictions.csv", index=False)
    pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv(ROOT / "feature_importance.csv", index=False)

    print("\nREMAINING USEFUL LIFE RESULTS")
    print("-----------------------------")
    print(f"Test records: {len(X_test)}")
    print(f"MAE:  {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"R²:   {r2:.3f}")
    print("Saved rul_model.pkl, rul_predictions.csv and feature_importance.csv")


if __name__ == "__main__":
    main()
