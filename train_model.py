"""One-day forecasts. Select by validation MAE before evaluating future dates."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from generate_data import OUTPUT, SEED, validate

MODEL_PATH = Path(__file__).parent / "models" / "meal_demand_model.joblib"
FEATURES = ["registered_residents", "meals_required_today",
            "avg_meals_required_last_7_days", "next_day_is_weekend"]
TARGET = "next_day_meals_required"


def split_dates(data):
    dates = sorted(data.date.unique())
    a, b = int(len(dates) * 0.70), int(len(dates) * 0.85)
    # Skip the last observation before each boundary: its label falls on that boundary.
    train = data[data.date < dates[a - 1]]
    valid = data[data.date.between(dates[a], dates[b - 2])]
    test = data[data.date >= dates[b]]
    for earlier, later in [(train, valid), (valid, test)]:
        assert earlier.date.max() + pd.Timedelta(days=1) < later.date.min()
    return train, valid, test


def fit_models(train):
    models = {
        "Repeat today": None,
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=SEED),
    }
    for model in models.values():
        if model is not None:
            model.fit(train[FEATURES], train[TARGET])
    return models


def forecast(model, inputs):
    if model is None:
        return inputs["meals_required_today"].to_numpy()
    return np.maximum(0, model.predict(inputs[FEATURES]))


def metrics(errors):
    return {"MAE": np.mean(abs(errors)), "RMSE": np.sqrt(np.mean(errors ** 2)),
            "Bias": np.mean(errors)}


def compare(models, data):
    scores = {}
    for name, model in models.items():
        errors = forecast(model, data) - data[TARGET]
        scores[name] = metrics(errors)
    return pd.DataFrame(scores).T


def district_audit(results):
    rows = {}
    for name, group in results.groupby("district"):
        rows[name] = {"Count": len(group), **metrics(group.error)}
    table = pd.DataFrame(rows).T
    table["Count"] = table["Count"].astype(int)
    return table


def main():
    data = pd.read_csv(OUTPUT, parse_dates=["date"])
    validate(data)
    train, valid, test = split_dates(data)
    models = fit_models(train)
    validation = compare(models, valid)
    winner = validation.MAE.idxmin()
    selected = models[winner]
    print("Validation (meals)\n", validation.round(3))
    print("Selected:", winner)
    print("Test (meals)\n", compare(models, test).round(3))
    results = test.assign(error=forecast(selected, test) - test[TARGET])
    print(district_audit(results).round(3))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(selected, MODEL_PATH)


if __name__ == "__main__":
    main()
