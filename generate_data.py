"""Generate synthetic shelter meal demand. All rates and ranges are illustrative."""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
SHELTERS = 12
DISTRICTS = ["North", "Central", "South"]
DATES = pd.date_range("2026-01-01", periods=120)
OUTPUT = Path(__file__).parent / "data" / "shelter_food_demand.csv"


def generate_shelter(number, rng):
    residents = int(rng.integers(150, 601))
    usual_rate = rng.uniform(2.6, 2.9)
    counts = []
    demand = []

    for day, date in enumerate(DATES):
        if day > 0:
            # Small net arrivals or departures, occasionally a larger group.
            limit = 8 if rng.random() < 0.05 else 3
            change = int(rng.integers(-limit, limit + 1))
            residents = min(650, max(100, residents + change))

        # Simulate meals needed, independent of how much food is available.
        weekend_effect = 0.04 if date.weekday() in (4, 5) else 0
        daily_variation = rng.uniform(-0.10, 0.10)
        meals = round(residents * (usual_rate + weekend_effect + daily_variation))
        counts.append(residents)
        demand.append(meals)

    shelter = pd.DataFrame({
        "shelter_id": f"S{number:02d}",
        "district": DISTRICTS[(number - 1) % len(DISTRICTS)],
        "date": DATES,
        "registered_residents": counts,
        "meals_required_today": demand,
    })

    # Work with one shelter at a time. The rolling window ends today.
    today = shelter["meals_required_today"]
    shelter["avg_meals_required_last_7_days"] = today.rolling(7).mean().round(2)
    tomorrow = shelter["date"] + pd.Timedelta(days=1)
    shelter["next_day_is_weekend"] = tomorrow.dt.weekday.isin([4, 5]).astype(int)
    shelter["next_day_meals_required"] = today.shift(-1)

    # The first six dates lack history and the final date lacks a target.
    usable = shelter.iloc[6:-1].copy()
    usable["next_day_meals_required"] = usable["next_day_meals_required"].astype(int)

    # Check against the full history, including days omitted from the CSV.
    for i, row in usable.iterrows():
        expected_average = sum(demand[i - 6:i + 1]) / 7
        if abs(row["avg_meals_required_last_7_days"] - expected_average) > 0.005:
            raise ValueError("Incorrect seven-day average")
        if row["next_day_meals_required"] != demand[i + 1]:
            raise ValueError("Incorrect next-day demand")
    return usable


def validate(data):
    groups = data.groupby("shelter_id")
    expected_days = len(DATES) - 7
    residents = data["registered_residents"]
    meals = data["meals_required_today"]
    # Tomorrow is Friday or Saturday when today is Thursday or Friday.
    expected_weekend = data["date"].dt.weekday.isin([3, 4]).astype(int)
    checks = {
        "Dataset shape": data.shape == (SHELTERS * expected_days, 8),
        "Shelters and days": groups.ngroups == SHELTERS and groups.size().eq(expected_days).all(),
        "District coverage": data["district"].value_counts().eq(4 * expected_days).all()
        and set(data["district"]) == set(DISTRICTS),
        "Consecutive dates in order": groups["date"].diff().dropna().eq(pd.Timedelta(days=1)).all(),
        "No missing values": not data.isna().any().any(),
        "Unique shelter dates": not data.duplicated(["shelter_id", "date"]).any(),
        "Gradual population changes": groups["registered_residents"].diff().abs().dropna().le(8).all(),
        "Daily meal quantities": meals.between(2.4 * residents, 3.1 * residents).all(),
        "Target quantities": data["next_day_meals_required"].between(240, 2015).all(),
        "Weekend flags": data["next_day_is_weekend"].equals(expected_weekend),
    }
    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"Failed validation: {name}")
        print(f"PASS: {name}")


def main():
    rng = np.random.default_rng(SEED)
    shelters = [generate_shelter(i, rng) for i in range(1, SHELTERS + 1)]
    print("PASS: Seven-day averages and next-day targets")
    data = pd.concat(shelters, ignore_index=True)
    validate(data)
    OUTPUT.parent.mkdir(exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Saved {data.shape} to {OUTPUT}")


if __name__ == "__main__":
    main()
