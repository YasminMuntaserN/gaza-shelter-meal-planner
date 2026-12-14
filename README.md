# Gaza Shelter Meal Planner

An undergraduate AI demonstration that predicts the number of meals a shelter may need the next day.

**[Open the live Streamlit application](https://gaza-shelter-meal-plannergit-xzandz5tzszvxnotesynrz.streamlit.app/)**

> **Educational prototype:** The model was trained with synthetic data. Its forecasts have not been validated against real Gaza shelter data. It does not send orders or store operational records. Staff retain the final decision.

## How it works

The coordinator enters:
- Registered residents
- Meals required today
- Seven-day average meal demand (including today)
- Whether tomorrow is Friday or Saturday

The application predicts tomorrow's demand and allows the coordinator to **accept** the recommendation or **adjust** the quantity. It also offers an optional explanation of the calculation.

## Models

The project compares a simple *repeat today's demand* baseline, Linear Regression, and Random Forest Regression. The saved model is Linear Regression, chosen based on validation performance. On held-out **synthetic** test data, the reported MAE was approximately 19.56 meals.

## Run locally

Install the dependencies from `requirements.txt`, then run:

```bash
python -m streamlit run app.py
```

The included `models/meal_demand_model.joblib` is required. No credentials or database are needed.

## Deployment

The public app is hosted on [Streamlit Community Cloud](https://share.streamlit.io/) using `app.py` on the `main` branch.

This public repository contains only the deployment files, not the university report or student records.
