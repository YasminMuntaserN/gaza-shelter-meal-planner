"""Streamlit demo for a coordinator planning tomorrow's meals."""
import joblib
import pandas as pd
import streamlit as st

from train_model import FEATURES, MODEL_PATH, forecast


def reset_plan():
    # A forecast and its approval belong to one specific set of inputs.
    for key in ("prediction", "choice", "adjusted", "final"):
        st.session_state.pop(key, None)


def clear_confirmation():
    st.session_state.pop("final", None)


def show_calculation(inputs, model):
    with st.expander("How the model calculates the estimate"):
        st.caption("Linear regression multiplies each input by its weight, then adds a constant.")
        values = inputs.iloc[0].to_numpy()
        terms = values * model.coef_
        names = ["Residents", "Meals today", "Seven-day average", "Weekend (1 = yes)"]
        for name, value, weight, term in zip(names, values, model.coef_, terms):
            st.markdown(f"**{name}**  \n{value:,} × {weight:.6f} = {term:,.2f}")
        st.write(f"Constant: {model.intercept_:+.2f} meals")
        st.write(f"Total before rounding: {terms.sum() + model.intercept_:,.2f} meals")
        st.caption("Displayed terms are rounded. The weights describe patterns in synthetic data.")


st.set_page_config(page_title="Meal planner | Gaza shelters", layout="wide")
# Limit line length on large screens. Streamlit stacks the columns on phones.
st.html("""<style>
.stMainBlockContainer {max-width: 1050px; padding-top: 4rem; padding-bottom: 2rem}
.st-key-forecast [data-testid="stMetricValue"] {color: #00695d; font-size: 2.8rem; font-weight: 650}
</style>""")

with st.container(gap=None):
    st.caption("Gaza shelters  /  Food planning")
    st.title("Tomorrow’s meal plan")
    st.caption("Synthetic data only. No orders are sent or saved.")

if not MODEL_PATH.is_file():
    st.error("The saved model is missing. Ask the project team to restore the model file.")
    st.stop()
model = joblib.load(MODEL_PATH)
state = st.session_state

details, review = st.columns([1, 1.1], gap="medium")
with details, st.container(border=True):
    st.subheader("Shelter details")
    st.write("Use the counts available at the end of today.")
    residents = st.number_input("Registered residents", 0, 10000, 200, on_change=reset_plan,
                                help="Enter 135 to 581 residents for this demo.")
    meals = st.number_input("Meals required today", 0, 40000, 580, on_change=reset_plan,
                            help="Include unmet demand, even if fewer meals were served. Range: 376–1,697.")
    average = st.number_input("Daily average over the last 7 days", 0.0, 40000.0, 575.0,
                              step=1.0, format="%.2f", on_change=reset_plan,
                              help="Include today and the previous six days. Range: 385.43–1,653.43.")
    weekend = st.segmented_control("Is tomorrow Friday or Saturday?", ["Yes", "No"],
                                   default="Yes", required=True, width="stretch", on_change=reset_plan)
    inputs = pd.DataFrame([[residents, meals, average, int(weekend == "Yes")]], columns=FEATURES)
    predict = st.button("Predict tomorrow’s meals", type="primary", width="stretch")
    if predict:
        reset_plan()
        if not 135 <= residents <= 581:
            st.warning("Enter 135 to 581 residents for this synthetic demo.")
        elif not 376 <= meals <= 1697:
            st.warning("Enter 376 to 1,697 meals required today.")
        elif not 385.43 <= average <= 1653.43:
            st.warning("Enter a seven-day average between 385.43 and 1,653.43 meals.")
        elif meals > 7 * average + 0.04:
            st.warning("The seven-day total cannot be below today’s demand.")
        else:
            state.prediction = round(forecast(model, inputs)[0])

with review:
    if "prediction" not in state:
        st.subheader("Before you predict")
        st.markdown("**Count meals needed**")
        st.write("Include unmet requests if the shelter ran out of food today.")
        st.markdown("**Check the seven-day average**")
        st.write("Add today’s requirement to the previous six days and divide by seven.")
        st.divider()
        st.caption("Your estimate will appear here. You can accept it or adjust the quantity before confirming.")
        st.stop()

    amount = state.prediction
    with st.container(key="forecast"):
        st.metric("AI recommendation for tomorrow", f"{amount:,} meals")
        difference = amount - meals
        comparison = (f"{abs(difference):,} {'more' if difference > 0 else 'fewer'} than today"
                      if difference else "the same as today")
        st.write(f"That’s {comparison}. The model uses your resident count, today’s needs, "
                 "the seven-day average and whether tomorrow is a weekend.")
        show_calculation(inputs, model)

    st.divider()
    st.subheader("Coordinator review")
    choice = st.segmented_control("Choose a quantity", ["Accept", "Adjust"], default="Accept",
                                  required=True, width="stretch", key="choice",
                                  label_visibility="collapsed", on_change=clear_confirmation)
    if choice == "Adjust":
        amount = st.number_input("Your planned quantity", 0, 40000, amount, key="adjusted",
                                 on_change=clear_confirmation)
    unit = "meal" if amount == 1 else "meals"
    if "final" in state:
        st.success(f"**Confirmed plan**  \n{state.final:,} {unit} for tomorrow.", icon=":material/check_circle:")
    elif st.button(f"Confirm {amount:,} {unit}", type="primary", width="stretch"):
        state.final = amount
        st.rerun()
