"""
Car Resale Value Dashboard
Run:  streamlit run app.py
Needs car_dekho.zip (or car_dekho.csv) in the same folder as this file.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Car Resale Value", page_icon="🚗", layout="wide")

NUM_COLS = ["vehicle_age", "km_driven", "mileage", "engine", "max_power",
            "seats", "km_per_year", "power_per_cc"]
CAT_COLS = ["brand", "model", "seller_type", "fuel_type", "transmission_type"]


# ---------------------------------------------------------------- data + model
@st.cache_data
def load_data():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ["car_dekho.zip", "car_dekho.csv", os.path.join("data", "car_dekho.csv")]:
        path = os.path.join(here, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df.drop(columns=["Unnamed: 0", "car_name"], errors="ignore")
            df["km_per_year"] = df["km_driven"] / df["vehicle_age"].clip(lower=1)
            df["power_per_cc"] = df["max_power"] / df["engine"]
            return df
    return None


def group_of(feature):
    for c in CAT_COLS:
        if feature.startswith(c + "_"):
            return c
    return feature


@st.cache_resource(show_spinner="Training model (first run only)...")
def train(df):
    X = df.drop(columns=["selling_price"])
    y = np.log1p(df["selling_price"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pre = ColumnTransformer(
        [("num", "passthrough", NUM_COLS),
         ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                               sparse_output=False), CAT_COLS)],
        verbose_feature_names_out=False,
    )
    names = pre.fit(X_tr).get_feature_names_out()
    X_tr_t = pd.DataFrame(pre.transform(X_tr), columns=names, index=X_tr.index)
    X_te_t = pd.DataFrame(pre.transform(X_te), columns=names, index=X_te.index)

    model = LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=42, verbose=-1)
    model.fit(X_tr_t, y_tr)

    pred_log = model.predict(X_te_t)
    resid = y_te.values - pred_log
    metrics = {
        "mae": mean_absolute_error(np.expm1(y_te), np.expm1(pred_log)),
        "mape": mean_absolute_percentage_error(np.expm1(y_te), np.expm1(pred_log)),
        "r2": r2_score(y_te, pred_log),
        "q10": float(np.quantile(resid, 0.10)),
        "q90": float(np.quantile(resid, 0.90)),
    }

    explainer = shap.TreeExplainer(model)
    sample = X_te_t.sample(min(1500, len(X_te_t)), random_state=0)
    sv_sample = explainer(sample)

    results = pd.DataFrame({
        "actual": np.expm1(y_te.values),
        "predicted": np.expm1(pred_log),
    })
    return dict(pre=pre, names=names, model=model, explainer=explainer,
                columns=list(X.columns), metrics=metrics, sv_sample=sv_sample,
                results=results)


def predict_price(art, row):
    row_t = pd.DataFrame(art["pre"].transform(row[art["columns"]]), columns=art["names"])
    log_pred = float(art["model"].predict(row_t)[0])
    return log_pred, row_t


def make_row(brand, model_name, age, km, seller, fuel, trans, mileage, engine, power, seats):
    return pd.DataFrame([{
        "brand": brand, "model": model_name, "vehicle_age": age, "km_driven": km,
        "seller_type": seller, "fuel_type": fuel, "transmission_type": trans,
        "mileage": mileage, "engine": engine, "max_power": power, "seats": seats,
        "km_per_year": km / max(age, 1), "power_per_cc": power / engine,
    }])


def lakh(x):
    return f"₹{x / 1e5:,.2f} lakh"


# ------------------------------------------------------------------------ app
df = load_data()
if df is None:
    st.error("Dataset not found. Put car_dekho.zip (or car_dekho.csv) in the same folder as app.py.")
    st.stop()

art = train(df)

st.title("Car resale value")
st.caption("Enter a car's details on the left to get an estimated resale price and an explanation of what drives it.")

# ---- sidebar inputs
with st.sidebar:
    st.header("Car details")
    brand = st.selectbox("Brand", sorted(df["brand"].unique()))
    models = sorted(df.loc[df["brand"] == brand, "model"].unique())
    model_name = st.selectbox("Model", models)
    ref = df[(df["brand"] == brand) & (df["model"] == model_name)]

    age = st.slider("Age (years)", 0, 25, 5)
    km = st.number_input("Kilometres driven", 0, 500000, 50000, step=5000)
    seller = st.selectbox("Seller type", sorted(df["seller_type"].unique()))
    fuel = st.selectbox("Fuel type", sorted(df["fuel_type"].unique()))
    trans = st.selectbox("Transmission", sorted(df["transmission_type"].unique()))

    st.subheader("Specifications")
    st.caption("Pre-filled with the typical values for this model.")
    k = f"{brand}_{model_name}"
    mileage = st.number_input("Mileage (kmpl)", 5.0, 50.0,
                              float(round(ref["mileage"].median(), 1)), step=0.5, key=f"mil_{k}")
    engine = st.number_input("Engine (CC)", 600, 6000,
                             int(ref["engine"].median()), step=50, key=f"eng_{k}")
    power = st.number_input("Max power (bhp)", 30.0, 700.0,
                            float(round(ref["max_power"].median(), 1)), step=5.0, key=f"pow_{k}")
    seats = st.number_input("Seats", 2, 9, int(ref["seats"].median()), key=f"seat_{k}")

    asking = st.number_input("Asking price in ₹ (optional)", 0, 100000000, 0, step=10000,
                             help="Enter a seller's asking price to see whether it looks fair.")

row = make_row(brand, model_name, age, km, seller, fuel, trans, mileage, engine, power, seats)
log_pred, row_t = predict_price(art, row)
price = float(np.expm1(log_pred))
m = art["metrics"]
low, high = float(np.expm1(log_pred + m["q10"])), float(np.expm1(log_pred + m["q90"]))

tab_pred, tab_market, tab_perf, tab_drivers = st.tabs(
    ["Prediction", "Market insights", "Model performance", "What drives price"])

# ---- tab 1: prediction
with tab_pred:
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated resale value", lakh(price))
    c2.metric("Likely range (80%)", f"{low / 1e5:,.2f} to {high / 1e5:,.2f} lakh")
    if len(ref) > 0:
        c3.metric(f"Median listed {model_name}", lakh(ref["selling_price"].median()),
                  help=f"Based on {len(ref)} cars in the dataset, any age and mileage.")

    if len(ref) < 10:
        st.warning(f"Only {len(ref)} cars of this model exist in the data, so the estimate "
                   "leans mostly on brand and specifications.")

    if asking > 0:
        diff = (asking - price) / price * 100
        if asking > high:
            st.error(f"Asking price is {diff:+.0f}% vs the estimate and above the likely range. Probably overpriced.")
        elif asking < low:
            st.success(f"Asking price is {diff:+.0f}% vs the estimate and below the likely range. "
                       "Good deal, but check the car's condition and history.")
        else:
            st.info(f"Asking price is {diff:+.0f}% vs the estimate and within the likely range. Looks fair.")

    left, right = st.columns(2)

    with left:
        st.subheader("Why this price")
        sv_row = art["explainer"](row_t)
        fig = plt.figure()
        shap.plots.waterfall(sv_row[0], max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("Bars show how each feature moved the prediction in log-price units. "
                   "Red pushes the price up, blue pulls it down.")

    with right:
        st.subheader("Effect on price, grouped by feature")
        groups = pd.Series([group_of(f) for f in art["names"]])
        contrib = {g: sv_row.values[0][np.where(groups == g)[0]].sum() for g in groups.unique()}
        pct = (np.exp(pd.Series(contrib)) - 1) * 100
        pct = pct.reindex(pct.abs().sort_values(ascending=False).index).head(8)
        st.bar_chart(pct.rename("% effect on price"))
        st.caption("Percentage change in price attributed to each feature, relative to the average car.")

    st.subheader("Expected depreciation for this car")
    ages = list(range(0, 16))
    yearly_km = km / max(age, 1)
    curve_rows = pd.concat([make_row(brand, model_name, a, yearly_km * a, seller, fuel, trans,
                                     mileage, engine, power, seats) for a in ages])
    curve_t = pd.DataFrame(art["pre"].transform(curve_rows[art["columns"]]), columns=art["names"])
    curve = pd.Series(np.expm1(art["model"].predict(curve_t)) / 1e5, index=ages, name="Price (lakh)")
    st.line_chart(curve)
    st.caption(f"Same car aged 0 to 15 years, assuming it keeps its current usage of about {yearly_km:,.0f} km per year.")

# ---- tab 2: market insights
with tab_market:
    st.subheader("Explore the dataset")
    top_brands = df["brand"].value_counts().head(15).index.tolist()
    chosen = st.multiselect("Brands to include", sorted(df["brand"].unique()), default=top_brands[:8])
    view = df[df["brand"].isin(chosen)] if chosen else df
    st.write(f"{len(view):,} cars shown")

    a, b = st.columns(2)
    with a:
        st.markdown("**Median price by brand (lakh)**")
        st.bar_chart(view.groupby("brand")["selling_price"].median().sort_values(ascending=False) / 1e5)
        st.markdown("**Median price by fuel type (lakh)**")
        st.bar_chart(view.groupby("fuel_type")["selling_price"].median() / 1e5)
    with b:
        st.markdown("**Median price by vehicle age (lakh)**")
        st.line_chart(view.groupby("vehicle_age")["selling_price"].median() / 1e5)
        st.markdown("**Median price by transmission (lakh)**")
        st.bar_chart(view.groupby("transmission_type")["selling_price"].median() / 1e5)

    st.markdown("**Kilometres driven vs price**")
    sample = view.sample(min(2000, len(view)), random_state=1).assign(price_lakh=lambda d: d["selling_price"] / 1e5)
    st.scatter_chart(sample, x="km_driven", y="price_lakh", color="fuel_type")

# ---- tab 3: model performance
with tab_perf:
    st.subheader("How accurate is the model?")
    st.caption("Measured on 20% of the cars that the model never saw during training.")
    p1, p2, p3 = st.columns(3)
    p1.metric("Average error (MAE)", f"₹{m['mae']:,.0f}")
    p2.metric("Average error (%)", f"{m['mape'] * 100:.1f}%")
    p3.metric("R² (log price)", f"{m['r2']:.3f}")

    res = art["results"].assign(actual_lakh=lambda d: d["actual"] / 1e5,
                                predicted_lakh=lambda d: d["predicted"] / 1e5)
    st.markdown("**Actual vs predicted price (lakh)**")
    st.scatter_chart(res.sample(min(2000, len(res)), random_state=2),
                     x="actual_lakh", y="predicted_lakh")
    st.caption("Points on the diagonal are perfect predictions.")

    st.markdown("**Error by price band**")
    res["band"] = pd.qcut(res["actual"], 5, duplicates="drop")
    band = res.groupby("band", observed=True).apply(
        lambda g: pd.Series({
            "cars": len(g),
            "avg error %": mean_absolute_percentage_error(g["actual"], g["predicted"]) * 100,
            "avg error ₹": mean_absolute_error(g["actual"], g["predicted"]),
        }), include_groups=False)
    band.index = band.index.astype(str)
    st.dataframe(band.round(1))
    st.caption("Expensive and rare cars usually carry larger errors because there are fewer examples to learn from.")

# ---- tab 4: global SHAP
with tab_drivers:
    st.subheader("What drives resale price overall")
    sv = art["sv_sample"]
    groups = pd.Series([group_of(f) for f in art["names"]])
    grouped = pd.DataFrame({g: sv.values[:, np.where(groups == g)[0]].sum(axis=1)
                            for g in groups.unique()})
    imp = grouped.abs().mean().sort_values(ascending=False)

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Feature importance (mean absolute SHAP, one-hot columns grouped)**")
        st.bar_chart(imp)
    with d2:
        st.markdown("**How each value pushes the price**")
        plt.figure()
        shap.plots.beeswarm(sv, max_display=12, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("Each dot is a car. Right means the feature raised its predicted price, left means it lowered it. "
               "Red is a high feature value, blue is low. SHAP explains what the model learned, "
               "which is not proof of cause and effect.")