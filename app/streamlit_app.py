"""
Ames House Price Predictor: Streamlit app.

Run locally:   streamlit run app/streamlit_app.py
Uses the models saved by notebooks 01, 02 and 03 (folder models/). Nothing is trained here.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C, data
from src.data import to_class

st.set_page_config(page_title="Ames House Price Predictor", page_icon="🏠", layout="wide")

REPO_URL = "https://github.com/khanzArham/house-price-ai"
SQFT_PER_M2, SQFT_PER_MARLA, SQFT_PER_KANAL = 10.764, 225.0, 4500.0
UP, DOWN = "#257de0", "#f47230"
CLASS_TEXT = {"Low": "Low price · up to $140,000",
              "Medium": "Medium price · $140,000 – $190,000",
              "High": "High price · above $190,000"}
QUALITY = {1: "Very poor", 2: "Poor", 3: "Fair", 4: "Below average", 5: "Average", 6: "Above average",
           7: "Good", 8: "Very good", 9: "Excellent", 10: "Very excellent"}
LABELS = {"OverallQuality": "Overall quality", "YearBuilt": "Year built", "GrLivArea": "Living area",
          "TotalBsmtSF": "Basement area", "TotalBath": "Bathrooms", "TotalBedroom": "Bedrooms",
          "GarageCars": "Garage size", "LotArea": "Plot size"}


# ---------------------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------------------
@st.cache_resource
def load():
    classical = joblib.load(C.MODELS_DIR / "classical_models.joblib")
    ann = joblib.load(C.MODELS_DIR / "ann_models.joblib")
    read = lambda name: json.loads((C.MODELS_DIR / name).read_text())
    D = data.prepare(verbose=False)
    train = D["train"]
    ranges = {f: (float(train[f].min()), float(train[f].max())) for f in C.RAW_INPUTS + ["HouseAge", "TotalSF"]}
    typical = {f: float(train[f].median()) for f in C.RAW_INPUTS}
    return {"classical": classical, "ann": ann, "cls_res": read("classical_results.json"),
            "ann_res": read("ann_results.json"), "err": read("error_analysis.json"),
            "cuts": D["cuts"], "ranges": ranges, "typical": typical, "n_train": len(train)}


M = load()
price_net, class_net = M["ann"]["price_network"], M["ann"]["class_network"]

PRESETS = {
    "🏚️ Small & old": {"OverallQuality": 4, "YearBuilt": 1925, "GrLivArea": 900, "TotalBsmtSF": 700,
                           "TotalBath": 1, "TotalBedroom": 2, "GarageCars": 1, "LotArea": 6000},
    "🏠 Typical": {k: int(round(v)) for k, v in M["typical"].items()},
    "🏡 Large & new": {"OverallQuality": 8, "YearBuilt": 2006, "GrLivArea": 2300, "TotalBsmtSF": 1500,
                           "TotalBath": 2, "TotalBedroom": 4, "GarageCars": 3, "LotArea": 12000},
}
for k, v in PRESETS["🏠 Typical"].items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def money(x, round_to=1000):
    return f"${round(float(x) / round_to) * round_to:,.0f}"


def area_hint(sqft):
    return f"≈ {sqft / SQFT_PER_M2:,.0f} m² · ≈ {sqft / SQFT_PER_MARLA:,.1f} marla"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.big-price {font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 0.1rem 0 0.2rem 0;}
.range {color: #555; font-size: 0.95rem;}
.badge {display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-weight: 600; font-size: 0.95rem;}
.Low {background: #e6f0fc; color: #1a5fb0;} .Medium {background: #fdeee5; color: #b4501c;} .High {background: #e0f6f0; color: #00785f;}
.small {color: #666; font-size: 0.85rem;}
</style>
""", unsafe_allow_html=True)

st.title("🏠 Ames House Price Predictor")
st.caption("Houses in **Ames, Iowa (USA)** sold **2006–2010** · prices in **US dollars** · areas in **square feet**. "
           "An estimate from a model, not an official valuation.")

tab_predict, tab_compare, tab_about = st.tabs(["Predict", "Compare models", "About"])

# ---------------------------------------------------------------------------
# Inputs (left column of the Predict tab)
# ---------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Describe the house")
        st.write("Start from an example:")
        cols = st.columns(len(PRESETS))
        for col, name in zip(cols, PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), width="stretch")

        with st.container(border=True):
            q = st.slider("Overall quality (materials and finish)", 1, 10, key="OverallQuality")
            st.caption(f"{q} = {QUALITY[q]}")
            st.number_input("Year built", 1850, 2030, step=1, key="YearBuilt")
            liv = st.number_input("Living area above ground (sq ft)", 200, 12000, step=50, key="GrLivArea")
            st.caption(area_hint(liv))
            bsmt = st.number_input("Basement area (sq ft) · 0 if there is no basement", 0, 8000, step=50, key="TotalBsmtSF")
            if bsmt:
                st.caption(area_hint(bsmt))
            c1, c2, c3 = st.columns(3)
            c1.number_input("Bathrooms", 1, 6, step=1, key="TotalBath")
            c2.number_input("Bedrooms", 1, 10, step=1, key="TotalBedroom")
            c3.number_input("Garage (cars)", 0, 5, step=1, key="GarageCars")
            lot = st.number_input("Plot size (sq ft)", 500, 300000, step=500, key="LotArea")
            st.caption(f"{area_hint(lot)} · ≈ {lot / SQFT_PER_KANAL:,.2f} kanal")

inputs = {k: float(st.session_state[k]) for k in C.RAW_INPUTS}
house = data.raw_inputs_to_features(inputs)

# ---------------------------------------------------------------------------
# Checks: unusual or out-of-range inputs
# ---------------------------------------------------------------------------
warnings = []
derived = {"HouseAge": C.REFERENCE_YEAR - inputs["YearBuilt"], "TotalSF": inputs["GrLivArea"] + inputs["TotalBsmtSF"]}
if inputs["YearBuilt"] > C.REFERENCE_YEAR:
    warnings.append(f"Built in {int(inputs['YearBuilt'])}: the data only has houses sold 2006–2010, "
                    "so a newer house is outside what the model has seen.")
for f in C.RAW_INPUTS:
    lo, hi = M["ranges"][f]
    if f != "YearBuilt" and not lo <= inputs[f] <= hi:
        warnings.append(f"{LABELS[f]} {inputs[f]:,.0f} is outside the training data ({lo:,.0f} – {hi:,.0f}).")
lo, hi = M["ranges"]["YearBuilt"]
if inputs["YearBuilt"] < lo:
    warnings.append(f"Year built {int(inputs['YearBuilt'])} is older than any house in the data (from {int(lo)}).")
lo, hi = M["ranges"]["TotalSF"]
if not lo <= derived["TotalSF"] <= hi:
    warnings.append(f"Total area (living + basement) {derived['TotalSF']:,.0f} sq ft is outside the training data "
                    f"({lo:,.0f} – {hi:,.0f}).")
if inputs["GrLivArea"] / inputs["TotalBedroom"] < 200:
    warnings.append(f"Unusual layout: {int(inputs['TotalBedroom'])} bedrooms in {inputs['GrLivArea']:,.0f} sq ft.")

# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
price = float(price_net.predict_price(house)[0])
interval = M["err"]["interval"]["0.8"]
low_price, high_price = price / (1 + interval["high_pct"]), price / (1 + interval["low_pct"])
proba = class_net.predict_proba_one(house)
cls = max(proba, key=proba.get)
cls_from_price = to_class(price, M["cuts"]["low_cut"], M["cuts"]["high_cut"])
borderline = proba[cls] < 0.6 or cls_from_price != cls


def effects(inputs):
    """How much each detail moves the price compared with a typical house (one detail at a time)."""
    out = {}
    for f in C.RAW_INPUTS:
        alt_inputs = dict(inputs)
        alt_inputs[f] = M["typical"][f]
        without = float(price_net.predict_price(data.raw_inputs_to_features(alt_inputs))[0])
        out[f] = price - without
    return out


with tab_predict:
    with right:
        st.subheader("Estimate")
        with st.container(border=True):
            st.markdown(f'<span class="badge {cls}">{CLASS_TEXT[cls]}</span>', unsafe_allow_html=True)
            st.markdown(f'<div class="big-price">{money(price)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="range">8 out of 10 similar houses sold between '
                        f'<b>{money(low_price)}</b> and <b>{money(high_price)}</b></div>', unsafe_allow_html=True)
            if borderline:
                st.info(f"Close to a class boundary: the price network says **{cls_from_price}**, the class network says "
                        f"**{cls}** ({proba[cls]:.0%} sure). Treat the class as uncertain.")
            pdf = pd.DataFrame({"class": C.CLASSES, "probability": [proba[c] for c in C.CLASSES]})
            bars = alt.Chart(pdf).mark_bar(cornerRadiusEnd=4, height=16).encode(
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                y=alt.Y("class:N", sort=C.CLASSES, title=None),
                color=alt.value("#257de0"), tooltip=["class", alt.Tooltip("probability:Q", format=".0%")])
            text = bars.mark_text(align="left", dx=4, color="#333").encode(text=alt.Text("probability:Q", format=".0%"))
            st.caption("How sure is the class network?")
            st.altair_chart((bars + text).properties(height=110), width="stretch")

        if warnings:
            st.warning("**Check these inputs: the estimate is less reliable**\n\n" + "\n".join(f"- {w}" for w in warnings))

        st.subheader("Why this price?")
        eff = effects(inputs)
        def shown(f):
            v = inputs[f]
            if f == "OverallQuality":
                return f"{int(v)} ({QUALITY[int(v)]})"
            if f == "YearBuilt":
                return str(int(v))
            unit = " sq ft" if f in ("GrLivArea", "TotalBsmtSF", "LotArea") else ""
            return f"{v:,.0f}{unit}"

        edf = pd.DataFrame([{"detail": f"{LABELS[f]}: {shown(f)}",
                             "effect": v / 1000, "direction": "raises the price" if v >= 0 else "lowers the price",
                             "label": f"{'+' if v >= 0 else '−'}${abs(v) / 1000:,.1f}k"} for f, v in eff.items()])
        edf["detail"] = edf["detail"] + " · " + edf["label"]
        edf = edf[edf["effect"].abs() >= 0.5]                     # hide details that change less than $500
        edf = edf.reindex(edf["effect"].abs().sort_values(ascending=False).index)
        if edf.empty:
            st.info("This house matches a typical Ames house, so no single detail moves the price.")
        else:
            chart = alt.Chart(edf).mark_bar(cornerRadiusEnd=3, height=14).encode(
                x=alt.X("effect:Q", title="Change in price vs a typical Ames house ($ thousand)"),
                y=alt.Y("detail:N", sort=None, title=None, axis=alt.Axis(labelLimit=300, labelOverlap=False, labelFontSize=12)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["raises the price", "lowers the price"], range=[UP, DOWN]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["detail", "label"])
            st.altair_chart(chart.properties(height=42 * len(edf) + 50), width="stretch")
        t = M["typical"]
        st.caption(f"Each bar: the price change if only that detail were changed back to a typical house "
                   f"(quality {int(t['OverallQuality'])}, built {int(t['YearBuilt'])}, {t['GrLivArea']:,.0f} sq ft living area, "
                   f"{int(t['TotalBedroom'])} bedrooms, {int(t['GarageCars'])}-car garage).")

# ---------------------------------------------------------------------------
# Compare models tab
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("What does every model say about this house?")
    st.caption("Same house as in the Predict tab. Change the inputs there and come back.")
    B, R, A = M["classical"], M["cls_res"]["results"], M["ann_res"]["classification"]

    id3_path, id3_leaf = B["id3"].explain(house)
    nb_cat = B["nb_categorical"].predict_proba_one(house)
    nb_gau = B["nb_gaussian"].predict_proba_one(house)
    Xs = B["svm_prep"].transform(house)
    svm_cls = B["svm_final"].predict(Xs)[0]
    votes = {c: 0 for c in C.CLASSES}
    for (a, b), m in B["svm_scratch"].models.items():
        votes[a if m.decision(Xs)[0] > 0 else b] += 1

    fmt = lambda p: " · ".join(f"{c} {p[c]:.0%}" for c in C.CLASSES)
    rows = [
        {"Model": "Neural network (from scratch)", "Says": cls, "How it decided": fmt(proba),
         "Test accuracy": A["Neural network (from scratch)"]["test accuracy"]},
        {"Model": "SVM (linear)", "Says": svm_cls, "How it decided": "pair votes: " + ", ".join(f"{c} {v}" for c, v in votes.items()),
         "Test accuracy": R["SVM (final)"]["test_acc"]},
        {"Model": "ID3 decision tree", "Says": id3_leaf["label"], "How it decided": f"{len(id3_path)} questions (see below)",
         "Test accuracy": R["ID3"]["test_acc"]},
        {"Model": "Gaussian Naive Bayes", "Says": max(nb_gau, key=nb_gau.get), "How it decided": fmt(nb_gau),
         "Test accuracy": R["Gaussian NB"]["test_acc"]},
        {"Model": "Categorical Naive Bayes", "Says": max(nb_cat, key=nb_cat.get), "How it decided": fmt(nb_cat),
         "Test accuracy": R["Categorical NB"]["test_acc"]},
    ]
    table = pd.DataFrame(rows)
    counts = table["Says"].value_counts()
    top = counts.index[0]
    st.markdown(f"**{counts.iloc[0]} of {len(table)} models say {top}.**")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Test accuracy": st.column_config.NumberColumn(format="%.3f")})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**ID3: the questions the tree asked**")
        for i, s in enumerate(id3_path, 1):
            lo_c, hi_c = s["cuts"] if s["cuts"] else (None, None)
            rule = "" if lo_c is None else f" (Low ≤ {lo_c:,.0f} < Medium ≤ {hi_c:,.0f} < High)"
            raw = "yes" if s["feature"] == "HasBasement" and s["raw"] == 1 else ("no" if s["feature"] == "HasBasement" else f"{s['raw']:,.0f}")
            st.markdown(f"{i}. **{s['feature']}** = {raw} → *{s['level']}*{rule}")
        counts_leaf = id3_leaf["counts"]
        st.markdown(f"→ **{id3_leaf['label']}**: training houses at this leaf: "
                    + ", ".join(f"{c} {counts_leaf.get(c, 0)}" for c in C.CLASSES))
    with c2:
        st.markdown("**Price in dollars**")
        svr_price = float(B["svr"].predict_price(house)[0])
        reg = M["ann_res"]["regression"]
        st.dataframe(pd.DataFrame([
            {"Model": "Neural network (from scratch)", "Price": money(price), "Typical error (test MAE)": money(reg["Neural network (from scratch)"]["mae"], 100)},
            {"Model": "Support Vector Regression", "Price": money(svr_price), "Typical error (test MAE)": money(reg["SVR (classical)"]["mae"], 100)},
        ]), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# About tab
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About this app")
    st.markdown(f"""
**Data.** Ames Housing data (De Cock, 2011), {M['n_train']} training houses out of 1,445 after cleaning.
Sale prices of houses in Ames, Iowa (USA), sold 2006–2010.

**Models.** All trained on the same 60 / 20 / 20 split; every setting was chosen on the validation set and the test set
(289 houses) was used once. The estimate on the Predict tab comes from a neural network written from scratch in NumPy.
The range is calibrated on validation errors: on the test houses it contained the real price for
{M['err']['interval']['0.8']['test_coverage']:.0%} of them.
""")
    reg = M["ann_res"]["regression"]
    st.markdown("**Test results: price in dollars**")
    st.dataframe(pd.DataFrame([{"Model": k, "MAE": money(v["mae"], 100), "RMSE": money(v["rmse"], 100), "R²": round(v["r2"], 3)}
                               for k, v in reg.items()]), hide_index=True, width="stretch")
    st.markdown("**Test results: price class**")
    st.dataframe(pd.DataFrame([{"Model": k, "Accuracy": round(v["test accuracy"], 3)} for k, v in A.items()]),
                 hide_index=True, width="stretch")
    st.markdown("""
**Limitations: please read.**
- Only houses in **Ames, Iowa, 2006–2010**. Not valid for other cities, other countries (for example Pakistan) or today's prices.
- The data has **no location**: two identical houses in a cheap and an expensive area get the same estimate.
- The model **over-values the cheapest houses** (under $100,000) by about 23% on average, often old houses in poor condition,
  which the 8 inputs cannot describe.
- Outside the range of the training data the model still answers, but the number is a guess (see the warnings).
- Use it to learn how house features relate to price, not to set a real price or a loan.
""")
    st.markdown(f"Code, notebooks and report: [{REPO_URL}]({REPO_URL})  \n"
                "Parts of the code were written with the help of an AI assistant (see the README).")
