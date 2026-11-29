from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from reguflow_openmeteo_adapter import fetch_current_inputs
from reguflow_live_regulatory import build_live_aqi_features
from regulatory_state_live_features import build_regulatory_state_features
from reguflow_current_forecast import forecast_current
from reguflow_future_regulatory import forecast_future_regulatory

st.set_page_config(
    page_title="ReguFlow",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

GRAPH_DIR = (
    ROOT / "final_model_comparison_graphs"
    / "paper_final_six_models"
)

POLLUTANTS = [
    "PM2.5", "PM10", "NO2",
    "SO2", "CO", "Ozone"
]

HORIZONS = [1, 6, 12, 24]

GREEN = "#059669"

st.markdown("""
<style>
.stApp {
    background-color: #f8fafc;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}
[data-testid="stSidebar"] {
    background-color: #edf5f2;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
}
.aqi-card {
    background: white;
    border-radius: 15px;
    border: 1px solid #e2e8f0;
    padding: 20px;
    min-height: 210px;
    margin-bottom: 12px;
    box-shadow: 0 3px 12px #00000008;
}
.aqi-label {
    color: #64748b;
    font-size: 15px;
    font-weight: 600;
}
.aqi-number {
    font-size: 38px;
    font-weight: 750;
    line-height: 1.3;
}
.aqi-detail {
    color: #475569;
    font-size: 13px;
    margin-top: 6px;
}
</style>
""", unsafe_allow_html=True)


def category(aqi):

    if not np.isfinite(aqi):
        return "Unavailable", "#64748b"

    if aqi <= 50:
        return "Good", "#16a34a"
    if aqi <= 100:
        return "Satisfactory", "#65a30d"
    if aqi <= 200:
        return "Moderate", "#ca8a04"
    if aqi <= 300:
        return "Poor", "#ea580c"
    if aqi <= 400:
        return "Very Poor", "#dc2626"

    return "Severe", "#881337"



def aqi_card(label, row):

    aqi = float(row["AQI"])
    name, color = category(aqi)

    timestamp = pd.Timestamp(
        row["Timestamp"]
    ).strftime("%d %b, %I:%M %p")

    first = row.get(
        "Dominant_Pollutant", "Unavailable"
    )

    second = row.get(
        "Second_Dominant_Pollutant", "Unavailable"
    )

    st.markdown(f"""
    <div class="aqi-card"
         style="border-top:4px solid {color}">
        <div class="aqi-label">{label}</div>
        <div class="aqi-number"
             style="color:{color}">{aqi:.1f}</div>
        <div style="color:{color};font-weight:600">
            {name}
        </div>
        <div class="aqi-detail">
            Dominant: <b>{first}</b>
        </div>
        <div class="aqi-detail">
            Second: <b>{second}</b>
        </div>
        <div class="aqi-detail">
            {timestamp} IST
        </div>
    </div>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=900, show_spinner=False)
def load_pipeline():

    inputs = fetch_current_inputs()

    inputs = build_live_aqi_features(inputs)
    inputs = build_regulatory_state_features(inputs)

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            category=pd.errors.PerformanceWarning,
            message="DataFrame is highly fragmented.*"
        )

        predictions = forecast_current(inputs)

    future = forecast_future_regulatory(
        inputs, predictions
    )

    inputs = inputs.sort_values("Timestamp")
    future = future.sort_values("Timestamp")

    assert len(predictions) == 4

    assert set(predictions["Model"]) == {
        "ReguFlow"
    }

    assert set(predictions["Horizon_hours"]) == set(
        HORIZONS
    )

    assert np.isfinite(
        predictions[POLLUTANTS].to_numpy(dtype=float)
    ).all()

    selected = future[
        future["Horizon_hours"].isin(HORIZONS)
    ].sort_values("Horizon_hours")

    assert len(selected) == 4
    assert set(selected["Horizon_hours"]) == set(HORIZONS)

    assert np.isfinite(
        selected["AQI"].to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        float(inputs.iloc[-1]["AQI"])
    )

    return inputs, predictions, future


def chart(fig):

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=45, b=20),
        hovermode="closest",
        font=dict(size=13),
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def pollutant_column(df, pollutant):

    matches = [
        c for c in df.columns
        if c.startswith(pollutant + " (")
        and "__" not in c
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Unexpected columns for {pollutant}"
        )

    return matches[0]


def download(df, filename):

    st.download_button(
        label="Download " + filename,
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )






LABELS = ["Current", "1h", "6h", "12h", "24h"]

COLORS = [
    "#64748b",
    "#059669",
    "#059669",
    "#059669",
    "#059669"
]

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("ReguFlow")

    st.caption("Beyond a Single AQI Value")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "AQI Overview",
            "Pollutant Forecasting",
            "Regulatory State Analysis",
            "Same AQI, Different Conditions",
            "Research Evaluation"
        ]
    )

    st.divider()

    st.markdown("**Forecast location**")
    st.write("Vijayawada, Andhra Pradesh")

    st.caption("16.5062 N, 80.6480 E")

    if st.button(
        "Refresh live data",
        use_container_width=True
    ):
        load_pipeline.clear()

    st.caption("Source: Open-Meteo estimates")

    st.caption("Horizons: 1, 6, 12 and 24 hours")


st.title("ReguFlow")

st.markdown(
    "Forecasting Hidden Multi-Pollutant "
    "Regulatory States Beneath Future AQI"
)

# =====================================================
# RESEARCH EVALUATION - INDEPENDENT OF LIVE API
# =====================================================

if page == "Research Evaluation":

    st.subheader("Research evaluation")

    graphs = sorted(GRAPH_DIR.glob("*.png"))

    st.caption(
        "Historical research evaluations using a "
        "selected model subset. These are not an "
        "independent evaluation of the deployed "
        "checkpoints."
    )

    if not graphs:

        st.warning("Research graph folder is empty.")

    else:

        graph = st.selectbox(
            "Select evaluation graph",
            graphs,
            format_func=lambda p: (
                p.stem.replace("Graph_", "")
                .replace("_", " ")
            )
        )

        st.image(
            str(graph),
            use_container_width=True
        )

        st.download_button(
            "Download graph",
            data=graph.read_bytes(),
            file_name=graph.name,
            mime="image/png"
        )

    st.stop()


# =====================================================
# LIVE FORECASTING PIPELINE
# =====================================================

try:

    with st.spinner(
        "Retrieving data and generating forecasts..."
    ):

        inputs, predictions, future = load_pipeline()

except Exception as exc:

    st.error("Unable to complete forecasting pipeline.")

    with st.expander("Technical details"):
        st.exception(exc)

    st.stop()


latest = inputs.iloc[-1]

predictions = predictions.sort_values(
    "Horizon_hours"
)

selected = future[
    future["Horizon_hours"].isin(HORIZONS)
].sort_values("Horizon_hours")

states = pd.concat(
    [inputs.tail(1), selected],
    ignore_index=True
)

states["Horizon"] = LABELS

issue = pd.Timestamp(latest["Timestamp"])

now = pd.Timestamp.now(
    tz="Asia/Kolkata"
).tz_localize(None)

age = (now - issue).total_seconds() / 3600

st.caption(
    f"Vijayawada | Latest input: "
    f"{issue:%d %b %Y, %I:%M %p} IST"
)

if age > 2:

    st.warning(
        f"Input data is {age:.1f} hours old. "
        "Forecast horizons are relative to the "
        "displayed input timestamp."
    )

st.caption(
    "Experimental forecasts using Open-Meteo "
    "model estimates, not official CPCB measurements."
)

sub_cols = [
    pollutant_column(inputs, p) + "__subindex"
    for p in POLLUTANTS
]

# =====================================================
# PAGE 1: AQI OVERVIEW
# =====================================================

if page == "AQI Overview":

    st.subheader("Current & Future Air Quality")

    cards = st.columns(5)

    for i, (_, row) in enumerate(states.iterrows()):

        with cards[i]:

            aqi_card(LABELS[i], row)

    st.subheader("24-hour AQI outlook")

    fig = go.Figure()

    hist = inputs.tail(24)

    fig.add_trace(go.Scatter(
        x=hist["Timestamp"],
        y=hist["AQI"],
        mode="lines",
        name="Historical estimate",
        line=dict(color="#64748b", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=[issue] + future["Timestamp"].tolist(),
        y=[latest["AQI"]] + future["AQI"].tolist(),
        mode="lines",
        name="Forecast scenario",
        line=dict(
            color=GREEN,
            width=3,
            dash="dash"
        )
    ))

    fig.add_trace(go.Scatter(
        x=selected["Timestamp"],
        y=selected["AQI"],
        mode="markers",
        name="Forecast horizons",
        marker=dict(color=GREEN, size=11)
    ))

    for boundary in [50, 100, 200, 300, 400]:

        fig.add_hline(
            y=boundary,
            line_dash="dot",
            line_color="#cbd5e1"
        )

    fig.update_layout(
        yaxis_title="Air Quality Index",
        xaxis_title="Time (IST)",
        height=400
    )

    chart(fig)

    final = selected.iloc[-1]

    st.info(
        f"Over the next 24 hours, estimated AQI "
        f"changes from {latest['AQI']:.1f} to "
        f"{final['AQI']:.1f}. "
        f"The predicted dominant pollutant at "
        f"24 hours is {final['Dominant_Pollutant']}."
    )

    st.caption(
        "Intermediate hourly states are derived "
        "from interpolated concentration forecasts."
    )

    with st.expander("AQI category scale"):

        scale = st.columns(6)

        for col, (value, limits) in zip(
            scale,
            [
                (25, "0-50"),
                (75, "51-100"),
                (150, "101-200"),
                (250, "201-300"),
                (350, "301-400"),
                (450, "401-500")
            ]
        ):

            name, color = category(value)

            col.markdown(
                f'<b style="color:{color}">'
                f'{name}</b>',
                unsafe_allow_html=True
            )

            col.caption(limits)

    download(
        selected,
        "ReguFlow_Future_AQI.csv"
    )


# =====================================================
# PAGE 2: POLLUTANT FORECASTING
# =====================================================

elif page == "Pollutant Forecasting":

    st.subheader("Multi-pollutant forecasting")

    a, b = st.columns(2)

    pollutant = a.selectbox(
        "Select pollutant",
        POLLUTANTS
    )

    mode = b.radio(
        "Prediction type",
        ["Concentration", "Sub-index"],
        horizontal=True
    )

    col = pollutant_column(inputs, pollutant)

    if mode == "Concentration":

        unit = (
            "mg/m3" if pollutant == "CO"
            else "ug/m3"
        )

        values = [
            float(latest[col])
        ] + predictions[pollutant].tolist()

        ylabel = f"Concentration ({unit})"

    else:

        values = states[
            col + "__subindex"
        ].tolist()

        ylabel = "Pollutant sub-index"

    fig = go.Figure(go.Bar(
        x=LABELS,
        y=values,
        marker_color=COLORS,
        text=[
            f"{v:.2f}" if np.isfinite(v)
            else "Unavailable"
            for v in values
        ],
        textposition="outside",
        cliponaxis=False
    ))

    fig.update_layout(
        title=f"{pollutant} - {mode}",
        yaxis_title=ylabel,
        xaxis_title="Forecast horizon",
        height=380
    )

    if mode == "Sub-index":

        for boundary in [50, 100, 200, 300, 400]:

            if boundary <= max(
                [v for v in values if np.isfinite(v)]
                + [50]
            ) + 25:

                fig.add_hline(
                    y=boundary,
                    line_dash="dot",
                    line_color="#94a3b8"
                )

    chart(fig)

    st.subheader("All-pollutant sub-index patterns")

    matrix = states[sub_cols].to_numpy(
        dtype=float
    ).T

    table = pd.DataFrame(
        matrix,
        index=POLLUTANTS,
        columns=LABELS
    )

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=LABELS,
        y=POLLUTANTS,
        zmin=0,
        zmax=500,
        colorscale=[
            [0.0, "#16a34a"],
            [0.1, "#16a34a"],
            [0.10001, "#84cc16"],
            [0.2, "#84cc16"],
            [0.20001, "#eab308"],
            [0.4, "#eab308"],
            [0.40001, "#f97316"],
            [0.6, "#f97316"],
            [0.60001, "#dc2626"],
            [0.8, "#dc2626"],
            [0.80001, "#881337"],
            [1.0, "#881337"]
        ],
        text=np.round(matrix, 1),
        texttemplate="%{text}",
        colorbar=dict(title="Sub-index")
    ))

    fig.update_layout(
        height=350,
        xaxis_title="Forecast horizon"
    )

    chart(fig)

    st.caption(
        "Sub-indices are calculated from predicted "
        "pollutant concentrations using the project's "
        "regulatory calculation pipeline."
    )

    with st.expander("Complete forecast values"):

        concentration_table = pd.DataFrame({
            p: [
                latest[pollutant_column(inputs, p)]
            ] + predictions[p].tolist()
            for p in POLLUTANTS
        }, index=LABELS)

        st.markdown("**Concentrations**")

        st.caption(
            "CO: mg/m3; other pollutants: ug/m3."
        )

        st.dataframe(
            concentration_table.round(3),
            use_container_width=True
        )

        st.markdown("**Sub-indices**")

        st.dataframe(
            table.round(2),
            use_container_width=True
        )

        download(
            concentration_table.reset_index().rename(
                columns={"index": "Horizon"}
            ),
            "ReguFlow_Concentrations.csv"
        )

        download(
            table.reset_index().rename(
                columns={"index": "Pollutant"}
            ),
            "ReguFlow_Subindices.csv"
        )


# =====================================================
# PAGE 3: REGULATORY STATE ANALYSIS
# =====================================================

elif page == "Regulatory State Analysis":

    st.subheader("Hidden regulatory states")

    dominance = states[[
        "Horizon",
        "Dominant_Pollutant",
        "Second_Dominant_Pollutant",
        "Dominance_Gap",
        "Dominance_Stability_12h",
        "CoElevated_Count_Above_50",
        "CoElevated_Count_Above_100"
    ]].copy()

    dominance["Dominance_Stability_12h"] = (
        dominance["Dominance_Stability_12h"]
        * 100
    )

    dominance = dominance.rename(columns={
        "Dominant_Pollutant": "First dominant",
        "Second_Dominant_Pollutant": "Second dominant",
        "Dominance_Gap": "Dominance gap",
        "Dominance_Stability_12h": "Stability (%)",
        "CoElevated_Count_Above_50": "Above 50",
        "CoElevated_Count_Above_100": "Above 100"
    })

    near_tie_threshold = 10

    def classify_dominance(gap):

        if pd.isna(gap) or not np.isfinite(gap) or gap < 0:
            return "Unavailable"

        if np.isclose(gap, 0, atol=1e-8, rtol=0):
            return "Exact tie"

        if gap <= near_tie_threshold:
            return "Near-tie"

        return "Clear dominance"

    dominance["Near-tie status"] = (
        dominance["Dominance gap"]
        .apply(classify_dominance)
    )

    def highlight_dominance(value):

        colors = {
            "Exact tie": "background-color: #fee2e2; color: #991b1b",
            "Near-tie": "background-color: #fef3c7; color: #92400e",
            "Clear dominance": "background-color: #dcfce7; color: #166534",
            "Unavailable": "color: #64748b"
        }

        return colors.get(value, "")

    styled = dominance.round(2).style.map(
        highlight_dominance,
        subset=["Near-tie status"]
    )

    st.dataframe(
        styled,
        hide_index=True,
        use_container_width=True
    )

    competing = dominance[
        dominance["Near-tie status"].isin(
            ["Exact tie", "Near-tie"]
        )
    ]

    if not competing.empty:

        horizons = ", ".join(
            competing["Horizon"].astype(str)
        )

        st.warning(
            f"Closely competing dominant pollutants "
            f"identified at: {horizons}. "
            "Small sub-index changes may alter "
            "which pollutant becomes dominant."
        )

    else:

        st.caption(
            "No near-tie conditions identified "
            "among available states using the research threshold."
        )

    st.caption(
        "Near-tie condition: dominance gap between "
        "0 and 10 sub-index points (inclusive), "
        "consistent with the project's regulatory "
        "stress evaluation methodology."
    )

    st.caption(
        "Smaller dominance gaps indicate closer "
        "competition between the two leading pollutants."
    )

    horizon = st.selectbox(
        "Explore regulatory state",
        LABELS
    )

    row = states[
        states["Horizon"] == horizon
    ].iloc[0]

    tab1, tab2, tab3 = st.tabs([
        "Boundary Geometry",
        "Regulatory Dynamics",
        "Future Transitions"
    ])

    with tab1:

        a, b = st.columns(2)

        a.metric(
            "Nearest AQI boundary",
            f"{row['Nearest_AQI_Boundary']:.1f}"
        )

        b.metric(
            "Distance to boundary",
            f"{row['AQI_Boundary_Distance']:.1f}"
        )

        data = pd.DataFrame({
            "Pollutant": POLLUTANTS,
            "Boundary distance": [
                row.get(
                    p + "_Boundary_Distance",
                    np.nan
                )
                for p in POLLUTANTS
            ]
        })

        chart(px.bar(
            data,
            x="Pollutant",
            y="Boundary distance",
            text_auto=".1f",
            color_discrete_sequence=[GREEN],
            title=f"Boundary proximity - {horizon}"
        ))

        st.caption(
            "A smaller distance means the pollutant "
            "is closer to an AQI category boundary."
        )

    with tab2:

        features = {
            "Boundary velocity": "Boundary_Velocity",
            "Boundary flux": "Boundary_Flux",
            "Signed distance": "ReguFlow_Signed_Distance"
        }

        feature = st.selectbox(
            "Select regulatory feature",
            list(features)
        )

        data = pd.DataFrame({
            "Pollutant": POLLUTANTS,
            "Value": [
                row.get(
                    p + "_" + features[feature],
                    np.nan
                )
                for p in POLLUTANTS
            ]
        })

        a, b = st.columns(2)

        a.metric(
            "AQI boundary velocity",
            f"{row['AQI_Boundary_Velocity']:.3f}"
        )

        b.metric(
            "Competition flux",
            f"{row['ReguFlow_Competition_Flux']:.4f}"
        )

        chart(px.bar(
            data,
            x="Pollutant",
            y="Value",
            title=f"{feature} - {horizon}",
            color_discrete_sequence=[GREEN]
        ))

    with tab3:

        previous_category = category(
            float(latest["AQI"])
        )[0]

        previous_dominant = latest[
            "Dominant_Pollutant"
        ]

        events = []

        for _, r in future.iterrows():

            new_category = category(
                float(r["AQI"])
            )[0]

            new_dominant = r["Dominant_Pollutant"]

            if new_category != previous_category:

                events.append({
                    "Time": r["Timestamp"],
                    "Event": "AQI category change",
                    "From": previous_category,
                    "To": new_category
                })

            if new_dominant != previous_dominant:

                events.append({
                    "Time": r["Timestamp"],
                    "Event": "Dominant pollutant switch",
                    "From": previous_dominant,
                    "To": new_dominant
                })

            previous_category = new_category
            previous_dominant = new_dominant

        if events:

            st.dataframe(
                pd.DataFrame(events),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info(
                "No regulatory transitions predicted "
                "in the current scenario."
            )

        trend = st.selectbox(
            "Explore future regulatory trend",
            [
                "Dominance_Gap",
                "AQI_Boundary_Distance",
                "ReguFlow_Competition_Flux"
            ],
            format_func=lambda x: x.replace("_", " ")
        )

        chart(px.line(
            future,
            x="Timestamp",
            y=trend,
            markers=True,
            title=trend.replace("_", " "),
            color_discrete_sequence=[GREEN]
        ))

        st.caption(
            "Scenario-based transitions, not calibrated "
            "risk probabilities or official health alerts."
        )

    with st.expander("Advanced regulatory features"):

        from train_reguflow import REGULATORY_FEATURES

        names = [
            c for c in REGULATORY_FEATURES
            if not c.endswith("__is_missing")
        ]

        table = pd.DataFrame({
            "Feature": names,
            "Value": [
                row.get(name, np.nan)
                for name in names
            ]
        })

        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True
        )

        download(
            future,
            "ReguFlow_Regulatory_Scenario.csv"
        )


# =====================================================
# PAGE 4: SAME AQI, DIFFERENT CONDITIONS
# =====================================================

elif page == "Same AQI, Different Conditions":

    st.subheader(
        "Same AQI, Different Pollution Conditions"
    )

    st.caption(
        "Identify different pollutant compositions "
        "hidden beneath identical or similar AQI values."
    )

    history = inputs.copy()
    history["State_Source"] = "Historical estimate"

    scenario = future.copy()
    scenario["State_Source"] = "Future scenario"

    pool = pd.concat(
        [history, scenario],
        ignore_index=True
    )

    pool = pool.dropna(
        subset=[
            "AQI",
            "Dominant_Pollutant"
        ] + sub_cols
    ).reset_index(drop=True)

    a, b = st.columns(2)

    tolerance = a.slider(
        "Maximum AQI difference",
        0, 10, 0
    )

    scope = b.radio(
        "Comparison scope",
        [
            "Future and historical",
            "Future only"
        ]
    )

    with st.expander("Advanced matching criteria"):

        min_difference = st.slider(
            "Minimum mean sub-index difference",
            1, 50, 5
        )

        require_different = st.checkbox(
            "Require different dominant pollutants",
            value=False
        )

    future_ids = pool.index[
        pool["State_Source"] == "Future scenario"
    ].tolist()

    candidate_ids = (
        future_ids
        if scope == "Future only"
        else pool.index.tolist()
    )

    pairs = []

    for i in future_ids:

        x = pool.iloc[i]

        for j in candidate_ids:

            if i == j:
                continue

            if j in future_ids and j < i:
                continue

            y = pool.iloc[j]

            if x["Timestamp"] == y["Timestamp"]:
                continue

            diff = abs(
                float(x["AQI"]) - float(y["AQI"])
            )

            if diff > tolerance:
                continue

            if category(float(x["AQI"]))[0] != category(
                float(y["AQI"])
            )[0]:
                continue

            changed = (
                x["Dominant_Pollutant"]
                != y["Dominant_Pollutant"]
            )

            if require_different and not changed:
                continue

            composition = float(np.mean(
                np.abs(
                    x[sub_cols].to_numpy(dtype=float)
                    - y[sub_cols].to_numpy(dtype=float)
                )
            ))

            if composition < min_difference:
                continue

            pairs.append({
                "A": i,
                "B": j,
                "AQI_Difference": diff,
                "Composition_Difference": composition,
                "Dominant_Changed": changed
            })

    if not pairs:

        st.info(
            "No matching states found. Increase the "
            "AQI tolerance or adjust the advanced "
            "matching criteria."
        )

    else:

        matches = pd.DataFrame(pairs).sort_values(
            [
                "AQI_Difference",
                "Dominant_Changed",
                "Composition_Difference"
            ],
            ascending=[True, False, False]
        ).reset_index(drop=True)

        def pair_label(k):

            pair = matches.iloc[k]

            x = pool.iloc[int(pair["A"])]
            y = pool.iloc[int(pair["B"])]

            return (
                f"AQI {x['AQI']:.2f} vs "
                f"{y['AQI']:.2f} | "
                f"{x['Timestamp']:%d %b %H:%M} vs "
                f"{y['Timestamp']:%d %b %H:%M}"
            )

        chosen = st.selectbox(
            f"Select matching pair ({len(matches)} found)",
            matches.index.tolist(),
            format_func=pair_label
        )

        pair = matches.iloc[chosen]

        r1 = pool.iloc[int(pair["A"])]
        r2 = pool.iloc[int(pair["B"])]

        a, b = st.columns(2)

        with a:

            aqi_card("Condition A", r1)
            st.caption(r1["State_Source"])

        with b:

            aqi_card("Condition B", r2)
            st.caption(r2["State_Source"])

        comparison = pd.DataFrame({
            "Pollutant": POLLUTANTS,
            "Condition A": [
                float(r1[c]) for c in sub_cols
            ],
            "Condition B": [
                float(r2[c]) for c in sub_cols
            ]
        })

        chart(px.bar(
            comparison,
            x="Pollutant",
            y=["Condition A", "Condition B"],
            barmode="group",
            text_auto=".1f",
            title="Underlying pollutant composition",
            color_discrete_sequence=[
                GREEN, "#64748b"
            ]
        ))

        a, b, c = st.columns(3)

        a.metric(
            "AQI difference",
            f"{pair['AQI_Difference']:.2f}"
        )

        b.metric(
            "Mean sub-index difference",
            f"{pair['Composition_Difference']:.2f}"
        )

        c.metric(
            "Dominant pollutant changed",
            "Yes" if pair["Dominant_Changed"] else "No"
        )

        details = {
            "Dominance gap": "Dominance_Gap",
            "Dominance stability (0-1)":
                "Dominance_Stability_12h",
            "Subindices above 50":
                "CoElevated_Count_Above_50",
            "Subindices above 100":
                "CoElevated_Count_Above_100"
        }

        comparison_table = pd.DataFrame({
            "Regulatory indicator": list(details),
            "Condition A": [
                r1.get(c, np.nan)
                for c in details.values()
            ],
            "Condition B": [
                r2.get(c, np.nan)
                for c in details.values()
            ]
        })

        st.dataframe(
            comparison_table.round(3),
            hide_index=True,
            use_container_width=True
        )

        similarity = (
            "identical"
            if pair["AQI_Difference"] == 0
            else "similar"
        )

        st.info(
            f"These conditions have {similarity} AQI "
            f"values but their six pollutant sub-indices "
            f"differ by an average of "
            f"{pair['Composition_Difference']:.2f} points. "
            "A single AQI value therefore does not "
            "fully describe the pollution composition."
        )

        st.caption(
            "Intermediate future states are derived "
            "from interpolated forecasts. Matching "
            "thresholds are research criteria."
        )

        download(
            comparison,
            "ReguFlow_Similar_AQI_Comparison.csv"
        )


# =====================================================
# OPTIONAL TECHNICAL DETAILS
# =====================================================

with st.sidebar:

    with st.expander("Technical information"):

        checks = {
            "Four forecast horizons":
                len(predictions) == 4,

            "ReguFlow model":
                set(predictions["Model"]) == {"ReguFlow"},

            "Finite predictions":
                np.isfinite(
                    predictions[POLLUTANTS].to_numpy(
                        dtype=float
                    )
                ).all(),

            "Timestamp alignment":
                (
                    pd.to_datetime(
                        predictions["Target_Time"]
                    )
                    - pd.to_datetime(
                        predictions["Forecast_Issue_Time"]
                    )
                ).eq(
                    pd.to_timedelta(
                        predictions["Horizon_hours"],
                        unit="h"
                    )
                ).all(),

            "48-hour continuity":
                len(inputs) >= 48
                and inputs.tail(48)["Timestamp"]
                .diff().dropna()
                .eq(pd.Timedelta(hours=1)).all()
        }

        for name, passed in checks.items():

            st.write(
                f"{name}: "
                + ("PASS" if passed else "FAIL")
            )


st.divider()

st.caption(
    "ReguFlow | Multi-pollutant regulatory "
    "forecasting | Research prototype"
)

