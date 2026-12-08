from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Engine Pulse")
st.title("Engine Pulse | Engine Maintenance")
st.caption("Remaining-life predictions for NASA FD001 test engines")

predictions_path = Path(__file__).with_name("predictions.csv")
predictions = pd.read_csv(predictions_path)

threshold = st.slider("Flag engines with this many cycles left or fewer", 5, 100, 20)

queue = predictions[["Engine", "Predicted cycles left", "Range low", "Range high"]].copy()
st.caption("Estimated ranges use errors from held-out engine histories.")
queue = queue.sort_values("Predicted cycles left")
flagged = queue["Predicted cycles left"] <= threshold
queue["Action"] = flagged.map({True: "Inspect first", False: "Monitor"})
cycles_until_threshold = (queue["Predicted cycles left"] - threshold).clip(lower=0)

queue["Inspection timing"] = [
    "Inspect now" if flagged_now else f"In about {cycles:.1f} cycles"
    for flagged_now, cycles in zip(flagged, cycles_until_threshold)
]
st.metric("Engines flagged for inspection", int(flagged.sum()))
st.subheader("Maintenance queue")
st.dataframe(queue, hide_index=True)
st.subheader("Engine sensor history")

sensor_columns = [f"Sensor {number}" for number in range(1, 22)]
history_columns = [
    "Engine", "Cycle", "Setting 1", "Setting 2", "Setting 3",
    *sensor_columns,
]

history_path = Path(__file__).resolve().parent / "data" / "test_FD001.txt"
history = pd.read_csv(history_path, sep=r"\s+", header=None, names=history_columns)

engine = st.selectbox("Select an engine", queue["Engine"].tolist())
sensor = st.selectbox("Select a sensor", sensor_columns, index=1)

engine_history = history.loc[history["Engine"] == engine].sort_values("Cycle")
if engine_history.empty:
    st.warning("No sensor history found for this engine.")
else:
    cycles_left = queue.loc[
        queue["Engine"] == engine, "Predicted cycles left"
    ].iloc[0]
    st.metric("Predicted cycles remaining", f"{cycles_left:.1f}")

    chart_data = engine_history.set_index("Cycle")[[sensor]].rename(
        columns={sensor: "Recorded reading"}
    )
    chart_data["10-cycle moving average"] = (
        chart_data["Recorded reading"].rolling(window=10, min_periods=1).mean()
    )
    st.line_chart(chart_data)
st.subheader("Engine replay")

replay_path = Path(__file__).resolve().with_name("replay_predictions.csv")
replay = pd.read_csv(replay_path)
engine_replay = replay.loc[replay["engine_id"] == engine].sort_values("cycle")

cycle = st.select_slider(
    "Replay up to operating cycle",
    options=engine_replay["cycle"].tolist(),
    key=f"replay_cycle_{engine}",
)

visible = engine_replay.loc[engine_replay["cycle"] <= cycle].copy()
remaining = visible["predicted_rul"].iloc[-1]

st.metric("Predicted cycles remaining", f"{remaining:.1f}")

if remaining <= threshold:
    st.warning(f"Inspect Engine {engine}.")
else:
    st.success(f"Monitor Engine {engine}.")

visible["Inspection threshold"] = threshold
st.line_chart(visible.set_index("cycle")[["predicted_rul", "Inspection threshold"]])

visible["Health index"] = (
    100 * visible["predicted_rul"] / (visible["cycle"] + visible["predicted_rul"])
)
st.metric("Engine health index", f"{visible['Health index'].iloc[-1]:.1f} / 100")
st.line_chart(visible.set_index("cycle")[["Health index"]])