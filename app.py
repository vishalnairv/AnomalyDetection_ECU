import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data import get_ev_data
from model import train_anomaly_model

# setting up dashboard
st.set_page_config(page_title="EV ECU Anomaly Detector", layout="wide")

st.title("Electric Vehicle Battery Anomaly Detection")
st.write("This app read in public ECU telemetry and uses random forest approach to find weird spikes.")

with st.spinner("loading ECU data and model..."):
    df_raw = get_ev_data()
    df, model = train_anomaly_model(df_raw.copy())
    
# basic metrics
anomalies = df[df["anomaly"] == -1]
st.warning(f"Detected {len(anomalies)} anomalies in {len(df)} samples.")

st.subheader("Raw Data vs Anomalies")

# plot scatter
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i, feature in enumerate(["voltage", "current", "temperature"]):
    axs[i].plot(df["timestamp"], df[feature], color="blue", alpha=0.5, label="Normal")
    
    # put red dots on bad data
    axs[i].scatter(anomalies["timestamp"], anomalies[feature], color="red", label="Anomaly")
    axs[i].set_ylabel(feature)
    axs[i].legend(loc="upper right")
    
axs[-1].set_xlabel("Time")
plt.tight_layout()

st.pyplot(fig)

st.subheader("Raw Anomaly Data Table")
# show the scary stuff
st.dataframe(anomalies.sort_values(by="anomaly_score").head(50))
