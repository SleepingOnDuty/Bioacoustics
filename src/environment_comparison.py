# environment_comparison.py
# Compares 2 or more recordings using tables and simple Plotly bar charts.

import pandas as pd
import plotly.express as px


def build_comparison_table(records):
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def plot_indices_comparison(df):
    cols = [c for c in ["ADI", "AEI", "BI"] if c in df.columns]
    melted = df.melt(id_vars=["label"], value_vars=cols, var_name="Index", value_name="Value")
    fig = px.bar(
        melted,
        x="label",
        y="Value",
        color="Index",
        barmode="group",
        title="Ecoacoustic Indices (ADI, AEI, BI)",
        labels={"label": "Recording"},
    )
    fig.update_layout(height=380)
    return fig


def plot_energy_ratio_comparison(df):
    cols = [c for c in ["low_freq_ratio_50_1500", "bio_freq_ratio_2000_8000"] if c in df.columns]
    names = {
        "low_freq_ratio_50_1500": "50-1500 Hz (Low / Ambient)",
        "bio_freq_ratio_2000_8000": "2000-8000 Hz (Bird Band)",
    }
    melted = df.melt(id_vars=["label"], value_vars=cols, var_name="Band", value_name="Energy Ratio")
    melted["Band"] = melted["Band"].map(names)
    fig = px.bar(
        melted,
        x="label",
        y="Energy Ratio",
        color="Band",
        barmode="group",
        title="Frequency-Band Energy Ratios",
        labels={"label": "Recording"},
    )
    fig.update_layout(height=380, yaxis_range=[0, 1])
    return fig


def plot_biodiversity_comparison(df):
    cols = [c for c in ["species_richness", "shannon_diversity_H", "shannon_evenness_J"] if c in df.columns]
    melted = df.melt(id_vars=["label"], value_vars=cols, var_name="Metric", value_name="Value")
    fig = px.bar(
        melted,
        x="label",
        y="Value",
        color="Metric",
        barmode="group",
        title="Biodiversity Metrics (Vocal Activity)",
        labels={"label": "Recording"},
    )
    fig.update_layout(height=380)
    return fig
