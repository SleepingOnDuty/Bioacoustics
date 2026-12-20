# biodiversity_analysis.py
# Calculates species richness, Shannon Diversity (H'), and Evenness (J').
# Important: detections only count vocal activity, NOT the actual number of birds.

import numpy as np
import pandas as pd

VOCAL_ACTIVITY_DISCLAIMER = (
    "These metrics reflect detected vocal activity, not true population abundance. "
    "One bird calling many times produces many detections, and quiet birds can be missed."
)


def compute_biodiversity_metrics(detections_df, species_col="common_name"):
    empty_table = pd.DataFrame(columns=["species", "detection_count", "relative_proportion"])
    empty_result = {
        "species_richness": 0,
        "total_detections": 0,
        "shannon_diversity_H": 0.0,
        "shannon_evenness_J": 0.0,
        "species_table": empty_table,
        "note": VOCAL_ACTIVITY_DISCLAIMER,
    }

    if detections_df is None or detections_df.empty or species_col not in detections_df.columns:
        return empty_result

    counts = detections_df[species_col].dropna().astype(str).str.strip().value_counts()
    counts = counts[counts.index != ""]
    if counts.empty:
        return empty_result

    total = int(counts.sum())
    richness = int(len(counts))
    proportions = counts.to_numpy(dtype=np.float64) / total

    # Shannon Diversity: H' = -sum(p_i * ln(p_i))
    nonzero = proportions[proportions > 0]
    shannon_h = float(-np.sum(nonzero * np.log(nonzero)))
    # Shannon Evenness: J' = H' / ln(S)
    shannon_j = float(shannon_h / np.log(richness)) if richness > 1 else 0.0

    table = pd.DataFrame({
        "species": counts.index.tolist(),
        "detection_count": counts.to_numpy(dtype=int).tolist(),
        "relative_proportion": np.round(proportions, 4).tolist(),
    })

    return {
        "species_richness": richness,
        "total_detections": total,
        "shannon_diversity_H": round(shannon_h, 4),
        "shannon_evenness_J": round(shannon_j, 4),
        "species_table": table,
        "note": VOCAL_ACTIVITY_DISCLAIMER,
    }
