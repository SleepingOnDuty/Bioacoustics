# Makes a CSV summary or PDF report for the recording using fpdf2.

from datetime import datetime

import pandas as pd
from fpdf import FPDF

SCIENTIFIC_LIMITATIONS = [
    "Acoustic detections measure vocal activity, NOT true population abundance.",
    "Silence is never treated as disturbance; it may just be quiet time or low mic gain.",
    "ADI, AEI, and BI can be raised by rain, wind, insects, or traffic noise.",
    "BirdNET results depend on pretrained species coverage and confidence threshold.",
    "Custom ML accuracy depends on how balanced and realistic the training dataset is.",
    "Low-frequency (50-1500 Hz) energy overlaps both wind/water and human noise.",
]


def _clean_text(val):
    # fpdf's built-in Helvetica font doesn't handle smart quotes or long dashes
    text = str(val).replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return text.encode("latin-1", errors="replace").decode("latin-1")


class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 8, "Bioacoustics Environmental Report", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_font("Helvetica", "I", 8)
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        self.cell(0, 5, f"Generated: {now} | CBSE Class 11 AI (Code 843)", new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def generate_summary_csv(recording_info, indices=None, biodiversity=None, noise=None, ml_prediction=None):
    row = dict(recording_info)
    if indices:
        for k, v in indices.items():
            row[f"index_{k}"] = v
    if biodiversity:
        for k in ["species_richness", "total_detections", "shannon_diversity_H", "shannon_evenness_J"]:
            if k in biodiversity:
                row[f"bio_{k}"] = biodiversity[k]
    if noise:
        for k in ["overall_rms", "background_rms_p10", "dynamic_range_db", "low_freq_ratio_50_1500", "bio_freq_ratio_2000_8000", "is_silent"]:
            if k in noise:
                row[f"noise_{k}"] = noise[k]
    if ml_prediction:
        row["ml_predicted_label"] = ml_prediction.get("predicted_label", "")
        row["ml_model_name"] = ml_prediction.get("model_name", "")
    return pd.DataFrame([row]).to_csv(index=False)


def generate_pdf_report(recording_info, detections_df=None, indices=None, biodiversity=None, noise=None, ml_prediction=None, comparison_df=None):
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def add_heading(title):
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(225, 238, 230)
        pdf.cell(0, 7, _clean_text(title), new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 9.5)

    add_heading("1. Recording Info")
    for k, v in recording_info.items():
        pdf.cell(0, 5.5, _clean_text(f"- {k}: {v}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    if indices or noise:
        add_heading("2. Acoustic Indices & Noise")
        if indices:
            pdf.cell(
                0, 5.5,
                _clean_text(f"ADI: {indices.get('ADI')} | AEI: {indices.get('AEI')} | BI: {indices.get('BI')}"),
                new_x="LMARGIN", new_y="NEXT",
            )
        if noise:
            pdf.cell(
                0, 5.5,
                _clean_text(f"Overall RMS: {noise.get('overall_rms', 0):.6f} | Background RMS (p10): {noise.get('background_rms_p10', 0):.6f} | Dynamic Range: {noise.get('dynamic_range_db')} dB"),
                new_x="LMARGIN", new_y="NEXT",
            )
            pdf.cell(
                0, 5.5,
                _clean_text(f"50-1500 Hz Ratio: {noise.get('low_freq_ratio_50_1500')} | 2000-8000 Hz Ratio: {noise.get('bio_freq_ratio_2000_8000')}"),
                new_x="LMARGIN", new_y="NEXT",
            )
            if noise.get("interpretation"):
                pdf.multi_cell(0, 5, _clean_text(f"Note: {noise['interpretation']}"))
        pdf.ln(2)

    if biodiversity:
        add_heading("3. Biodiversity Metrics (Vocal Activity)")
        pdf.cell(
            0, 5.5,
            _clean_text(
                f"Species Richness: {biodiversity.get('species_richness', 0)} | "
                f"Detections: {biodiversity.get('total_detections', 0)} | "
                f"Shannon H': {biodiversity.get('shannon_diversity_H', 0)} | "
                f"Evenness J': {biodiversity.get('shannon_evenness_J', 0)}"
            ),
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.ln(1)

    if detections_df is not None and not detections_df.empty:
        add_heading("4. BirdNET Detections (First 20)")
        for _, row in detections_df.head(20).iterrows():
            line = f"{row.get('common_name')} ({row.get('start_sec')}-{row.get('end_sec')}s) conf={row.get('confidence')}"
            pdf.cell(0, 5, _clean_text(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    if ml_prediction:
        add_heading("5. Custom ML Prediction")
        pdf.cell(
            0, 5.5,
            _clean_text(f"Model: {ml_prediction.get('model_name')} | Predicted: {ml_prediction.get('predicted_label')}"),
            new_x="LMARGIN", new_y="NEXT",
        )
        probs = ml_prediction.get("probabilities", {})
        if probs:
            text = ", ".join(f"{k}: {v:.2f}" for k, v in probs.items())
            pdf.multi_cell(0, 5, _clean_text(f"Probabilities: {text}"))
        pdf.ln(2)

    if comparison_df is not None and not comparison_df.empty:
        add_heading("6. Environment Comparison")
        for _, row in comparison_df.head(15).iterrows():
            line = f"{row.get('label')} ({row.get('environment_type')}) | ADI={row.get('ADI')} AEI={row.get('AEI')} BI={row.get('BI')}"
            pdf.cell(0, 5, _clean_text(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    add_heading("Scientific Limitations")
    for item in SCIENTIFIC_LIMITATIONS:
        pdf.multi_cell(0, 4.8, _clean_text(f"- {item}"))

    return bytes(pdf.output())
