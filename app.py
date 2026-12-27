"""Gradio interface for the trained model."""

import gradio as gr
import joblib
import pandas as pd

from model import MODEL_PATH, add_features

# The form does not ask for these, so the app uses fixed values.
DEFAULTS = {
    "model_year": 2022,
    "usage_type": "Office",
    "daily_usage_hours": 6,
    "avg_charge_limit_percent": 100,
}

model = joblib.load(MODEL_PATH)


def predict(brand, os, cycles, age, overheating):
    if cycles is None or age is None or cycles < 0 or age < 1:
        raise gr.Error("Enter the charging cycles and a battery age of at least 1 month.")

    laptop = pd.DataFrame(
        [
            {
                **DEFAULTS,
                "brand": brand.strip(),
                "os": os,
                "charging_cycles": cycles,
                "battery_age_months": age,
                "overheating_issues": overheating,
            }
        ]
    )
    return model.predict(add_features(laptop))[0]


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Brand", placeholder="Apple, HP, Dell..."),
        gr.Radio(["Windows", "macOS"], label="Operating system", value="Windows"),
        gr.Number(label="Total charging cycles", value=100),
        gr.Number(label="Battery age (months)", value=12),
        gr.Radio(["No", "Yes"], label="Overheating issues?", value="No"),
    ],
    outputs=gr.Textbox(label="Predicted battery health"),
    title="Laptop Battery Health Predictor",
    description="Enter the laptop details to estimate its battery health.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
