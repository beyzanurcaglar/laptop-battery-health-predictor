# Laptop Battery Health Predictor

A machine learning project that predicts a laptop's battery health as **Excellent, Good, Fair or Poor** from its usage and hardware details. It uses a Random Forest classifier and a Gradio web interface.

[Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/beyzanurcaglar/BatteryHealthAI). It may take a moment to start.

![Web interface with a sample prediction](docs/images/app.png)

## Results

The dataset has only 50 laptops, so a single test split of 10 laptops is not reliable. The model is evaluated with 5-fold cross-validation repeated 10 times:

| Model | Accuracy |
| --- | --- |
| Random Forest | **0.80** (0.74 to 0.86 across repeats) |
| Always predicting the most common class | 0.32 |

Most mistakes are between neighbouring classes, such as Excellent and Good. The number of charging cycles is the most important feature.

| Confusion matrix | Feature importance |
| :---: | :---: |
| <img src="docs/images/confusion_matrix.png" width="400" alt="Confusion matrix"> | <img src="docs/images/feature_importance.png" width="400" alt="Top 10 feature importances"> |

## How it works

1. **Features:** `cycles_per_month` and `usage_score` are calculated from the raw data.
2. **Preprocessing:** numeric columns are scaled and categorical columns are one-hot encoded.
3. **Model:** a Random Forest with 200 trees and balanced class weights.
4. **Interface:** a Gradio form sends the laptop details to the saved model.

## Getting started

You need Python 3.11 or later.

```bash
git clone https://github.com/beyzanurcaglar/laptop-battery-health-predictor.git
cd laptop-battery-health-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

To evaluate and retrain the model:

```bash
python train.py
```

## Project structure

```
├── app.py         Gradio interface
├── train.py       Evaluation, training and figures
├── model.py       Features and model definition
├── data/          Dataset
└── docs/images/   Figures used in this README
```

## Limitations

- The dataset is very small, so the results may not apply to other laptops.
- The web form does not ask for every feature. It assumes a 2022 model used for office work 6 hours a day and charged to 100%.

## Dataset

[Laptop Battery Health and Usage Dataset](https://www.kaggle.com/datasets/prince7489/laptop-battery-health-and-usage-dataset) from Kaggle.
