# Deep-Learning-Project
---

# 🔋 Laptop Battery Health Predictor

This project is a **Machine Learning-based classification system** designed to predict the health status of laptop batteries based on usage patterns and hardware specifications. The system classifies battery health into four categories: **Excellent, Good, Fair, and Poor.**

## 🚀 Live Demo

You can access the live web interface hosted on **Hugging Face Spaces** here:

(https://huggingface.co/spaces/beyzanurcaglar/BatteryHealthAI)

## 🛠️ Tech Stack

* **Language:** Python 3.11
* **ML Framework:** Scikit-learn (Random Forest Classifier)
* **Data Handling:** Pandas & NumPy
* **Deployment:** Gradio (Web Interface)
* **Evaluation:** Matplotlib & Seaborn

## 📊 Project Architecture

The project follows a standard machine learning pipeline:

1. **Data Preprocessing:** Handling categorical variables using One-Hot Encoding and scaling numerical features with StandardScaler.
2. **Feature Engineering:** Deriving new metrics like `cycles_per_month` and `usage_score` to improve prediction accuracy.
3. **Model Training:** Training a **Random Forest** model with Hyperparameter Tuning (GridSearchCV) to achieve **90%+ Accuracy**.
4. **Deployment:** Serving the model through a **Gradio** web interface for real-time inference.

## 📈 Key Features

* **Accurate Predictions:** Utilizes ensemble learning for robust performance on tabular data.
* **Advanced Metrics:** Beyond raw data, the model analyzes "Usage Intensity" to provide deeper insights.
* **User-Friendly UI:** Simple radio buttons and numeric inputs for easy interaction.
* **Explainability:** Includes Feature Importance analysis to show which factors (like charging cycles or age) affect battery health the most.
