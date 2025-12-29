#model

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def get_pipeline():
    categorical_features = ['brand', 'os', 'usage_type', 'overheating_issues']
    numeric_features = [
        'model_year', 'daily_usage_hours', 'charging_cycles', 
        'avg_charge_limit_percent', 'battery_age_months', 
        'cycles_per_month', 'usage_score'
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'))
    ])
    
    return model


#train 

#train

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

def categorize_health(health):
    if health > 90: return 'Excellent'
    elif health > 80: return 'Good'
    elif health > 70: return 'Fair'
    else: return 'Poor'

def train_model():
    # Load and preprocess data
    df = pd.read_csv('laptop_battery_health_usage.csv')
    
    # Feature Engineering
    df['cycles_per_month'] = df['charging_cycles'] / df['battery_age_months']
    df['usage_score'] = df['daily_usage_hours'] * df['battery_age_months']
    df['health_category'] = df['battery_health_percent'].apply(categorize_health)

    # Define Features and Target
    X = df.drop(columns=['device_id', 'battery_health_percent', 'performance_rating', 'health_category'])
    y = df['health_category']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    # Initialize and train pipeline (Ensure get_pipeline() is defined in your notebook)
    pipeline = get_pipeline()
    pipeline.fit(X_train, y_train)

    # Save model
    model_filename = 'battery_classification_model.joblib'
    joblib.dump(pipeline, model_filename)
    
    # Predictions and Metrics
    y_pred = pipeline.predict(X_test)
    print(f"Model trained and saved. Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print("--- Classification Report ---")
    print(classification_report(y_test, y_pred))

    # Visualization: Confusion Matrix
    plt.figure(figsize=(8, 6))
    labels = ['Excellent', 'Good', 'Fair', 'Poor']
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

    # Visualization: Feature Importance
    classifier = pipeline.named_steps['classifier']
    preprocessor = pipeline.named_steps['preprocessor']
    
    # Get feature names after one-hot encoding
    cat_features = list(preprocessor.named_transformers_['cat'].get_feature_names_out())
    num_features = ['model_year', 'daily_usage_hours', 'charging_cycles', 'avg_charge_limit_percent', 'battery_age_months', 'cycles_per_month', 'usage_score']
    all_features = num_features + cat_features

    importances = classifier.feature_importances_
    feat_data = pd.Series(importances, index=all_features).sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    feat_data.head(10).plot(kind='barh', color='skyblue')
    plt.title('Top 10 Feature Importances')
    plt.xlabel('Importance Score')
    plt.gca().invert_yaxis()
    plt.show()

if __name__ == "__main__":
    train_model()

#serve
import gradio as gr
import joblib
import pandas as pd

# Load the trained model
try:
    model = joblib.load('battery_classification_model.joblib')
except:
    model = None

def predict_battery(brand, os, cycles, age, overheating):
    if model is None:
        return "Error: Model file not found!"
    
    # Feature Engineering (To match the model's training features)
    cycles_per_month = float(cycles) / float(age) if float(age) > 0 else 0
    usage_score = 6 * float(age)  # Assuming 6 hours daily usage as default
    
    # Create input DataFrame
    data = {
        "brand": brand,
        "model_year": 2022,  # Default value
        "os": os,
        "usage_type": "Office", # Default value
        "daily_usage_hours": 6,  # Default value
        "charging_cycles": int(cycles),
        "avg_charge_limit_percent": 100,
        "battery_age_months": int(age),
        "overheating_issues": overheating,
        "cycles_per_month": cycles_per_month,
        "usage_score": usage_score
    }
    
    input_df = pd.DataFrame([data])
    prediction = model.predict(input_df)[0]
    
    return f"Predicted Battery Status: {prediction}"

# Gradio Interface Design
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔋 Laptop Battery Health Predictor")
    gr.Markdown("Enter the device specifications below to analyze the battery health status.")
    
    with gr.Row():
        with gr.Column():
            brand = gr.Textbox(label="Brand Name", placeholder="e.g. Apple, HP, Dell...")
            # Radio buttons for OS and Overheating
            os = gr.Radio(choices=["Windows", "macOS"], label="Operating System", value="Windows")
            cycles = gr.Number(label="Total Charging Cycles", value=100)
            age = gr.Number(label="Battery Age (Months)", value=12)
            overheating = gr.Radio(choices=["No", "Yes"], label="Overheating Issues?", value="No")
            
            submit_btn = gr.Button("Analyze Health Status", variant="primary")
            
        with gr.Column():
            output = gr.Textbox(label="Prediction Result", interactive=False)

    # Link button click to the prediction function
    submit_btn.click(
        fn=predict_battery, 
        inputs=[brand, os, cycles, age, overheating], 
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()