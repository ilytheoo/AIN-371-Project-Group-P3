import pandas as pd
import numpy as np
import joblib

from database import engine

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (StandardScaler,LabelEncoder)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import (accuracy_score,precision_score,recall_score,
    f1_score,confusion_matrix,classification_report)

import matplotlib.pyplot as plt

try:

    query = """
        SELECT
            attendance_percentage,
            test_average,
            assignment_average,
            moodle_activity,
            missed_submissions,
            missed_test_days,
            risk_level
        FROM training_data;
    """

    df = pd.read_sql(query, engine)

    print("Database connected successfully.")
    print(f"Loaded {len(df)} student records.\n")

except Exception as e:

    print("Failed to load data from PostgreSQL.")
    print(e)
    exit()

#Display
print(df["risk_level"].value_counts())
print("First 5 rows")
print(df.head())
print("\n")

print("Dataset Information")
print(df.info())
print("\n")

print("Statistical Summary")
print(df.describe())
print("\n")

#check data

print("Checking for Missing Values")
missing = df.isnull().sum()
print(missing)

#remove duplicates

duplicates = df.duplicated().sum()
print("\n")
print(f"Duplicate rows: {duplicates}")

if duplicates > 0:
    df = df.drop_duplicates()

    print("Duplicate removed")

# Feature

X = df[["attendance_percentage", "test_average", "assignment_average", "moodle_activity",
        "missed_submissions", "missed_test_days"]]

y = df["risk_level"]

print("\n")
print("Features selected")

print(X.head())

# Encode target labels

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

print("\n")
print("Risk classes")

for i, label in enumerate(label_encoder.classes_):
    print(f"{label} => {i}")

# Save encoder

joblib.dump(label_encoder, 'models/label_encoder.pkl')

print("\n")
print("Label encoder saved.")

# Split and train data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\n")
print("Train samples", len(X_train))
print("Test samples", len(X_test))

#Feature scaling

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, 'models/scaler.pkl')

print("\n")
print("Scaler saved successfully")

print("\n")
print("Data preprocessing completed successfully.")
print("Ready to train machine learning models.")
print("=========================================")

#Machine learning models

result = {}

best_model = None
best_model_name = ""
best_high_risk_recall = 0

def evaluate_model(model, model_name):
    print(f"Trainning {model_name}")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions, average='weighted', zero_division=0)

    recall = recall_score(y_test, predictions, average='weighted', zero_division=0)
    recall_per_class = recall_score(y_test, predictions, average=None, zero_division=0)
    high_risk_recall = recall_per_class[0]

    f1 = f1_score(y_test, predictions, average='weighted', zero_division=0)

    cm = confusion_matrix(y_test, predictions)

    print("\n")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\n")
    print(f"Confusion Matrix")
    print(cm)

    print("\n")
    print(f"Classification Report")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_, zero_division=0))

    result[model_name] = {"accuracy": accuracy,"precision": precision,"recall": recall,"f1": f1,"model": model,"high_risk_recall":high_risk_recall}

# logistic regression

logistic_model = LogisticRegression(max_iter=1000, random_state=42)

evaluate_model(logistic_model, "Logistic Regression")

#Decision tree

decision_tree_model = DecisionTreeClassifier(random_state=42)

evaluate_model(decision_tree_model, "Decision Tree")

#Random forest

random_forest = RandomForestClassifier(n_estimators=200, random_state=42)

evaluate_model(random_forest, "Random Forest")

#Find best model

for model_name, values in result.items():
    print(f"Model {model_name} : {values['high_risk_recall']}")

    if(values['high_risk_recall'] > best_high_risk_recall):
        best_high_risk_recall = values['high_risk_recall']
        best_model = values['model']
        best_model_name = model_name

print("\n")
print(f"Best Model: {best_model}")
print(f"High-Risk Recall : {best_high_risk_recall}")

#save best model

print("\n")
print("Saving best model")

joblib.dump(best_model, 'models/best_model.pkl')

print("Model saved successfully")

#Feature importance

if hasattr(best_model, 'feature_importance_'):
    feature_names = X.columns
    importance = best_model.feature_importance_
    feature_importance = pd.DataFrame({"Feature": feature_names, "Importance": importance})

    feature_importance = feature_importance.sort_values(by='Importance', ascending=False)

    print("\n")
    print("Feature importance")
    print(feature_importance)

    plt.figure(figsize = (10,8))

    plt.bar(feature_importance["Feature"], feature_importance["Importance"])
    plt.title("Feature Importance")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("plots/feature_importance.png")
    plt.show()
    print("Feature importance graph saved")

#Confusion matrix

predictions = best_model.predict(X_test)
disp = ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=label_encoder.classes_, cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
plt.show()
print("Confusion matrix saved")

#save model information

summary = pd.DataFrame({"Model": [best_model_name],"High_Risk_Recall": [best_high_risk_recall]})

summary.to_csv("models/model_summary.csv", index=False)

print("Model summary saved")

# Final summary

print("\n")
print("TRAINING COMPLETE")

print(f"Best Model : {best_model_name}")
print(f"High-Risk Recall   : {best_high_risk_recall:.4f}")

print("\nFiles Generated")

print("----------------------------------------------")
print("models/model.pkl")
print("models/scaler.pkl")
print("models/label_encoder.pkl")
print("models/confusion_matrix.png")
print("models/feature_importance.png")
print("models/model_summary.csv")
print("----------------------------------------------")

print("Ready for prediction.")