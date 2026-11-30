import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset & select top 6 key diagnostic features for clean UI sliders
data = load_breast_cancer(as_frame=True)
features = [
    "mean radius", "mean texture", "mean perimeter",
    "mean area", "mean smoothness", "mean compactness"
]
X = data.frame[features]
y = data.target  # 0 = Malignant (High Risk), 1 = Benign (Low Risk)

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build and train ML pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])
pipeline.fit(X_train, y_train)

# 4. Evaluate and save model
preds = pipeline.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")
print(classification_report(y_test, preds, target_names=data.target_names))

joblib.dump({"pipeline": pipeline, "features": features, "stats": X.describe()}, "Projects/01-ML-Risk-Classifier/model.joblib")
print("Saved trained pipeline to Projects/01-ML-Risk-Classifier/model.joblib")
