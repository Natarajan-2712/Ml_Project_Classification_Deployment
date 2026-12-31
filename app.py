from pathlib import Path

import pandas as pd
import streamlit as st
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "weather_rain_data_20000_project.csv"

st.set_page_config(page_title="Weather Rain Prediction")
st.title("Weather Rain Prediction")


@st.cache_resource(show_spinner="Training the models...")
def train_models():
    """Run the same steps as the notebook, once per app start."""
    data = pd.read_csv(DATA_FILE)
    X = data.drop(columns=["class", data.columns[0]])
    y = data["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_bal, y_bal = RandomOverSampler(random_state=42).fit_resample(X_train_scaled, y_train)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    results = []
    for name, model in models.items():
        model.fit(X_bal, y_bal)
        predicted = model.predict(X_test_scaled)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision (rain)": precision_score(y_test, predicted, pos_label="rain"),
            "Recall (rain)": recall_score(y_test, predicted, pos_label="rain"),
            "F1 score (rain)": f1_score(y_test, predicted, pos_label="rain"),
        })
    comparison = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
    return models, scaler, comparison, X


if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE.name}. Add it next to app.py.")
    st.stop()

models, scaler, comparison, X = train_models()

st.subheader("Enter the weather readings")
model_name = st.selectbox("Model", list(models))

values = {}
columns = st.columns(3)
for i, feature in enumerate(X.columns):
    values[feature] = columns[i % 3].number_input(
        feature,
        min_value=float(X[feature].min()),
        max_value=float(X[feature].max()),
        value=float(X[feature].median()),
    )

if st.button("Predict", type="primary"):
    model = models[model_name]
    row = scaler.transform(pd.DataFrame([values]))
    if model.predict(row)[0] == "rain":
        st.success("Prediction: Rain")
    else:
        st.success("Prediction: No Rain")

st.subheader("Model comparison")
st.dataframe(comparison.round(4), hide_index=True)
