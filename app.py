from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
import json
import shap
import os

app = Flask(__name__)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
FEATURES = joblib.load("features.pkl")

explainer = shap.TreeExplainer(model)

SHAP_DIR = "shap_outputs"
os.makedirs(SHAP_DIR, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = confidence = risk_score = None
    shap_labels = shap_values_js = None
    explanation_text = None
    feature_explanations = None
    force_plot_path = None

    if request.method == "POST":

        input_data = {f: float(request.form.get(f, 0)) for f in FEATURES}
        df = pd.DataFrame([input_data])
        df_scaled = scaler.transform(df)

        pred = model.predict(df_scaled)[0]
        proba = model.predict_proba(df_scaled)[0][pred]

        prediction = "Fake Account" if pred == 1 else "Genuine Account"
        confidence = round(proba * 100, 2)
        risk_score = confidence if pred == 1 else round(100 - confidence, 2)

        shap_values = explainer.shap_values(df_scaled)

        if isinstance(shap_values, list):
            shap_class = shap_values[pred][0]
        else:
            shap_class = shap_values[0]

        shap_class = np.array(shap_class).flatten()

        safe_len = min(len(shap_class), len(FEATURES))
        num_top_features = min(6, safe_len)
        idx = np.argsort(np.abs(shap_class[:safe_len]))[::-1][:num_top_features]
        idx = [int(i) for i in idx]

        shap_labels = json.dumps([FEATURES[i].replace("_", " ").title() for i in idx])
        shap_values_js = json.dumps([round(float(shap_class[i]), 4) for i in idx])

        feature_explanations = []
        for i in idx:
            impact = "increased" if shap_class[i] > 0 else "reduced"
            feature_explanations.append(
                f"<b>{FEATURES[i].replace('_',' ').title()}</b> {impact} the likelihood of being classified as "
                f"<b>{prediction.lower()}</b>."
            )

        SHAP_DIR = "static/shap"
        os.makedirs(SHAP_DIR, exist_ok=True)

        if isinstance(explainer.expected_value, (list, np.ndarray)):
            base_value = float(explainer.expected_value[pred])
        else:
            base_value = float(explainer.expected_value)

        shap_raw = np.array(shap_class, dtype=float).flatten()
        n_features = len(FEATURES)

        if shap_raw.shape[0] == 2 * n_features:
            shap_1d = shap_raw[n_features:] if pred == 1 else shap_raw[:n_features]
        else:
            shap_1d = shap_raw

        feature_values = df_scaled[0]

        assert len(shap_1d) == len(feature_values) == len(FEATURES)

        force_plot = shap.plots.force(
            base_value,
            shap_1d,
            feature_values,
            feature_names=FEATURES,
            matplotlib=False
        )

        force_plot_path = os.path.join(SHAP_DIR, "force_plot.html")
        shap.save_html(force_plot_path, force_plot)

        explanation_text = (
            f"The model predicts this account as <b>{prediction}</b> with "
            f"<b>{confidence}% confidence</b>. The decision is mainly driven by the most influential behavioral "
            f"features shown below."
        )

    return render_template(
        "index.html",
        features=FEATURES,
        prediction=prediction,
        confidence=confidence,
        risk_score=risk_score,
        shap_labels=shap_labels,
        shap_values=shap_values_js,
        explanation_text=explanation_text,
        feature_explanations=feature_explanations,
        force_plot_path=force_plot_path
    )


if __name__ == "__main__":
    app.run(debug=True)
