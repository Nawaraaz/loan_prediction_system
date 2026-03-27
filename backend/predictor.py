import joblib
import pandas as pd
import shap


# LOAD BOTH MODELS
lending_model = joblib.load("loan_model_rf.pkl")
german_model = joblib.load("german_credit_model.pkl")

explainer_cache = {}


# SELECT MODEL
def get_model(dataset):

    if dataset == "lendingclub":
        return lending_model

    elif dataset == "germancredit":
        return german_model

    else:
        raise ValueError("Unknown dataset type")


# PREDICT FUNCTION
def predict_loan(data_dict, dataset):

    model_pipeline = get_model(dataset)

    preprocessor = model_pipeline.named_steps["preprocessor"]
    model = model_pipeline.named_steps["model"]

    df = pd.DataFrame([data_dict])

    prob = model_pipeline.predict_proba(df)[0][1]
    pred = model_pipeline.predict(df)[0]

    # transform for SHAP
    X_transformed = preprocessor.transform(df)

    # create SHAP explainer only once per model
    if dataset not in explainer_cache:
        explainer_cache[dataset] = shap.TreeExplainer(model)

    explainer = explainer_cache[dataset]

    shap_values = explainer(X_transformed)

    impacts = shap_values.values[0][:10].tolist()

    result = {
        "dataset": dataset,
        "risk_score": float(prob),
        "prediction": str(pred),
        "top_impacts": impacts
    }

    return result