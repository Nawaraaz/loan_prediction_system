from explain_engine import explain_prediction
import json

sample_german = {
    "status_account": "A11",
    "month_duration": 12,
    "credit_history": "A34",
    "purpose": "A43",
    "credit_amount": 2000,
    "status_savings": "A61",
    "years_employment": "A73",
    "payment_to_income_ratio": 2,
    "status_and_sex": "A93",
    "secondary_obligor": "A101",
    "residence_since": 2,
    "collateral": "A121",
    "age": 35,
    "other_installment_plans": "A143",
    "housing": "A152",
    "n_credits": 1,
    "job": "A173",
    "n_guarantors": 1,
    "telephone": "A191",
    "is_foreign_worker": "A201"
}

result = explain_prediction(sample_german, "germancredit")

print("\n===== Explainable Prediction Output =====\n")
print(json.dumps(result, indent=4))