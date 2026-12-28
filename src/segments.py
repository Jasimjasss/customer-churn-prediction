"""Realistic customer examples and segment helpers for the dashboard."""

EXAMPLE_CUSTOMERS = {
    "Aisha — new fiber customer, high bill, no support": {
        "tenure": 2, "MonthlyCharges": 95.0, "TotalCharges": 190.0,
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    },
    "Ravi — loyal two-year DSL customer": {
        "tenure": 60, "MonthlyCharges": 45.0, "TotalCharges": 2700.0,
        "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
    },
    "Meera — family bundle, one-year contract": {
        "tenure": 24, "MonthlyCharges": 85.0, "TotalCharges": 2040.0,
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "One year", "PaperlessBilling": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
    },
    "Kumar — senior citizen, basic phone only": {
        "tenure": 36, "MonthlyCharges": 25.0, "TotalCharges": 900.0,
        "gender": "Male", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "No",
        "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service", "TechSupport": "No internet service",
        "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
        "Contract": "One year", "PaperlessBilling": "No",
        "PaymentMethod": "Mailed check",
    },
}


def tenure_band(months: int) -> str:
    if months <= 12:
        return "0-12 months"
    if months <= 24:
        return "13-24 months"
    if months <= 48:
        return "25-48 months"
    return "49+ months"
