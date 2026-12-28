"""Explain a churn prediction in plain business words."""


def risk_level(probability: float) -> str:
    if probability >= 0.60:
        return "HIGH"
    if probability >= 0.35:
        return "MEDIUM"
    return "LOW"


def explain_customer(customer: dict) -> list[str]:
    reasons = []
    if customer["Contract"] == "Month-to-month":
        reasons.append("Month-to-month contract: customer can leave any time.")
    if customer["tenure"] <= 6:
        reasons.append("New customer (tenure 6 months or less): early churn risk is higher.")
    if customer["MonthlyCharges"] >= 80:
        reasons.append("High monthly charges: price pressure can push the customer away.")
    if customer["InternetService"] == "Fiber optic":
        reasons.append("Fiber optic customers churn more in this dataset.")
    if customer["TechSupport"] == "No":
        reasons.append("No tech support: problems may stay unresolved.")
    if customer["OnlineSecurity"] == "No":
        reasons.append("No online security add-on: lower engagement with services.")
    if customer["PaymentMethod"] == "Electronic check":
        reasons.append("Electronic check payment is linked with higher churn in this dataset.")
    if not reasons:
        reasons.append("No strong risk signals in the selected details.")
    return reasons


def retention_actions(level: str) -> list[str]:
    if level == "HIGH":
        return [
            "Call the customer and understand the problem.",
            "Offer a discount or a better plan.",
            "Offer a longer contract with a benefit.",
        ]
    if level == "MEDIUM":
        return [
            "Send a personalised offer.",
            "Check service quality and recent complaints.",
        ]
    return ["Keep normal engagement and service quality."]
