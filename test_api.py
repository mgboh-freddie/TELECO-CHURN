import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_high_risk_customer():
    """Month-to-month, fiber optic, low tenure = likely to churn"""
    data = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0
    }
    
    response = requests.post(f"{BASE_URL}/predict_churn", json=data)
    print("=== HIGH RISK CUSTOMER ===")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    print()

def test_low_risk_customer():
    """Two-year contract, DSL, long tenure = loyal"""
    data = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 45.0,
        "TotalCharges": 2700.0
    }
    
    response = requests.post(f"{BASE_URL}/predict_churn", json=data)
    print("=== LOW RISK CUSTOMER ===")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    print()

if __name__ == "__main__":
    # Test health first
    health = requests.get(f"{BASE_URL}/health")
    print("=== HEALTH CHECK ===")
    print(json.dumps(health.json(), indent=2))
    print()
    
    test_high_risk_customer()
    test_low_risk_customer()