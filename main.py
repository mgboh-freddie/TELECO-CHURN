from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
from pydantic import BaseModel, Field

app = FastAPI(title="Telecom Churn Prediction API", version="1.0")

#loading the model
try:
    package = joblib.load('telecom_churn_model.pkl')
    model = package['model']
    scaler = package['scaler']
    threshold = package['threshold']
    features = package['features']
    num_cols = package['numerical_cols']
    cat_cols = package['categorical_cols']

except Exception as e:
    print(f"Error loading model: {e}")
    model = None

#input data schema
class CustomerData(BaseModel):
    gender: str = Field(..., pattern="^(Male|Female)$")#pattern to ensure only valid values are accepted
    SeniorCitizen: int = Field(..., ge=0, le=1) #ge and le to ensure only 0 or 1 is accepted
    Partner: str = Field(..., pattern="^(Yes|No)$")
    Dependents: str = Field(..., pattern="^(Yes|No)$")
    tenure: int = Field(..., ge=0, le=100) #assuming tenure cannot be negative or more than 100 months
    PhoneService: str = Field(..., pattern="^(Yes|No)$")
    MultipleLines: str = Field(..., pattern="^(Yes|No|No phone service)$")
    InternetService: str = Field(..., pattern="^(DSL|Fiber optic|No)$")
    OnlineSecurity: str = Field(..., pattern="^(Yes|No|No internet service)$")
    OnlineBackup: str = Field(..., pattern="^(Yes|No|No internet service)$")
    DeviceProtection: str = Field(..., pattern="^(Yes|No|No internet service)$")
    TechSupport: str = Field(..., pattern="^(Yes|No|No internet service)$")
    StreamingTV: str = Field(..., pattern="^(Yes|No|No internet service)$")
    StreamingMovies: str = Field(..., pattern="^(Yes|No|No internet service)$")
    Contract: str = Field(..., pattern="^(Month-to-month|One year|Two year)$")
    PaperlessBilling: str = Field(..., pattern="^(Yes|No)$")
    PaymentMethod: str = Field(..., pattern="^(Electronic check|Mailed check|Bank transfer \(automatic\)|Credit card (automatic))$")
    MonthlyCharges: float = Field(..., ge=0) #assuming monthly charges cannot be negative
    TotalCharges: float = Field(..., ge=0) #assuming total charges cannot be negative

def preprocess_input(data: CustomerData):
    input_df = {
        'gender': [data.gender],
        'SeniorCitizen': [data.SeniorCitizen],
        'Partner': [data.Partner],
        'Dependents': [data.Dependents],
        'tenure': [data.tenure],
        'PhoneService': [data.PhoneService],
        'MultipleLines': [data.MultipleLines],
        'InternetService': [data.InternetService],
        'OnlineSecurity': [data.OnlineSecurity],
        'OnlineBackup': [data.OnlineBackup],
        'DeviceProtection': [data.DeviceProtection],
        'TechSupport': [data.TechSupport],
        'StreamingTV': [data.StreamingTV],
        'StreamingMovies': [data.StreamingMovies],
        'Contract': [data.Contract],
        'PaperlessBilling': [data.PaperlessBilling],
        'PaymentMethod': [data.PaymentMethod],
        'MonthlyCharges': [data.MonthlyCharges],
        'TotalCharges': [data.TotalCharges]
    }
    input_df = pd.DataFrame(input_df)
    # Ensure all expected features are present
    df_encoded = pd.get_dummies(input_df, columns=cat_cols)
    for col in features:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[features] #reorder columns to match training data
    df_encoded[num_cols] = scaler.transform(df_encoded[num_cols]) #scale numerical features
    return df_encoded.values

@app.get("/")
def root():
    return {"message": "Welcome to the Telecom Churn Prediction API. Use the /predict endpoint to get churn predictions."}

@app.get("/health")
def health_check():
    return {"status": "healthy",
            "model_loaded": model is not None,
            "best_threshold": threshold}

@app.post("/predict_churn")
def predict_churn(data: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    try:
        input_data = preprocess_input(data)
        proba = model.predict_proba(input_data)[0][1] #probability of churn
        prediction = int(proba >= threshold) #1 for churn, 0 for no churn
        if proba >= 0.55:
            risk = "High risk of churn"
            action = "Recommend immediate retention efforts"
        elif proba >= 0.30:
            risk = "Moderate risk of churn"
            action = "Recommend targeted marketing campaigns"
        else:
            risk = "Low risk of churn"
            action = "Recommend standard customer engagement"
        return {"churn_probability": round(float(proba),3), 
                "churn_prediction": prediction,
                "will_churn": bool(prediction),
                "risk_level": risk, 
                "recommended_action": action,
                "model_threshold": threshold}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing input: {e}")