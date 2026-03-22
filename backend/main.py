import pandas as pd
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator, Field
import numpy as np
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["https://house-price-predictor-five.vercel.app", "http://localhost:3000", "http://localhost:3001"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"]
)
@app.get("/favicon.ico")
def favicon():
    return FileResponse("backend/favicon.ico")



class Schema(BaseModel):
    area_type: str = Field(..., min_length=1, description="Area cannot be blank")
    availability: int = Field(..., gt=0, description="year*12 + month's number (January: 1, February: 2, etc)")
    size: int = Field(..., gt= 0, description="Bedroom, hall and kitchen")
    total_sqft: float = Field(..., gt=0, description="Total square feet of the house")
    bath: int = Field(..., ge= 0, description="Number of bathrooms")
    balcony: int = Field(..., ge=0, description="Number of balconies")
    location: str = Field(..., min_length=1, description="Vicinity's name")

    @field_validator("availability", "size", "total_sqft")
    @classmethod
    def CantBeZero_or_less(cls, x):
        if x <= 0:
            raise ValueError(f"{x} can't be zero or less")
        return x
    @field_validator("bath", "balcony")
    @classmethod
    def CantBe_negative(cls, value):
        if value < 0:
            raise ValueError(f"{value} can't be negative")
        return value

artifacts = joblib.load("backend/models/artifacts.pkl")

model = artifacts["model"]
encoder = artifacts["encoder"]
loc_freq = artifacts["loc_freq"]
feature_columns = artifacts["feature_columns"]
medians = artifacts["medians"]

@app.post("/predict")
def predicting(raw_features: Schema):
    try:
        df = pd.DataFrame([raw_features.model_dump()])

        # --- OneHot Encoding ---
        encoded_area = encoder.transform(df[["area_type"]])
        encoded_df = pd.DataFrame(
            encoded_area,
            columns=encoder.get_feature_names_out(["area_type"]),
            index=df.index
        )
        df = pd.concat([df, encoded_df], axis=1)
        df.drop(columns=["area_type"], inplace=True)

        # --- Location encoding ---
        df['location'] = df['location'].str.lower().str.strip()
        df['location_frequencies'] = df['location'].map(loc_freq).fillna(0)
        df.drop(columns=["location"], inplace=True)

        # --- Feature Engineering ---
        df['bath_per_bhk'] = df['bath'] / df['size']
        df['balcony_per_size'] = df['balcony'] / df['size']
        df['is_large_house'] = (df['total_sqft'] >= 2000).astype(int)
        df['num_of_rooms'] = df['bath'] + df['balcony'] + df['size']
        df['log_total_sqft'] = np.log1p(df['total_sqft'])

        df['area_per_room'] = df['total_sqft'] / df['num_of_rooms']
        df['area_per_room'].replace([np.inf, -np.inf], np.nan, inplace=True)
        df['area_per_room'] = df['area_per_room'].fillna(medians["area_per_room"])

        # --- Global NaN handling (CRITICAL) ---
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(medians)

        # --- Ensure all columns exist ---
        for col in feature_columns:
            if col not in df:
                df[col] = 0

        # --- Column order ---
        df = df[feature_columns]

        prediction = model.predict(df)
        return {"prediction": float(prediction[0])}

    except Exception as e:
        return {"error": str(e)}




    
