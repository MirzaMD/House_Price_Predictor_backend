import torch 
import pandas as pd
from backend.model import HousePriceModel
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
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

device = 'cuda' if torch.cuda.is_available() else 'cpu'

num_imp = joblib.load("backend/models/price_num_imp.joblib")
cat_imp = joblib.load("backend/models/price_cat_imp.joblib")
scaler = joblib.load("backend/models/price_scaler.joblib")
ct = joblib.load("backend/models/price_ct.joblib")

in_vals: int = scaler.mean_.shape[0]

model: HousePriceModel = HousePriceModel(in_vals= in_vals)
model.load_state_dict(torch.load("backend/model.pth", map_location=device))
model.to(device)
model.eval()

@app.post("/predict_price")
def predicting(raw_features: dict):
    try:
        df = pd.DataFrame([raw_features])

        num_cols = num_imp.feature_names_in_
        cat_cols = cat_imp.feature_names_in_

        df[num_cols] = num_imp.transform(df[num_cols])
        df[cat_cols] = cat_imp.transform(df[cat_cols])

        X = ct.transform(df)
        if hasattr(X, "toarray"):
            X = X.toarray()

        X = scaler.transform(X)

        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.inference_mode():
            preds = model(X_tensor).numpy()

        return {"predicted_price": float(preds[0])}

    except Exception as e:
        print("PREDICTION ERROR:", repr(e))
        raise

