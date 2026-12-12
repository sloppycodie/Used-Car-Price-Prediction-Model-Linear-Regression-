"""Simple used car price predictor. Run: pip install gradio scikit-learn pandas && python app.py"""
from pathlib import Path

import gradio as gr
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- Load data (looks next to this file, then in ../data) ----
HERE = Path(__file__).parent
paths = [HERE / "car_data.csv", HERE / "car data.csv",
         HERE.parent / "data" / "car data.csv", HERE.parent / "data" / "car_data.csv"]
csv = next((p for p in paths if p.exists()), None)
if csv is None:
    raise FileNotFoundError("Put car_data.csv next to app.py or in ../data/")
df = pd.read_csv(csv)

# ---- Train the model (same steps as the notebook) ----
X = df.drop(columns=["Selling_Price", "Car_Name"])
y = df["Selling_Price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_cols = ["Year", "Present_Price", "Kms_Driven"]
cat_cols = ["Fuel_Type", "Seller_Type", "Transmission", "Owner"]

model = Pipeline([
    ("preprocessing", ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])),
    ("regression", GradientBoostingRegressor(random_state=42)),
])
model.fit(X_train, y_train)

pred_test = model.predict(X_test)
r2 = r2_score(y_test, pred_test)
mae = mean_absolute_error(y_test, pred_test)


# ---- Currency: the dataset is in Indian rupees (lakh). We show Bangladeshi taka. ----
INR_TO_BDT = 1.4  # approximate rate, change it to the current one


# ---- Prediction ----
def predict(year, present_price_bdt, kms, fuel, seller, transmission, owner):
    row = pd.DataFrame([{
        "Year": year, "Present_Price": present_price_bdt / INR_TO_BDT, "Kms_Driven": kms,
        "Fuel_Type": fuel, "Seller_Type": seller,
        "Transmission": transmission, "Owner": owner,
    }])
    price = max(float(model.predict(row)[0]), 0) * INR_TO_BDT
    err = mae * INR_TO_BDT
    return (f"## Estimated price: ৳{price:.2f} lakh (about ৳{price * 100000:,.0f})\n"
            f"Likely range: ৳{max(price - err, 0):.2f} to ৳{price + err:.2f} lakh")


# ---- Web page ----
with gr.Blocks(title="Used Car Price Predictor") as demo:
    gr.Markdown("# Used Car Price Predictor\n"
                "Enter the car details and click **Predict**. Prices are in Bangladeshi taka (৳), in lakh.")

    with gr.Row():
        with gr.Column():
            year = gr.Slider(2003, 2018, value=2014, step=1, label="Model year")
            present_price = gr.Number(value=9, label="Price when new (৳ lakh)")
            kms = gr.Number(value=40000, label="Kilometres driven")
            fuel = gr.Radio(["Petrol", "Diesel", "CNG"], value="Petrol", label="Fuel type")
            seller = gr.Radio(["Dealer", "Individual"], value="Dealer", label="Seller type")
            transmission = gr.Radio(["Manual", "Automatic"], value="Manual", label="Transmission")
            owner = gr.Radio([0, 1, 3], value=0, label="Previous owners")
            button = gr.Button("Predict", variant="primary")
        with gr.Column():
            result = gr.Markdown("Your estimate will appear here.")
            gr.Markdown(f"Model accuracy on test data: R² = {r2:.2f}, "
                        f"average error = ৳{mae * INR_TO_BDT:.2f} lakh.")

    button.click(predict, [year, present_price, kms, fuel, seller, transmission, owner], result)

demo.launch()