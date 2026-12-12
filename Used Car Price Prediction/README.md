# Used Car Price Predictor

A small web app that estimates the selling price of a used car. Enter the car's
details, click **Predict**, and get an estimated price in Bangladeshi taka (৳)
with a likely range. It is built with [Gradio](https://www.gradio.app/) and
scikit-learn.

## Features

- Simple one-page web interface
- Gradient boosting model trained on 301 used car listings
- Shows the model's accuracy (R² and average error) on held-out test data
- Prices shown in ৳ lakh and as a full amount

## Project structure

```
car-price-predictor/
├── app.py             # the whole app: data loading, model training, web page
├── data/
│   └── car_data.csv   # dataset
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

You need Python 3.9 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/car-price-predictor.git
cd car-price-predictor

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Then open the local link printed in the terminal (usually http://127.0.0.1:7860).

## How it works

1. `app.py` loads `data/car_data.csv` and drops the `Car_Name` column.
2. Numeric columns (`Year`, `Present_Price`, `Kms_Driven`) are scaled. Categorical
   columns (`Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`) are one-hot encoded.
3. A `GradientBoostingRegressor` is trained on 80% of the data (`random_state=42`).
   The remaining 20% is used to report R² and mean absolute error.
4. When you click **Predict**, your inputs go through the same pipeline and the
   result is converted to taka.

The training starts every time the app launches and takes about a second.

## Input fields

| Field | Meaning |
| --- | --- |
| Model year | Year the car was made (2003 to 2018 in the data) |
| Price when new | Showroom price of the car when new, in ৳ lakh |
| Kilometres driven | Total distance driven |
| Fuel type | Petrol, Diesel or CNG |
| Seller type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Previous owners | 0, 1 or 3 |

## Currency note

The dataset prices are in **Indian rupees (lakh)**. The app converts them to taka
with a fixed rate set at the top of the prediction section in `app.py`:

```python
INR_TO_BDT = 1.4  # approximate rate, change it to the current one
```

Update this value to the current exchange rate. The data comes from the Indian
market, so estimates for Bangladesh are only rough: import duties, taxes and local
demand make real prices different.

## Limitations

- Only 301 listings, so unusual cars get less reliable estimates.
- Model years outside 2003 to 2018 are not covered by the data.
- Car brand and model are not used by the prediction.
- It is a learning project, not a professional valuation.

## Data

The data looks like the popular CarDekho used car dataset shared on Kaggle. Check
the original source's license before redistributing the CSV.

## License

MIT, see [LICENSE](LICENSE).
