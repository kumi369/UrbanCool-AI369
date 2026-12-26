# UrbanCool AI: Uttarakhand Urban Heat Island and Green Advisor

A Streamlit app that studies land surface temperature (LST) across 45 cities in all 13 districts of Uttarakhand, using NASA MODIS and SRTM satellite data. MCA (AI & Data Science) project.

## Features

- **Predict UHI**: predict surface temperature for a city from greenery, elevation and month
- **Heat Zones**: classify a city as Cool, Moderate, High Heat or Extreme Heat
- **Green Advisor**: estimate how more tree cover could change the temperature
- **Uttarakhand Map**: city-wise temperature map and yearly trend
- **Model & SHAP**: model comparison and feature importance
- **History**: saves predictions in a local SQLite database, with CSV download

## Results

Measured with city-wise GroupKFold cross-validation on 34,933 rows.

| Regression model | R2 | RMSE (C) | MAE (C) |
|---|---|---|---|
| CatBoost | 0.856 | 2.578 | 1.995 |
| LightGBM | 0.849 | 2.643 | 2.039 |
| XGBoost | 0.848 | 2.654 | 2.056 |
| Random Forest | 0.838 | 2.730 | 2.111 |

| Classification model | Accuracy | F1 score |
|---|---|---|
| SVM | 79.98% | 79.55% |
| XGBoost | 79.80% | 79.69% |
| Random Forest | 79.53% | 79.21% |

## Setup

Developed with Python 3.13.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included, so the app runs without retraining.

## Retraining (optional)

```bash
python process_nasa_data.py
python train_models.py
python train_advanced.py
```

`train_models.py` saves the Random Forest regressor uncompressed (about 115 MB), which is over GitHub's 100 MB limit. Compress it before committing.

## Data

- MOD11A2 v061: land surface temperature
- MOD13Q1 v061: NDVI and EVI (greenery)
- SRTMGL1_NC v003: elevation

The raw NASA files are in `raw_nasa/` and the processed dataset is `data/uttarakhand_uhi.csv`.

## Limitations

The Green Advisor output is a model estimate, not a measured cooling effect.
