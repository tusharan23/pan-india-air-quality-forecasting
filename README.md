cat > README.md <<'EOF'
# Pan-India PM2.5 Air Quality Forecasting

An end-to-end machine learning project for forecasting PM2.5 concentration using historical air-quality, temporal, and pollutant features.

## Objective

Develop a machine learning pipeline to forecast daily PM2.5 concentration using historical air-quality observations and engineered temporal features.

## Approach

- Performed exploratory data analysis and handled missing pollutant values using interpolation and median-based imputation.
- Engineered temporal features along with 1, 3, and 7-day PM2.5 lag features and 3 and 7-day rolling averages.
- Compared Random Forest and XGBoost regression models using MAE, RMSE, and R².
- Deployed the final XGBoost model through an interactive Streamlit dashboard.

## Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 8.7802 | 14.9647 | 0.8576 |
| XGBoost | 9.2212 | 14.9222 | 0.8584 |

XGBoost was selected as the final model and integrated into the Streamlit prediction dashboard.

## Project Structure

```text
pan-india-air-quality-forecasting/
├── dashboard/
│   └── app.py
├── data/
│   ├── external/
│   ├── processed/
│   └── raw/
├── notebooks/
│   └── 01_eda.ipynb
├── outputs/
│   └── xgboost_pm25_model.pkl
├── src/
├── README.md
├── requirements.txt
└── .gitignore