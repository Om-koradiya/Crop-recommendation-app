# Crop Recommendation System

A data-driven crop recommendation system that predicts the most suitable crop to cultivate based on geographical and seasonal factors. Built with an XGBoost classifier trained on a government agricultural dataset from [data.gov.in](https://data.gov.in), and deployed as an interactive web app using Streamlit.

**[Live App](https://crop-recommendation-app-spdmt.streamlit.app/)**

## Features

- **Crop Recommender** — Select state, district, season, and land area to get top-3 crop predictions with confidence scores
- **Data Exploration** — Interactive visualizations of the training dataset with key statistics and distributions
- **Model Comparison** — Trained and evaluated XGBoost, Random Forest, and Extra Trees classifiers with cross-validation

## Tech Stack

- **ML/Data**: Python, XGBoost, scikit-learn, pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Web App**: Streamlit
- **Dataset**: Indian agricultural production data (state-wise, season-wise, district-level)

## Project Structure

```
├── app.py                  # Streamlit web application
├── training.py             # Model training pipeline
├── cleaning.py             # Data preprocessing and cleaning
├── APY.csv                 # Raw agricultural dataset
├── cleaned_agricultural_data.csv
├── crop_model.pkl          # Trained XGBoost model
├── encoders.pkl            # Label encoders
├── scaler.pkl              # Feature scaler
├── model_metadata.pkl      # Feature columns and metadata
├── plots/                  # EDA and model performance plots
└── requirements.txt
```

## How It Works

1. **Data Preprocessing** — Handles missing values, encodes categorical features (state, district, season), and engineers new features like productivity ratio and area/yield categories
2. **Model Training** — Compares three classifiers (XGBoost, Random Forest, Extra Trees) using accuracy and weighted F1-score, selects the best performer
3. **Prediction** — Takes user inputs (location, season, land area), applies the same preprocessing, and returns the top-3 recommended crops with confidence scores

## Setup

```bash
git clone https://github.com/Om-koradiya/Crop-recommendation-app.git
cd Crop-recommendation-app
pip install -r requirements.txt
```

**Run the app:**
```bash
streamlit run app.py
```

**Retrain the model (optional):**
```bash
python training.py
```

## Screenshots

### Crop Recommender
![Model Performance](plots/model_performance.png)

### Feature Importance
![Feature Importance](plots/feature_importance.png)

## License

MIT
