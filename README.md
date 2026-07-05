# OptiCrop — Smart Agricultural Production Optimization Engine

A machine learning–powered crop recommendation system. Farmers, researchers,
or policymakers enter soil and climate readings — Nitrogen (N), Phosphorous
(P), Potassium (K), temperature, humidity, pH, and rainfall — and OptiCrop
recommends the crop best suited to those conditions.

## Project Structure

```
opticrop/
├── app.py                     # Flask backend (routes, validation, prediction)
├── train_model.py             # End-to-end training script (run this first)
├── requirements.txt
├── data/
│   └── Crop_recommendation.csv    # 2,200 samples, 22 crops, 7 features
├── models/                    # Generated after running train_model.py
│   ├── crop_model.pkl              # Best model (Random Forest)
│   ├── scaler.pkl                  # StandardScaler fitted on training data
│   ├── label_encoder.pkl           # Encodes/decodes crop names
│   ├── model_comparison_results.csv
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── crop_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix_best_model.png
├── notebooks/
│   └── OptiCrop_Model_Development.ipynb   # Exploratory / notebook version
├── templates/
│   ├── base.html
│   ├── index.html              # Input form
│   ├── result.html             # Prediction result
│   └── about.html
└── static/css/style.css
```

## Setup

1. Create and activate a virtual environment (Python 3.10+):
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 1. Train the model

Run this once to preprocess the data, train & compare KNN / Logistic
Regression / Decision Tree / Random Forest, run K-Means for exploratory
clustering, and save the best model to `models/crop_model.pkl`:

```bash
python train_model.py
```

This also writes EDA plots and a model comparison chart into `models/`.

Alternatively, open `notebooks/OptiCrop_Model_Development.ipynb` in Jupyter
to walk through the same pipeline interactively.

## 2. Run the web app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser. Enter the seven soil
and climate readings and submit to get a crop recommendation with a
confidence score.

## Model Performance (on this dataset)

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Random Forest       | 0.9955   | 0.9957    | 0.9955 | 0.9955   |
| Decision Tree       | 0.9795   | 0.9806    | 0.9795 | 0.9794   |
| KNN                 | 0.9795   | 0.9804    | 0.9795 | 0.9793   |
| Logistic Regression | 0.9727   | 0.9740    | 0.9727 | 0.9725   |

Random Forest was selected and deployed as the production model. K-Means
clustering (22 clusters) was additionally run as an unsupervised exploration
of which crops share similar soil/climate profiles — informative for
research use cases, though the supervised Random Forest model is used for
the actual deployed recommendations since ground-truth labels are available.

## Notes on Input Validation

`app.py` validates that all seven fields are present and numeric, and that
each falls within a realistic range (e.g. pH 0–14, humidity 0–100%). Invalid
submissions redisplay the form with a clear error message instead of
crashing.

## Extending the Project

- Swap `Crop_recommendation.csv` for a region-specific dataset to specialize
  recommendations.
- Add authentication and a history log if deploying for multiple farmers.
- Containerize with Docker and swap the Flask dev server for Gunicorn for
  production deployment.
