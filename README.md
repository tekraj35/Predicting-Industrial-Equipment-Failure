# Explainable Equipment Failure Prediction

Random Forest failure prediction on the AI4I 2020 dataset, with SHAP explanations for every prediction. Served through a Streamlit dashboard and a FastAPI service.

## Structure

```
notebook/          Colab notebook (analysis, training, SHAP evaluation) and the dataset
pdm/core.py        Feature engineering, input checks, prediction and SHAP factors
pdm/api.py         FastAPI service (/health, /predict, /predict/batch)
streamlit_app.py   Dashboard (single reading and batch CSV upload)
model/             Trained model and decision threshold exported by the notebook
data/              Sample CSV files for the batch upload
tests/             pytest tests (unit, model behaviour, API, dashboard)
```

## Run the notebook in Google Colab

1. Open https://colab.research.google.com and choose **File > Upload notebook**. Select `notebook/AI4I_Explainable_PdM_Tek.ipynb`.
2. Click the **Files** (folder) icon on the left, then **Upload to session storage**, and select `notebook/ai4i2020.csv`. Wait until the upload finishes.
3. Choose **Runtime > Run all**. The first code cell installs the required libraries (`shap`, `optuna`, `xgboost`, `seaborn`).
4. Wait for all cells to finish (about 10 minutes).
5. The results are saved in the `outputs` folder in the Files panel. To download a file, right-click it and choose **Download**. `final_model.joblib` and `final_model_info.json` are the files used in `model/`.

## Run the app locally

Requires Python 3.10 or later. Run all commands from this folder.

**1. Create and activate a virtual environment**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

**2. Install the requirements**

```bash
python -m pip install -r requirements.txt
```

**3. Run**

```bash
python -m streamlit run streamlit_app.py      # dashboard at http://localhost:8501
python -m uvicorn pdm.api:app --reload        # optional API, docs at http://127.0.0.1:8000/docs
python -m pytest -v --cov=pdm                 # tests
```

For batch prediction, upload `data/sample_readings.csv` in the dashboard.

**If you see `ModuleNotFoundError: No module named 'shap'`**, the virtual environment is not active or the requirements are not installed. Activate `.venv` (step 1) and run step 2 again.

## Data

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/601
