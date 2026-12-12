# BankerEye

BankerEye estimates whether a customer will subscribe to a term deposit after a marketing call. A Streamlit dashboard connects to a Flask API for exploring the data, comparing models, scoring individual customers and uploading CSV batches.

The application trains logistic regression, a decision tree, k-nearest neighbors and a random forest. It excludes call duration because a caller only learns it after the call. The historical contact channel, day, month and campaign count may also be unknown when planning a campaign. Check their availability before using the scores for outreach.

## Run locally

Use Python 3.13 and run the commands from the project root. In PowerShell, create and activate a virtual environment.

```powershell
git clone https://github.com/yash5123/BankerEye.git
cd BankerEye
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

### Prepare the data and train

```sh
python scripts/reorganize_and_clean_datasets.py
python -m backend.services.train_models
```

The preparation script generates the dataset catalog, cleaned CSVs and stratified train/test splits. Training fits all four models, calibrates their probabilities and writes pipelines and evaluation metrics to `backend/saved_models/`. Run training again after changing the dataset or scikit-learn version.

### Start the API

```sh
python -m backend.app
```

Open [the health endpoint](http://127.0.0.1:5000/api/health) and check that `dataset_available` and `models_trained` are both true.

### Start the dashboard

In a second PowerShell terminal, return to the project root and run the following commands.

```powershell
.\.venv\Scripts\Activate.ps1
$env:STREAMLIT_API_BASE_URL = "http://127.0.0.1:5000"
python -m streamlit run frontend/streamlit_app.py
```

Open [BankerEye](http://localhost:8501). The explicit URL keeps requests on the local API when it restarts. Streamlit secrets take precedence over environment variables. See `.env.example` for backend settings.

## Score a customer

Submit a JSON object to `POST /api/predict/all` to compare all four models. The example uses the first record in the public dataset.

```python
import pandas as pd
import requests
from backend.config import DATA_RAW_PATH

row = pd.read_csv(DATA_RAW_PATH, sep=";", nrows=1)
features = row.drop(columns=["duration", "y"]).iloc[0].to_dict()
response = requests.post(
    "http://127.0.0.1:5000/api/predict/all",
    json=features,
    timeout=30,
)
response.raise_for_status()
print(response.json())
```

For batch scoring, upload a CSV with those same 15 feature columns through the dashboard. Use `GET /api/dataset/summary` for dataset statistics and `GET /api/models/compare` for evaluation metrics. The optional command `python benchmarks/load_test.py` benchmarks the Flask test client and writes `results/deployment_benchmark.json` locally.

## Dataset and attribution

The repository includes the original semicolon-delimited `bank-full.csv` (45,211 records), the smaller `bank.csv` sample and the `bank-names.txt` field guide in [the raw data folder](dataset/Data%20Cleaning%20%26%20Splitting/1_uci_bank_marketing_canonical/01_Raw_Data/). The target `y` records whether the customer subscribed.

Moro, S., Rita, P., and Cortez, P. (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository. The data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
