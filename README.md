# Building Occupancy & Energy Analytics

A Streamlit dashboard and machine-learning pipeline for monitoring building occupancy and forecasting power consumption. The project supports live telemetry from ThingSpeak and includes a built-in sample-data mode when no live data is available.

## Features

- Live and fallback dashboard telemetry
- Occupancy classification with a Random Forest model
- Power consumption forecasting with a Random Forest model
- Interactive temperature, humidity, light, power, and occupancy charts
- Daily and hourly energy comparisons
- Auto-refresh every 15 seconds
- Excel export for recent readings and hourly comparisons
- Streamlit UI with a neumorphic, soft-UI design
- Training visualizations and a final model metrics summary

## Project Structure

```text
.
|-- dashboard.py
|-- ml_model.py
|-- feeds.csv
|-- synthetic_data.csv
|-- models/
|   |-- occupancy_model.pkl
|   |-- occupancy_features.pkl
|   |-- power_model.pkl
|   `-- power_features.pkl
|-- analytics/
|   |-- confusion_matrix_occupancy.png
|   |-- error_distribution.png
|   |-- feature_importance_occupancy.png
|   |-- feature_importance_power.png
|   |-- final_summary.csv
|   |-- predicted_vs_actual.png
|   |-- prediction_distribution.png
|   `-- residuals.png
|-- Building_Occupancy_Energy_Analytics_Project_Report.docx
|-- repot.pdf
`-- re.docx
```

## Requirements

- Python 3.9 or newer
- ThingSpeak channel credentials, if live telemetry is required

Python packages used by the project:

```text
numpy
pandas
requests
joblib
streamlit
plotly
scikit-learn
openpyxl
```

## Installation

From the project directory:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas requests joblib streamlit plotly scikit-learn openpyxl
```

On Windows:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install numpy pandas requests joblib streamlit plotly scikit-learn openpyxl
```

A virtual environment named `venv` is already included in some project copies.

## Running the Dashboard

Activate the virtual environment and run:

```bash
streamlit run dashboard.py
```

The dashboard normally opens at `http://localhost:8501`.

If the ThingSpeak request fails or no records are returned, the application automatically switches to generated sample data.

## ThingSpeak Configuration

The dashboard fetches from the ThingSpeak API using the channel and read API key defined near the top of `dashboard.py`:

```python
CHANNEL_ID = "3511835"
READ_API = "7R61DWCCX2M3BNF8"
```

Replace these values with credentials for the target channel before deploying the application. For a public deployment, move the read API key to environment variables or Streamlit secrets rather than committing it to source control.

The dashboard expects up to eight ThingSpeak fields:

| Field | Dashboard name | Description |
|---|---|---|
| `field1` | `occupancy` | Occupancy state, 0 or 1 |
| `field2` | `temperature` | Temperature in Celsius |
| `field3` | `humidity` | Relative humidity percentage |
| `field4` | `ldr` | Light level |
| `field5` | `voltage1` | Voltage reading |
| `field6` | `current1` | Current reading |
| `field7` | `power` | Power in watts |
| `field8` | `energy_kwh` | Cumulative energy in kWh |

## Training the Models

Run the training pipeline from the project directory:

```bash
python ml_model.py
```

The pipeline searches for `thingspeak_data.csv`. If it is missing or contains fewer than 50 rows, it generates 2,000 synthetic rows for training.

For a real training dataset, create `thingspeak_data.csv` using the following columns:

```text
created_at,field1,field2,field3,field4,field5,field6,field7,field8
```

The pipeline:

1. Adds hour and day-of-week features.
2. Creates occupancy and power lag/rolling features.
3. Trains a Random Forest occupancy classifier.
4. Trains a Random Forest power forecaster.
5. Writes the two models and feature lists to `models/`.

## Machine Learning Outputs

The supplied model artifacts are:

| Artifact | Purpose |
|---|---|
| `occupancy_model.pkl` | Occupancy classification |
| `occupancy_features.pkl` | Feature list used by the occupancy model |
| `power_model.pkl` | Power consumption regression |
| `power_features.pkl` | Feature list used by the power model |

The included summary reports:

- Occupancy accuracy: 100.00%
- Occupancy precision: 1.0000
- Occupancy recall: 1.0000
- Occupancy F1: 1.0000
- Power MAE: 1.07 W
- Power RMSE: 1.83 W
- Power R-squared: 0.9990
- Power MAPE: 1.47%

These metrics reflect the supplied evaluation data and should be revalidated on fresh or real-world data.

## Data Files

- `synthetic_data.csv` contains a generated telemetry sample.
- `feeds.csv` contains a captured ThingSpeak-style feed snapshot.
- `analytics/final_summary.csv` contains the summarized evaluation metrics.
- The PNG files in `analytics/` provide the confusion matrix, feature importance, residual, error, and prediction plots.

## Dashboard Controls

The dashboard includes:

- Data-range selection
- Manual refresh
- 15-second auto-refresh
- Model predictions for occupancy and power
- Summary statistics
- Raw telemetry viewing
- Excel download for readings and hourly comparison data

## Troubleshooting

### Dashboard reports sample data

This is the fallback state. Check that the ThingSpeak channel ID and read API key are correct and that the API is reachable.

### Dashboard says no live data is available

Verify network access and confirm that the channel contains records with a valid `field7` power value.

### Streamlit cannot find the models

Run the app from the project directory or retrain the models:

```bash
python ml_model.py
```

Then confirm that all four `.pkl` files exist in `models/`.
