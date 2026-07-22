# House Price Data Preprocessing

A small utility that loads, inspects, and cleans a housing dataset (`HousePricePrediction.csv`).

## What this project does
- Loads `HousePricePrediction.csv` into a pandas DataFrame.
- Performs basic data inspection: prints the first rows, dataset shape, data types, and summary statistics.
- Handles missing values: fills numeric columns with the column mean and categorical columns with the mode.
- Removes duplicate rows and drops an `Id` column if present.
- Encodes categorical variables using one-hot encoding (`pd.get_dummies`).
- Prints the final processed dataset preview.

## How it works
Run the script `assignment.py`. The script executes the preprocessing steps and prints progress and results to the console. It does not perform model training or evaluation.

## Files
- `assignment.py` — preprocessing script that performs the steps described above.
- `HousePricePrediction.csv` — dataset used by the script.
- `py/` — optional folder for helper modules (if present).

## Requirements
- Python 3.8 or newer
- pandas, numpy

