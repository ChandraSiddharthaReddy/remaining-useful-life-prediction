# Remaining Useful Life (RUL) Prediction

A beginner-friendly machine-learning project that estimates the **remaining useful life (RUL)** of an engine in operating cycles. It uses a Random Forest regression model.

## Dataset

The project supports the NASA C-MAPSS turbofan engine dataset (FD001).

1. Download the C-MAPSS dataset from the [NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository/).
2. Extract these three FD001 files into the same folder as `main.py`:
   - `train_FD001.txt`
   - `test_FD001.txt`
   - `RUL_FD001.txt`

If those files are not present, the script creates synthetic demonstration data. **Synthetic results are only for testing the code and are not evidence of real engine performance.**

## Run

Install Python 3.10 or later, then:

```bash
pip install -r requirements.txt
python main.py
```

## Output

- `rul_model.pkl` — trained model and feature names
- `rul_predictions.csv` — actual and predicted RUL for the test records
- `feature_importance.csv` — Random Forest feature importance

The script reports MAE, RMSE and R². RUL is measured in cycles, not calendar time.

## Method

1. Load the NASA FD001 training and test data.
2. Create training RUL labels from each training engine's final cycle.
3. Use the official FD001 RUL values as test targets.
4. Train a Random Forest regressor.
5. Evaluate predictions and save model/results.

## Limitations

This is an educational benchmark project. Performance depends on the dataset and evaluation setup. It must not be used by itself to make real aircraft maintenance or safety decisions. The model estimates cycles, not an exact date or guaranteed failure time.
