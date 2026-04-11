"""
--- ELE302 Machine Learning - Coursework ---
File: main_run.py
Author: William N Santoso [220122212]

Implementation Details:
This script predicts household energy demand based on smart appliance
and weather data. The workflow executes three main tasks:
1. Data Cleaning: Pre-processing the raw 'household_energy_data.csv'.
2. Baseline Model: Training and evaluating a Multiple Linear Regression model.
3. Advanced Model: Training and evaluating an Artificial Neural Network (ANN).

External Toolboxes / Libraries Required:
- pandas: Data Loading, Cleaning, and Manipulation.
- numpy: Array and Numerical Operations.
- scikit-learn: Data Standardisation, Train/Test Splitting, and Linear Regression.
- torch (PyTorch): Constructing and Training the ANN.
- matplotlib & seaborn: Visualising Model Evaluation Metrics and Collinearity.

Environment Setup (Standard) -> Recommended to do w/ Virtual Environment
    `pip install pandas numpy scikit-learn torch matplotlib seaborn`
    `python main_run.py`

Environment Setup (Recommended):
To ensure maximum reproducibility, it is recommended to use 'Pixi' to manage
these dependencies. To install requirements and run the script:
    `pixi install`
    `pixi run main`
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def data_cleaning(filepath="household_energy_data.csv"):
    print("--- Starting Task 1: Data Cleaning & Pre-processing ---")

    # 1. Load the Dataset & Set Target Feature
    try:
        df = pd.read_csv(filepath)
        print(f"Original dataset shape: {df.shape}")
    except FileNotFoundError:
        print(
            f"Error: Could not find '{filepath}'. Ensure it is in the same directory."
        )
        return None, None

    target_col = "Energy RequestedFromGrid_kW_"

    # 2. Handle Missing Values
    # Check for NaNs and fill them w/ Median Value.
    missing_count = df.isna().sum().sum()
    if missing_count > 0:
        print(f"Found {missing_count} missing values. Imputing with column medians...")
        df = df.fillna(df.median(numeric_only=True))

    # 3. Handle Anomalies / Outliers
    # (e.g Energy consumption cannot be negative. We can bound or drop negative values.)
    # TODO: Finalise if Bounding / Dropping Negative Values is better
    if (df[target_col] < 0).any():
        print("Found negative target values. Capping at 0...")
        df.loc[df[target_col] < 0, target_col] = 0.0

    # 4. Feature Selection (Domain Knowledge Application)
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # TODO: Drop (Likely) Irrelevant Features
    # Example: X = X.drop(columns=['Irrelevant_Weather_Feature', 'ID_Column'])
    print(f"Selected {X.shape[1]} features for training.")

    # 5. Scaling and Bounding
    # Standardisation (Z-Score Scaling)
    # Ensures ALL Features have a Mean of 0 and Standard Deviation of 1.
    scaler = StandardScaler()

    # Store Scaled Features in `DataFrame` for Future Use
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    print("Task 1 Complete\n")
    print("-------------------------------------------------------\n\n")

    return X_scaled, y


def main():
    # Execute Task 1: Data Cleaning & Pre-Processing
    X_clean, y_clean = data_cleaning()

    if X_clean is not None:
        pass


if __name__ == "__main__":
    main()
