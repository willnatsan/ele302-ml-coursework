"""
--- ELE302 Machine Learning - Coursework ---
File: main_run.py
Author: William N Santoso [220122212]

Implementation Details:
This script predicts household energy demand based on smart appliance
and weather data. The workflow executes three main tasks:

1. Data Pre-Processing & Cleaning
2. Baseline Model Building & Evaluation (Linear Regression):
3. Advanced Model Building & Evaluation (Artifical Neural Network)

External Toolboxes / Libraries Required:
- pandas: Data Loading, Cleaning, One-Hot Encoding, and Manipulation.
- numpy: Array and Numerical Operations.
- scikit-learn: Data Standardisation, Cross-Validation, and Ridge Regression.
- torch (PyTorch): Constructing and Training the ANN.
- matplotlib & seaborn: Visualising Model Evaluation Metrics and Data Distributions.
- statsmodels: Generating Detailed Inferential Statistics and Summaries.

Environment Setup (Standard) -> Recommended to do w/ Virtual Environment
    `python -m venv venv/`
    `source venv/bin/activate`
    `pip install pyyaml typeguard pandas numpy scikit-learn torch matplotlib seaborn statsmodels`
    `python main_run.py`

Environment Setup (Recommended):
To ensure maximum reproducibility, it is recommended to use 'Pixi' to manage
these dependencies. To install requirements and run the script:
    `pixi install`
    `pixi run main`
"""

import os
import random
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import statsmodels.api as sm


def set_seeds(seed=42):
    """
    Seed all sources of randomness to guarantee reproducible results across runs.

    Four independent RNG sources must each be seeded:
      - Python's built-in `random` module (used by some sklearn utilities)
      - NumPy (used heavily by pandas, sklearn, and data splitting)
      - PyTorch CPU (controls weight initialisation and dropout)
      - PYTHONHASHSEED (controls Python's hash randomisation, which affects
        dict/set ordering and can indirectly influence data pipelines)

    For GPU training, cuDNN is additionally forced into deterministic mode.
    Note that deterministic cuDNN can reduce throughput slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Disable auto-tuning and force deterministic convolution algorithms.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"--- Random Seeds Set to {seed} for Reproducibility ---\n\n")


def data_cleaning(filepath="household_energy_data.csv"):
    """
    Load the raw dataset, apply cleaning steps, encode categoricals, and
    return the feature matrix X and target vector y ready for modelling.

    Cleaning steps applied (in order):
      1. Replace infinities with NaN so they are handled uniformly.
      2. Clip humidity to [0, 1] — values above 1.0 are physically impossible
         for a relative-humidity fraction.
      3. Cap extreme outliers in selected appliance/weather columns at the
         99.9th percentile to dampen the influence of sensor spikes without
         discarding the rows entirely.
      4. Clip the target to a minimum of 0 kW — negative grid demand is not
         physically meaningful in this context.
      5. Mean-impute any remaining NaN values.
      6. One-hot encode the WeatherIcon categorical column.
      7. Drop features identified as low-signal or redundant during EDA
         (see `cols_to_drop` below).

    Returns:
        X (pd.DataFrame): Feature matrix with all numeric, cleaned columns.
        y (pd.Series):    Target — energy requested from grid in kW.
    """
    print("--- Starting Task 1: Data Cleaning & Pre-processing ---")

    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: `{filepath}` not in Current Directory.")
        return None, None

    target_col = "EnergyRequestedFromGrid_kW_"

    # Infinities cannot be imputed or scaled meaningfully; convert to NaN first.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Humidity is a ratio in [0, 1]; any value >1.0 indicates a sensor error.
    if (df["humidity"] > 1.0).any():
        df["humidity"] = df["humidity"].clip(upper=1.0)

    # These columns showed heavy right-skew / isolated spikes in EDA.
    # Capping at the 99.9th percentile preserves the bulk of the distribution
    # while preventing extreme values from distorting model training.
    col_with_outliers = [
        "GarageDoor_kW_",
        "HomeOffice_kW_",
        "VentilationAndAC_kW_",
        "visibility",
    ]

    for col in col_with_outliers:
        cap_val = df[col].quantile(0.999)
        df[col] = df[col].clip(upper=cap_val)

    # Energy demand cannot be negative; clip any such artefacts to zero.
    if (df[target_col] < 0).any():
        df[target_col] = df[target_col].clip(lower=0.0)

    # Impute remaining NaNs with the column mean. Only triggered if NaNs exist
    # (after the infinity replacement above), avoiding unnecessary computation.
    missing_count = df.isna().sum().sum()
    if missing_count > 0:
        df = df.fillna(df.mean(numeric_only=True))

    print("Applying One-Hot Encoding to Categorical Data...")
    if "WeatherIcon" in df.columns:
        # drop_first=True drops one dummy per group to avoid the dummy variable
        # trap (perfect multicollinearity between the encoded columns).
        df = pd.get_dummies(df, columns=["WeatherIcon"], drop_first=True, dtype=int)

    y = df[target_col]

    # Columns removed from the feature set:
    #   - target_col:      The label — must not be an input feature.
    #   - RadonLevel_Bqm3: Near-zero variance; negligible predictive signal.
    #   - pressure:        High correlation with other weather features (redundant).
    #   - windBearing:     No meaningful linear relationship to energy demand.
    #   - visibility:      No meaningful linear relationship to energy demand.
    #   - Solar_kW_:       Explicitly told to not account for by brief
    cols_to_drop = [
        target_col,
        "RadonLevel_Bqm3",
        "pressure",
        "windBearing",
        "visibility",
        "Solar_kW_",
    ]
    X = df.drop(columns=cols_to_drop)

    print("--- Task 1 Complete ---\n\n")
    return X, y


def linear_regression(X, y, enable_plots=False):
    """
    Build and evaluate a Ridge Regression baseline model.

    Ridge (L2-regularised OLS) is chosen over plain OLS because the dataset
    contains correlated features. The L2 penalty shrinks coefficients of
    correlated predictors toward each other, producing a more stable and
    generalisable solution without eliminating features entirely.

    Workflow:
      1. Train/test split (80/20).
      2. Standardise features to zero mean and unit variance.
      3. Drop any features with pairwise correlation above 0.85.
      4. Select the best regularisation strength (alpha) via RidgeCV.
      5. Evaluate with 5-fold cross-validation and on the held-out test set.
      6. Produce an OLS inferential statistics summary for coefficient analysis.

    Returns:
        X_train_scaled, X_test_scaled (pd.DataFrame): Scaled feature splits,
            passed downstream to the ANN so both models use identical splits.
        y_train, y_test (pd.Series): Corresponding target splits.
    """
    print("--- Starting Task 2: Baseline Regularised Regression ---")

    # 1. Train / Test Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(
        f"Data Split: {len(X_train_raw)} Training Samples (80%), {len(X_test_raw)} Testing Samples (20%)."
    )

    # 2. Standardisation
    # The scaler is FIT on training data only, then APPLIED to the test set.
    # Fitting on the full dataset would leak test-set statistics into training,
    # inflating performance estimates.
    print("Applying StandardScaler...")
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_raw), columns=X_train_raw.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_raw), columns=X_test_raw.columns
    )

    # 3. Collinearity Check
    # Highly correlated feature pairs inflate coefficient variance and make
    # OLS summaries unreliable. The 0.85 threshold is a common practical
    # cutoff: aggressive enough to catch strong multicollinearity while
    # retaining features that are only moderately correlated.
    print("Checking for Feature Collinearity...")
    corr_matrix = X_train_scaled.corr()

    if enable_plots:
        os.makedirs("plots", exist_ok=True)
        # Mask the upper triangle to avoid duplicating each pair in the heatmap.
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=False,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
        )
        plt.title("Feature Correlation Matrix (Lower Triangle)")
        plt.tight_layout()
        plt.savefig("plots/correlation_heatmap.png")
        plt.show()

    # Inspect only the upper triangle to avoid counting each pair twice.
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column].abs() > 0.85)
    ]

    if to_drop:
        print(f"Dropping Highly Collinear Features: {to_drop}")
        X_train_scaled = X_train_scaled.drop(columns=to_drop)
        X_test_scaled = X_test_scaled.drop(columns=to_drop)
    else:
        print("No Severe Collinearity Found.\n")

    # 4. Build & Train Model with Hyperparameter Search (RidgeCV)
    # RidgeCV internally performs k-fold cross-validation across each candidate
    # alpha and selects the value that maximises the chosen scoring metric (R²).
    # This is equivalent to a manual grid search but is more efficient as
    # sklearn reuses the same decomposition across alpha values.
    print("Performing Hyperparameter Search for Ridge Regression...")
    candidate_alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

    lr_cv = RidgeCV(alphas=candidate_alphas, cv=5, scoring="r2")
    lr_cv.fit(X_train_scaled, y_train)
    optimal_alpha = lr_cv.alpha_
    print(f"Optimal Alpha Selected: {optimal_alpha}")

    # Construct the final model using the best alpha found above.
    lr_model = Ridge(alpha=optimal_alpha)

    # Cross-validate on training data to estimate generalisation performance
    # before touching the held-out test set.
    print("\nEvaluating Model with 5-Fold Cross Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=kf, scoring="r2")
    print(f"Average CV R2: {np.mean(cv_scores):.4f} (± {np.std(cv_scores):.4f})")

    # Fit on the full training set now that the hyperparameter is fixed.
    lr_model.fit(X_train_scaled, y_train)

    # 5. Model Evaluation
    # Comparing training and test metrics together reveals overfitting: a large
    # gap between train R² and test R² suggests the model has memorised the
    # training data rather than learning generalisable patterns.
    y_pred = lr_model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    y_train_pred = lr_model.predict(X_train_scaled)
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)

    print("\n--- Train vs Test Results ---")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Training R2: {train_r2:.4f}")
    print(f"Testing MSE:  {mse:.4f}")
    print(f"Testing R2:  {r2:.4f}")
    print("-------------------------\n")

    # OLS is used here solely to generate coefficient p-values and confidence
    # intervals for inferential analysis. Ridge does not produce these natively
    # because its penalised coefficients violate standard OLS assumptions.
    print("Generating Inferential Statistics Summary...")
    X_train_sm = sm.add_constant(X_train_scaled)
    ols_model = sm.OLS(y_train.values, X_train_sm).fit()
    print(ols_model.summary())

    if enable_plots:
        # Points clustering tightly around the diagonal indicate accurate
        # predictions; systematic deviations suggest a structural model bias.
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.3, color="blue", edgecolors="k")
        max_val = max(y_test.max(), y_pred.max())
        min_val = min(y_test.min(), y_pred.min())
        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            color="red",
            linestyle="--",
            linewidth=2,
            label="Perfect Prediction",
        )
        plt.xlabel("Actual Energy Demanded (kW)")
        plt.ylabel("Predicted Energy Demanded (kW)")
        plt.title("Linear (Ridge) Regression: Actual vs. Predicted Demand")
        plt.legend()
        plt.tight_layout()
        plt.savefig("plots/lr_actual_vs_predicted.png")
        plt.show()

    print("--- Task 2 Complete ---\n\n")

    return X_train_scaled, X_test_scaled, y_train, y_test


def ann(X_train, X_test, y_train, y_test, enable_plots=False):
    """
    Build and evaluate a fully-connected feedforward ANN using PyTorch.

    A 2D grid search selects the best combination of hidden-layer architecture
    and L2 weight-decay regularisation strength. Model checkpointing saves the
    lowest-validation-loss weights within each training run so the final model
    reflects the best epoch rather than the last.

    Target scaling: Unlike Ridge, ANNs are sensitive to the absolute scale of
    the loss signal. Standardising y ensures that gradients remain in a
    numerically stable range throughout training. Predictions are
    inverse-transformed before reporting metrics so all results are expressed
    in interpretable kW units.
    """

    class EnergyANN(nn.Module):
        """
        Fully-connected feedforward network for regression.

        The architecture is specified dynamically at construction time via
        `hidden_sizes`, allowing the grid search to evaluate multiple depth/
        width combinations without defining separate classes for each.
        Each hidden layer uses ReLU activation; the output layer is linear
        (no activation) because this is a regression task with unbounded targets.
        """

        def __init__(self, input_dim, hidden_sizes):
            """
            Args:
                input_dim (int):          Number of input features.
                hidden_sizes (tuple[int]): Number of neurons per hidden layer,
                                           e.g. (64, 32) creates two hidden layers.
            """
            super(EnergyANN, self).__init__()
            layers = []
            current_dim = input_dim

            # Dynamically stack Linear → ReLU blocks for each hidden layer size.
            for h_dim in hidden_sizes:
                layers.append(nn.Linear(current_dim, h_dim))
                layers.append(nn.ReLU())
                current_dim = h_dim

            # Single linear output neuron — no activation for regression output.
            layers.append(nn.Linear(current_dim, 1))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)

    print("\n--- Starting Task 3: Artificial Neural Network (PyTorch) ---")

    # --- A. Prepare the Data & Scale Target (y) ---
    # Carve out a validation set from X_train for use during the grid search.
    # The held-out X_test is not touched until final evaluation (Section D).
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=302
    )

    # Scale y so that MSE loss values are in a normalised range (~0–2) rather
    # than the raw kW range. This stabilises gradient magnitudes and prevents
    # the optimiser from taking excessively large or small steps.
    print("Scaling Target Variable (y) to Improve ANN Gradient Flow...")
    y_scaler = StandardScaler()

    # Reshape to 2D column vectors as required by sklearn's StandardScaler API.
    y_train_scaled = y_scaler.fit_transform(y_train_split.values.reshape(-1, 1))
    y_val_scaled = y_scaler.transform(y_val_split.values.reshape(-1, 1))
    y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1))

    def to_tensor(data):
        # Handle both pandas DataFrames (which have .values) and raw numpy arrays.
        if hasattr(data, "values"):
            return torch.tensor(data.values, dtype=torch.float32)
        return torch.tensor(data, dtype=torch.float32)

    X_train_t = to_tensor(X_train_split)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)

    X_val_t = to_tensor(X_val_split)
    y_val_t = torch.tensor(y_val_scaled, dtype=torch.float32)

    X_test_t = to_tensor(X_test)
    y_test_t = torch.tensor(y_test_scaled, dtype=torch.float32)

    # Mini-batch training with shuffle=True on training data introduces
    # stochasticity that acts as an implicit regulariser and improves
    # generalisation. Validation/test loaders use shuffle=False to keep
    # evaluation deterministic and batch-order consistent.
    batch_size = 64
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t), batch_size=batch_size, shuffle=False
    )

    input_dim = X_train.shape[1]

    # --- B. 2D Grid Search Setup (Architecture & Weight Decay) ---
    # Three architectures provide a narrow-to-wide capacity sweep:
    #   (32, 16)  — Low capacity; may underfit complex patterns.
    #   (64, 32)  — Moderate capacity; balanced starting point.
    #   (128, 64) — Higher capacity; risk of overfitting without regularisation.
    candidate_architectures = [(32, 16), (64, 32), (128, 64)]

    # Weight decay adds an L2 penalty on weights to the Adam loss, discouraging
    # large weights and reducing overfitting. A value of 0.0 means no penalty.
    candidate_decays = [1e-3, 1e-4, 0.0]

    best_overall_val_loss = float("inf")
    best_overall_weights = None
    best_decay = None
    best_arch = None

    search_results = {}
    all_histories = {}

    print("Starting Grid Search for Optimal Architecture & Weight Decay...")
    criterion = nn.MSELoss()
    # 40 epochs balances search thoroughness against wall-clock time.
    # Each combination is trained independently from random initialisation.
    epochs = 40

    # --- C. Hyperparameter Search Loop ---
    for arch in candidate_architectures:
        for wd in candidate_decays:
            print(f"\nTraining ANN -> Arch: {arch} | Weight Decay: {wd}")

            model = EnergyANN(input_dim, arch)
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=wd)

            best_val_loss_for_this_combo = float("inf")
            best_weights_for_this_combo = None
            history = {"train_loss": [], "val_loss": []}

            for _ in range(epochs):
                # --- Training Pass ---
                model.train()
                train_loss_sum = 0.0
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)
                    loss.backward()
                    optimizer.step()
                    # Accumulate weighted sum to compute true dataset-level mean.
                    train_loss_sum += loss.item() * X_batch.size(0)
                avg_train_loss = train_loss_sum / len(train_loader.dataset)

                # --- Validation Pass ---
                # torch.no_grad() disables gradient tracking, reducing memory
                # usage and speeding up the forward pass during evaluation.
                model.eval()
                val_loss_sum = 0.0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        predictions = model(X_batch)
                        loss = criterion(predictions, y_batch)
                        val_loss_sum += loss.item() * X_batch.size(0)
                avg_val_loss = val_loss_sum / len(val_loader.dataset)

                history["train_loss"].append(avg_train_loss)
                history["val_loss"].append(avg_val_loss)

                # Model Checkpointing: Save a deep copy of the weights whenever
                # validation loss improves. This preserves the best-generalising
                # state regardless of whether the model degrades in later epochs.
                if avg_val_loss < best_val_loss_for_this_combo:
                    best_val_loss_for_this_combo = avg_val_loss
                    best_weights_for_this_combo = copy.deepcopy(model.state_dict())

            combo_key = f"Arch:{arch}_WD:{wd}"
            search_results[combo_key] = best_val_loss_for_this_combo
            all_histories[combo_key] = history

            # Track the globally best combo across the full search grid.
            if best_val_loss_for_this_combo < best_overall_val_loss:
                best_overall_val_loss = best_val_loss_for_this_combo
                best_overall_weights = copy.deepcopy(best_weights_for_this_combo)
                best_decay = wd
                best_arch = arch

    # --- D. Final Evaluation on Unscaled Original Target Data ---
    print("\n--- Grid Search Complete! ---")
    print(
        f"Optimal Model Selected -> Architecture: {best_arch} | Weight Decay: {best_decay}"
    )

    # Restore the best-performing weights into a fresh model instance.
    best_model = EnergyANN(input_dim, best_arch)
    best_model.load_state_dict(best_overall_weights)
    best_model.eval()

    test_predictions_scaled = []
    actuals_scaled = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = best_model(X_batch)
            test_predictions_scaled.append(preds.numpy())
            actuals_scaled.append(y_batch.numpy())

    test_predictions_scaled = np.vstack(test_predictions_scaled)
    actuals_scaled = np.vstack(actuals_scaled)

    # Reverse the target scaling so that MSE and R² are expressed in kW,
    # making results directly comparable with the Ridge baseline (Task 2).
    test_predictions_unscaled = y_scaler.inverse_transform(test_predictions_scaled)
    actuals_unscaled = y_scaler.inverse_transform(actuals_scaled)

    final_mse = mean_squared_error(actuals_unscaled, test_predictions_unscaled)
    final_r2 = r2_score(actuals_unscaled, test_predictions_unscaled)

    print("\n--- Task 3 Final Test Evaluation Metrics (Unscaled / kW Domain) ---")
    print(f"ANN Mean Squared Error (MSE): {final_mse:.4f}")
    print(f"ANN R-squared (R2):           {final_r2:.4f}")
    print("---------------------------------")

    # --- E. Visualisations ---
    if enable_plots:
        os.makedirs("plots", exist_ok=True)

        # Plot 1: Grid Search Results
        # Shows how validation loss varies with weight decay for each architecture.
        # Helps identify whether heavier regularisation benefits larger networks.
        plt.figure(figsize=(8, 5))
        for arch in candidate_architectures:
            wds_str = [str(wd) for wd in candidate_decays]
            vals = [search_results[f"Arch:{arch}_WD:{wd}"] for wd in candidate_decays]
            plt.plot(
                wds_str,
                vals,
                marker="o",
                linestyle="-",
                label=f"Arch: {arch}",
                markersize=8,
            )

        plt.title("Grid Search: Architecture & Weight Decay vs Validation Loss")
        plt.xlabel("Weight Decay Candidate")
        plt.ylabel("Best Validation Loss (Scaled)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig("plots/ann_weight_decay_search.png")
        plt.show()

        # Plot 2: Learning Curve and Final Scatter
        plt.figure(figsize=(12, 5))

        # Subplot 1: Learning Curve
        # Converging train/val curves indicate healthy generalisation.
        # A widening gap between them suggests overfitting.
        plt.subplot(1, 2, 1)
        best_combo_key = f"Arch:{best_arch}_WD:{best_decay}"
        best_history = all_histories[best_combo_key]
        plt.plot(best_history["train_loss"], label="Train Loss", color="blue")
        plt.plot(best_history["val_loss"], label="Validation Loss", color="orange")
        plt.xlabel("Epochs")
        plt.ylabel("MSE Loss (Scaled Data)")
        plt.title(f"Best ANN Learning Curve\n({best_combo_key})")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)

        # Subplot 2: Actual vs Predicted
        # Points tightly clustered on the diagonal indicate accurate predictions.
        # Systematic curvature or fan-shaped spread reveal non-linear residual patterns.
        plt.subplot(1, 2, 2)
        plt.scatter(
            actuals_unscaled,
            test_predictions_unscaled,
            alpha=0.3,
            color="green",
            edgecolors="k",
        )
        max_val = max(actuals_unscaled.max(), test_predictions_unscaled.max())
        min_val = min(actuals_unscaled.min(), test_predictions_unscaled.min())
        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            color="red",
            linestyle="--",
            linewidth=2,
            label="Perfect Prediction",
        )
        plt.xlabel("Actual Energy (kW)")
        plt.ylabel("Predicted Energy (kW)")
        plt.title("ANN Final Test: Actual vs. Predicted")
        plt.legend()

        plt.tight_layout()
        plt.savefig("plots/ann_final_evaluation.png")
        plt.show()

    print("\n--- Task 3 Complete ---")


def main():
    """
    Orchestrate the full pipeline: seed → clean → baseline model → ANN.

    Note: The same train/test split produced by `linear_regression` is passed
    directly into `ann`, ensuring both models are evaluated on identical
    data partitions for a fair comparison.
    """
    set_seeds(302)
    X_clean, y_clean = data_cleaning()

    if X_clean is not None:
        X_train, X_test, y_train, y_test = linear_regression(
            X_clean, y_clean, enable_plots=True
        )
        ann(X_train, X_test, y_train, y_test, enable_plots=True)


if __name__ == "__main__":
    main()
