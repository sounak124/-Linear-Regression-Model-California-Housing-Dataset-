"""Interactive House Price Predictor UI backed by the trained California Housing model."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

FEATURE_SPECS: list[tuple[str, str, float, float, float]] = [
    ("MedInc", "Median Income ($10k units)", 3.5458, 0.1, 20.0),
    ("HouseAge", "Median House Age (years)", 29.0, 1.0, 100.0),
    ("AveRooms", "Avg Rooms / Household", 5.24, 0.5, 150.0),
    ("AveBedrms", "Avg Bedrooms / Household", 1.05, 0.2, 40.0),
    ("Population", "Block Group Population", 1167.0, 1.0, 50000.0),
    ("AveOccup", "Avg Household Occupancy", 2.82, 0.5, 1500.0),
    ("Latitude", "Latitude (°N)", 34.26, 32.0, 42.5),
    ("Longitude", "Longitude (°W)", -118.51, -125.0, -114.0),
]

PRESETS: dict[str, dict[str, float]] = {
    "Dataset Median": {
        "MedInc": 3.55,
        "HouseAge": 29.0,
        "AveRooms": 5.24,
        "AveBedrms": 1.05,
        "Population": 1167.0,
        "AveOccup": 2.82,
        "Latitude": 34.26,
        "Longitude": -118.51,
    },
    "Bay Area Affluent": {
        "MedInc": 8.30,
        "HouseAge": 41.0,
        "AveRooms": 6.98,
        "AveBedrms": 1.02,
        "Population": 850.0,
        "AveOccup": 2.55,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    "Coastal SoCal": {
        "MedInc": 5.40,
        "HouseAge": 32.0,
        "AveRooms": 5.80,
        "AveBedrms": 1.08,
        "Population": 1350.0,
        "AveOccup": 2.75,
        "Latitude": 33.75,
        "Longitude": -118.19,
    },
    "Central Valley": {
        "MedInc": 2.65,
        "HouseAge": 24.0,
        "AveRooms": 4.95,
        "AveBedrms": 1.04,
        "Population": 1520.0,
        "AveOccup": 3.10,
        "Latitude": 36.74,
        "Longitude": -119.78,
    },
}


def load_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the pickled regression model and optional JSON metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run task1_ml_linear_regression.ipynb first."
        )
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def predict_house_value(model: Any, values: dict[str, float]) -> float:
    """Validate feature inputs and return predicted median house value in $100k units."""
    ordered = {name: float(values[name]) for name, *_ in FEATURE_SPECS}
    for name, _, _, min_val, max_val in FEATURE_SPECS:
        val = ordered[name]
        if not (min_val <= val <= max_val):
            raise ValueError(f"{name} must be between {min_val} and {max_val} (got {val}).")
    features_df = pd.DataFrame([ordered])
    return float(model.predict(features_df)[0])


def format_prediction(pred_100k: float) -> tuple[str, str]:
    """Format predicted value into display string and advisory note."""
    clipped_note = ""
    if pred_100k < 0:
        clipped_note = "Note: Raw linear model extrapolated below $0 for these extreme inputs."
    elif pred_100k > 5.00001:
        clipped_note = "Note: Exceeds the $500,001 1990 Census right-capping threshold."
    usd_val = max(pred_100k, 0.0) * 100_000
    return f"${usd_val:,.0f}  ({pred_100k:.3f} x $100k)", clipped_note


def run_cli(model: Any, metadata: dict[str, Any], preset_name: str | None = None) -> None:
    """Run prediction in command-line mode (for headless tests or terminal usage)."""
    if preset_name:
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {list(PRESETS)}")
        values = PRESETS[preset_name]
    else:
        print("Enter California Housing block-group features (press Enter for median default):")
        values = {}
        for name, label, default, _, _ in FEATURE_SPECS:
            raw = input(f"  {label} [{default}]: ").strip()
            values[name] = float(raw) if raw else default

    pred = predict_house_value(model, values)
    headline, note = format_prediction(pred)
    print(f"\nPredicted Median House Value: {headline}")
    if note:
        print(note)
    if metadata:
        print(
            f"Model Test Metrics -> MAE: {metadata.get('test_mae', 0):.3f} | "
            f"RMSE: {metadata.get('test_rmse', 0):.3f} | R²: {metadata.get('test_r2', 0):.3f}"
        )


def launch_gui(model: Any, metadata: dict[str, Any]) -> None:
    """Launch the Tkinter desktop interface for interactive house price predictions."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("California House Price Predictor (Linear Regression)")
    root.resizable(False, False)

    main = ttk.Frame(root, padding=18)
    main.grid(sticky="nsew")

    ttk.Label(
        main,
        text="California House Price Predictor",
        font=("Segoe UI", 14, "bold"),
    ).grid(row=0, column=0, columnspan=2, sticky="w")

    subtitle = "Baseline LinearRegression trained on 1990 California Census Block Groups"
    if metadata:
        subtitle += (
            f"  |  Test R²: {metadata.get('test_r2', 0):.3f}, "
            f"RMSE: ${metadata.get('test_rmse', 0) * 100_000:,.0f}"
        )
    ttk.Label(main, text=subtitle, foreground="#555555").grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(2, 12)
    )

    preset_frame = ttk.LabelFrame(main, text="Quick Neighborhood Presets", padding=8)
    preset_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 12))

    entries: dict[str, tk.StringVar] = {}

    def apply_preset(name: str) -> None:
        for feat, val in PRESETS[name].items():
            entries[feat].set(str(val))
        on_predict()

    for idx, pname in enumerate(PRESETS):
        ttk.Button(preset_frame, text=pname, command=lambda n=pname: apply_preset(n)).grid(
            row=0, column=idx, padx=4
        )

    form = ttk.LabelFrame(main, text="Block Group Features", padding=12)
    form.grid(row=3, column=0, columnspan=2, sticky="ew")

    for row_idx, (name, label, default, min_v, max_v) in enumerate(FEATURE_SPECS):
        ttk.Label(form, text=f"{label} [{min_v}..{max_v}]:").grid(
            row=row_idx, column=0, sticky="w", padx=(0, 12), pady=4
        )
        var = tk.StringVar(value=str(default))
        entries[name] = var
        ttk.Entry(form, textvariable=var, width=18).grid(row=row_idx, column=1, sticky="e", pady=4)

    result_var = tk.StringVar(value="Click 'Predict Price' to estimate median value")
    note_var = tk.StringVar(value="")

    def on_predict() -> None:
        try:
            values = {name: float(var.get().strip()) for name, var in entries.items()}
            pred = predict_house_value(model, values)
            headline, note = format_prediction(pred)
            result_var.set(f"Estimated Median Value: {headline}")
            note_var.set(note)
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))

    btn_row = ttk.Frame(main)
    btn_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(12, 8))
    ttk.Button(btn_row, text="Predict Price", command=on_predict).pack(side="left")
    ttk.Button(
        btn_row, text="Reset to Median", command=lambda: apply_preset("Dataset Median")
    ).pack(side="left", padx=8)

    out_frame = ttk.LabelFrame(main, text="Prediction Output", padding=12)
    out_frame.grid(row=5, column=0, columnspan=2, sticky="ew")
    ttk.Label(out_frame, textvariable=result_var, font=("Segoe UI", 12, "bold"), foreground="#1f4e79").pack(
        anchor="w"
    )
    ttk.Label(out_frame, textvariable=note_var, foreground="#9c4221").pack(anchor="w", pady=(4, 0))

    on_predict()
    root.mainloop()


def main() -> None:
    """Parse CLI arguments and start either CLI or Tkinter GUI mode."""
    parser = argparse.ArgumentParser(description="Predict California block-group house prices.")
    parser.add_argument("--cli", action="store_true", help="Run in interactive terminal mode.")
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        help="Run non-interactively with a named neighborhood preset.",
    )
    args = parser.parse_args()

    model, metadata = load_artifacts()
    if args.cli or args.preset:
        run_cli(model, metadata, preset_name=args.preset)
    else:
        launch_gui(model, metadata)


if __name__ == "__main__":
    main()
