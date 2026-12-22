"""Backtest freight-rate models and write the two assessment prediction files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

TARGET = "posted_rate"
CITIES = ["pickup", "delivery"]
CATEGORIES = [*CITIES, "equipment", "weekday"]
COORDINATES = {
    "pickup": ["pickup_lat", "pickup_lon"],
    "delivery": ["delivery_lat", "delivery_lon"],
}
REQUIRED_FEATURES = ["pickup", "delivery", "equipment", "date", "distance", "weight"]
MONTHS = ["2025-07", "2025-08", "2025-09", "2025-10"]
OPTIONS = {
    "ridge": (False, None, False),
    "ridge_market": (True, None, False),
    "ridge_recent": (False, 75, False),
    "ridge_market_recent": (True, 75, False),
    "ridge_boosted": (False, None, True),
    "ridge_market_boosted": (True, None, True),
}


def read_loads(path):
    frame = pd.read_csv(path)
    missing = set(REQUIRED_FEATURES) - set(frame)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame["date"].isna().any() or frame[["pickup", "delivery", "equipment"]].isna().any().any():
        raise ValueError(f"{path.name} contains a missing date, city, or equipment")
    if not (np.isfinite(frame["distance"]) & frame["distance"].gt(0)).all():
        raise ValueError(f"{path.name} contains an invalid distance")
    return frame


class RateModel:
    """Fit robust dollar-rate regression with a geographic fallback for new cities."""

    def __init__(self, market, half_life, boosted):
        self.use_market = market
        self.half_life = half_life
        self.use_boosting = boosted
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ridge = Ridge(alpha=2.0)
        self.residual_model = None

    def _prepare(self, frame):
        result = frame[REQUIRED_FEATURES].copy()
        result["weight"] = result["weight"].where(result["weight"].gt(0))
        result["weekday"] = result.pop("date").dt.dayofweek
        for city, coordinates in COORDINATES.items():
            for column in coordinates:
                supplied = frame.get(column, pd.Series(np.nan, index=frame.index))
                result[column] = supplied.fillna(frame[city].map(self.city_coordinates[column]))
        if self.use_market:
            supplied = frame.get("market_index", pd.Series(np.nan, index=frame.index))
            result["market_index"] = supplied.fillna(self.market_median)
        return result

    def _linear_features(self, rows, one_hot):
        distance = rows["distance"].to_numpy() / 1000.0
        weight = (rows["weight"].fillna(self.weight_median).to_numpy() - 32_000.0) / 10_000.0
        numeric = [distance, np.sqrt(distance), np.log(distance), distance**2,
                   weight, weight * distance, np.abs(weight)]
        numeric.extend(np.minimum(distance, knot) for knot in (0.25, 0.5, 1.0, 1.75, 2.5))
        for column, center in self.coordinate_centers.items():
            degrees = (rows[column].fillna(center).to_numpy() - center) / 10.0
            numeric.extend([degrees, degrees * distance])
        if self.use_market:
            market = rows["market_index"].to_numpy() - 1.0
            numeric.extend([market, market * distance])
        return np.column_stack([*numeric, one_hot, one_hot * distance[:, None]])

    def _tree_features(self, rows):
        result = rows.copy()
        for column in CATEGORIES:
            result[column] = pd.Categorical(result[column], categories=self.levels[column])
        return result

    def fit(self, train):
        self.city_coordinates = {}
        self.coordinate_centers = {}
        for city, coordinates in COORDINATES.items():
            by_city = train.groupby(city)[coordinates].median()
            for column in coordinates:
                self.city_coordinates[column] = by_city[column]
                self.coordinate_centers[column] = float(train[column].median())
        self.weight_median = float(train["weight"].where(train["weight"].gt(0)).median())
        if self.use_market:
            age = (train["date"].max() - train["date"]).dt.days
            self.market_median = float(train.loc[age.lt(60), "market_index"].median())
        rows = self._prepare(train)
        encoded = self.encoder.fit_transform(rows[CATEGORIES])
        self.levels = dict(zip(CATEGORIES, self.encoder.categories_, strict=True))
        design = self._linear_features(rows, encoded)
        y = train[TARGET].to_numpy()
        base_weight = np.ones(len(train))
        if self.half_life is not None:
            age = (train["date"].max() - train["date"]).dt.days.to_numpy()
            base_weight = np.exp2(-age / self.half_life)
        self.ridge.fit(design, y, sample_weight=base_weight)
        # Extreme labels remain in the data but have less leverage on the fit.
        scale = 100.0 + 0.08 * rows["distance"].to_numpy()
        for _ in range(3):
            error = np.abs(y - self.ridge.predict(design))
            robust_weight = (1.25 * scale / np.maximum(error, 1.25 * scale)) ** 2
            self.ridge.fit(design, y, sample_weight=base_weight * robust_weight)
        if self.use_boosting:
            self.residual_model = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=180, max_leaf_nodes=23,
                min_samples_leaf=40, learning_rate=0.1, l2_regularization=3.0,
                early_stopping=False, random_state=42,
            )
            residual = y - self.ridge.predict(design)
            self.residual_model.fit(
                self._tree_features(rows), residual / np.sqrt(150.0 + rows["distance"])
            )
        return self

    def predict(self, frame):
        rows = self._prepare(frame)
        design = self._linear_features(rows, self.encoder.transform(rows[CATEGORIES]))
        estimate = self.ridge.predict(design)
        if self.residual_model is not None:
            correction = self.residual_model.predict(self._tree_features(rows))
            estimate += correction * np.sqrt(150.0 + rows["distance"].to_numpy())
        if not np.isfinite(estimate).all():
            raise ValueError("The model produced non-finite predictions.")
        return estimate.clip(min=1.0)


def metrics(actual, predicted):
    error = np.asarray(predicted) - np.asarray(actual)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(100 * np.mean(np.abs(error) / np.asarray(actual))),
        "bias": float(np.mean(error)),
    }


def backtest(development):
    folds = {}
    for month in MONTHS:
        start = pd.Period(month, freq="M")
        train = development.loc[development["date"].lt(start.start_time)]
        holdout = development.loc[development["date"].dt.to_period("M").eq(start)]
        if train.empty or holdout.empty:
            raise ValueError(f"Missing labeled rows for the {month} backtest.")
        actual = holdout[TARGET]
        per_mile = (train[TARGET] / train["distance"]).median()
        scores = {
            "distance_baseline": metrics(actual, per_mile * holdout["distance"]),
            "quote_proxy": metrics(actual, holdout["quote_signal"] * holdout["distance"]),
        }
        for name, settings in OPTIONS.items():
            scores[name] = metrics(actual, RateModel(*settings).fit(train).predict(holdout))
        folds[month] = {"train_rows": len(train), "holdout_rows": len(holdout), "scores": scores}
        print(month, {name: round(result["mae"], 2) for name, result in scores.items()}, flush=True)
    # Choose using July through September, and report October as a later backtest.
    selection_mae = {
        name: float(np.mean([folds[month]["scores"][name]["mae"] for month in MONTHS[:-1]]))
        for name in [*OPTIONS, "distance_baseline", "quote_proxy"]
    }
    chosen = min(OPTIONS, key=selection_mae.get)
    return chosen, {"selected_model": chosen, "selection_mae": selection_mae, "folds": folds}


def cold_start_check(development, chosen):
    train = development.loc[development["date"].lt("2025-10-01")]
    test = development.loc[development["date"].ge("2025-10-01")]
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    excluded = set(cities[::8])
    remove = train["pickup"].isin(excluded) | train["delivery"].isin(excluded)
    evaluate = test["pickup"].isin(excluded) | test["delivery"].isin(excluded)
    fitted = RateModel(*OPTIONS[chosen]).fit(train.loc[~remove])
    sample = test.loc[evaluate]
    return {
        "excluded_cities": sorted(excluded), "train_rows": int((~remove).sum()),
        "holdout_rows": len(sample), **metrics(sample[TARGET], fitted.predict(sample)),
    }


def run(data_dir, output_dir):
    development = read_loads(data_dir / "train-test.csv")
    final = read_loads(data_dir / "validation.csv")
    december_path = data_dir / "december-chart-inputs.csv"
    december = read_loads(december_path)
    template = pd.read_csv(data_dir / "validation-predictions-template.csv")

    target = development[TARGET]
    if not (np.isfinite(target) & target.gt(0)).all():
        raise ValueError("Development labels must be finite and positive.")
    if development["date"].max() >= final["date"].min():
        raise ValueError("The supplied development period must precede final inference.")
    for frame in (development, final, template):
        if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
            raise ValueError("Found a missing or duplicate load ID.")
    if set(template["load_id"]) != set(final["load_id"]):
        raise ValueError("The validation and template IDs do not match.")

    chosen, evaluation = backtest(development)
    evaluation["cold_start_october"] = cold_start_check(development, chosen)
    model = RateModel(*OPTIONS[chosen]).fit(development)
    by_id = pd.Series(model.predict(final), index=final["load_id"])
    filled = template[["load_id"]].assign(predicted_rate=template["load_id"].map(by_id))
    # Keep the original snapshot fields and their column order intact for the scorer.
    december_output = pd.read_csv(december_path)
    december_output["predicted_rate"] = model.predict(december)
    if model.use_market:
        evaluation["december_fallback_market_index"] = model.market_median

    output_dir.mkdir(parents=True, exist_ok=True)
    filled.to_csv(output_dir / "validation_predictions.csv", index=False, float_format="%.2f")
    december_output.to_csv(output_dir / "december_predictions.csv", index=False, float_format="%.2f")
    (output_dir / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected {chosen}. Wrote {len(filled):,} final and {len(december_output)} December predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
