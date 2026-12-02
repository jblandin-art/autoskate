"""Train the continuous and trick-classifier behavior-cloning models."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from dataset import read_records


def is_active(record: dict) -> bool:
    actions = record["actions"]
    return any(
        abs(float(actions[field])) > 0.01
        for field in (
            "left_stick_x",
            "left_stick_y",
            "x",
            "l2",
            "dpad_up",
            "l1",
            "right_stick_x",
            "right_stick_y",
        )
    ) or actions[
        "execute_trick"
    ] != "none"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("model.joblib"))
    args = parser.parse_args()
    all_records = read_records(args.dataset)
    records = [record for record in all_records if is_active(record)]
    if not records:
        raise ValueError(f"{args.dataset}: no active samples found")
    features = np.asarray([record["features"] for record in records], dtype=np.float32)
    labels = [record["actions"] for record in records]
    continuous = np.asarray(
        [
            [
                label[field]
                for field in (
                    "left_stick_x",
                    "left_stick_y",
                    "x",
                    "l2",
                    "dpad_up",
                    "l1",
                    "right_stick_x",
                    "right_stick_y",
                )
            ]
            for label in labels
        ],
        dtype=np.float32,
    )
    train_x, test_x, train_y, test_y = train_test_split(
        features, continuous, test_size=0.2, random_state=7
    )
    continuous_model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=7,
        ),
    )
    continuous_model.fit(train_x, train_y)
    continuous_prediction = continuous_model.predict(test_x)
    trick_records = [record for record in records if record["actions"]["execute_trick"] != "none"]
    if not trick_records:
        raise ValueError(f"{args.dataset}: no trick samples found")
    tricks = LabelEncoder()
    trick_features = np.asarray([record["features"] for record in trick_records], dtype=np.float32)
    trick_ids = tricks.fit_transform([record["actions"]["execute_trick"] for record in trick_records])
    trick_model = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", solver="adam", max_iter=300, random_state=7
    )
    trick_model.fit(trick_features, trick_ids)
    print(
        f"continuous_test_mae={mean_absolute_error(test_y, continuous_prediction):.5f} "
        f"trick_samples={len(trick_records)} trick_classes={len(tricks.classes_)}"
    )
    joblib.dump(
        {"continuous": continuous_model, "trick": trick_model, "trick_classes": tricks.classes_},
        args.output,
    )
    print(f"model={args.output}")


if __name__ == "__main__":
    main()
