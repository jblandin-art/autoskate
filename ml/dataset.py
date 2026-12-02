"""Reader and validator for the game's versioned JSONL ML records."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FEATURE_COUNT = 15
LEGACY_FULL_FEATURE_COUNT = 17
LEGACY_FEATURE_COUNTS = {12, 15}
ACTION_FIELDS = (
    "left_stick_x",
    "left_stick_y",
    "x",
    "l2",
    "dpad_up",
    "l1",
    "right_stick_x",
    "right_stick_y",
)


def normalize_trick_name(name: str) -> str:
    return "dark_late_heelflip" if name in ("Heelflip", "L_F_Heelflip") else name


def read_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
        if record.get("schema") not in (2, 3, 4, 5):
            raise ValueError(f"{path}:{line_number}: unsupported schema")
        features = record.get("features", [])
        if record["schema"] in (2, 3, 4):
            valid_counts = {LEGACY_FULL_FEATURE_COUNT}
            if record["schema"] in (2, 3):
                valid_counts.update(LEGACY_FEATURE_COUNTS)
            if len(features) not in valid_counts:
                raise ValueError(f"{path}:{line_number}: invalid legacy feature count")
            record["features"] = [
                *features[2:],
                *([0.0] * (LEGACY_FULL_FEATURE_COUNT - len(features))),
            ]
        elif len(features) != FEATURE_COUNT:
            raise ValueError(f"{path}:{line_number}: expected {FEATURE_COUNT} features")
        actions = record.get("actions")
        if not isinstance(actions, dict) or any(
            field not in actions for field in (*ACTION_FIELDS, "execute_trick")
        ):
            if (
                record["schema"] in (2, 3)
                and isinstance(actions, dict)
                and all(field in actions for field in ("left_stick_x", "left_stick_y", "x", "execute_trick"))
            ):
                actions.update(
                    {
                        "l2": 0.0,
                        "dpad_up": 0.0,
                        "l1": 0.0,
                        "right_stick_x": 0.0,
                        "right_stick_y": 0.0,
                    }
                )
            else:
                raise ValueError(f"{path}:{line_number}: invalid action label")
        actions["execute_trick"] = normalize_trick_name(actions["execute_trick"])
        records.append(record)
    if not records:
        raise ValueError(f"{path}: no records found")
    for index, record in enumerate(records):
        if record["actions"]["execute_trick"] != "Heelflip":
            continue
        for previous in reversed(records[max(0, index - 45) : index]):
            if (
                previous["actions"]["execute_trick"] not in ("none", "Heelflip")
                and record["tick"] - previous["tick"] <= 45
            ):
                previous["actions"]["execute_trick"] = (
                    f"darkcatch:{previous['actions']['execute_trick']}"
                )
                record["actions"]["execute_trick"] = "dark_late_heelflip"
                break
    return records
