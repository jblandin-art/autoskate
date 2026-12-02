import json
import tempfile
import unittest
from pathlib import Path

from dataset import read_records


class DatasetTests(unittest.TestCase):
    def test_feature_migration_removes_only_legacy_positions(self):
        actions = {
            "left_stick_x": 0.0,
            "left_stick_y": 0.0,
            "x": 0.0,
            "l2": 0.0,
            "dpad_up": 0.0,
            "l1": 0.0,
            "right_stick_x": 0.0,
            "right_stick_y": 0.0,
            "execute_trick": "none",
        }
        cases = [(2, 12), (3, 15), (4, 17), (5, 15)]
        for schema, count in cases:
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "records.jsonl"
                features = list(range(count))
                path.write_text(
                    json.dumps({"schema": schema, "tick": 1, "features": features, "actions": actions}),
                    encoding="utf-8",
                )
                actual = read_records(path)[0]["features"]
                expected = features if schema == 5 else features[2:] + [0.0] * (17 - count)
                self.assertEqual(actual, expected)

    def test_schema_5_rejects_old_feature_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(json.dumps({"schema": 5, "features": [0.0] * 17}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 15 features"):
                read_records(path)


if __name__ == "__main__":
    unittest.main()
