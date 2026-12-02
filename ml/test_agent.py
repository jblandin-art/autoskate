import contextlib
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

import agent


class ContinuousModel:
    def predict(self, features):
        return np.array([[0.0, 0.0, 0.0, 0.57, 0.0, 0.0, 0.0, 0.0]])


class TrickModel:
    def predict(self, features):
        return [0]


class FakeSocket:
    def __init__(self):
        self.observations = iter(range(100, 142))
        self.responses = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def bind(self, address):
        pass

    def settimeout(self, timeout):
        pass

    def recvfrom(self, size):
        tick = next(self.observations, None)
        if tick is None:
            raise KeyboardInterrupt
        features = [0.0] * 15
        features[0] = 6.0
        features[4] = float(tick > 100)
        return json.dumps({"schema": 5, "tick": tick, "features": features}).encode(), ("127.0.0.1", 1)

    def sendto(self, payload, address):
        self.responses.append(json.loads(payload))


class AgentTests(unittest.TestCase):
    def test_scheduled_late_trick_releases_l2_before_command(self):
        sock = FakeSocket()
        models = {
            "continuous": ContinuousModel(),
            "trick": TrickModel(),
            "trick_classes": ["darkcatch:N_360Hardflip"],
        }
        with (
            patch.object(agent.socket, "socket", return_value=sock),
            patch.object(agent.joblib, "load", return_value=models),
            patch("sys.argv", ["agent.py", "model.joblib"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            agent.main()

        actions = {action["tick"]: action for action in sock.responses}
        self.assertTrue(all(action["schema"] == 5 for action in sock.responses))
        self.assertAlmostEqual(actions[131]["l2"], 0.57)
        for tick in range(132, 141):
            self.assertEqual(actions[tick]["l2"], 0.0)
        self.assertEqual(actions[100]["execute_trick"], "darkcatch:N_360Hardflip")
        self.assertEqual(actions[140]["execute_trick"], "dark_late_heelflip")
        self.assertAlmostEqual(actions[141]["l2"], 0.57)
        self.assertEqual(
            sum(action["execute_trick"] == "dark_late_heelflip" for action in sock.responses),
            1,
        )

    def test_speed_gate_uses_horizontal_velocity_after_position_removal(self):
        class SpeedSocket(FakeSocket):
            def __init__(self):
                super().__init__()
                self.observations = iter(range(100, 102))

            def recvfrom(self, size):
                payload, address = super().recvfrom(size)
                observation = json.loads(payload)
                observation["features"][0] = 3.0
                observation["features"][2] = 4.0 if observation["tick"] == 100 else 5.0
                observation["features"][4] = 0.0
                return json.dumps(observation).encode(), address

        sock = SpeedSocket()
        models = {
            "continuous": ContinuousModel(),
            "trick": TrickModel(),
            "trick_classes": ["darkcatch:N_360Hardflip"],
        }
        with (
            patch.object(agent.socket, "socket", return_value=sock),
            patch.object(agent.joblib, "load", return_value=models),
            patch("sys.argv", ["agent.py", "model.joblib"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            agent.main()
        self.assertEqual([action["x"] for action in sock.responses], [1.0, 0.0])

    def test_right_stick_only_outputs_in_onboard_air(self):
        class StickSocket(FakeSocket):
            def __init__(self):
                super().__init__()
                self.observations = iter(range(100, 106))

            def recvfrom(self, size):
                payload, address = super().recvfrom(size)
                observation = json.loads(payload)
                airborne, category = [
                    (0.0, 100.0), (0.0, 200.0), (1.0, 200.0),
                    (1.0, 400.0), (1.0, 300.0), (0.0, 500.0),
                ][observation["tick"] - 100]
                observation["features"][4] = airborne
                observation["features"][8] = category
                return json.dumps(observation).encode(), address

        class StickModel:
            def predict(self, features):
                return np.array([[0.3, -0.2, 0.0, 0.57, 0.0, 0.0, -0.75, 0.65]])

        sock = StickSocket()
        models = {
            "continuous": StickModel(),
            "trick": TrickModel(),
            "trick_classes": ["darkcatch:N_360Hardflip"],
        }
        with (
            patch.object(agent.socket, "socket", return_value=sock),
            patch.object(agent.joblib, "load", return_value=models),
            patch("sys.argv", ["agent.py", "model.joblib"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            agent.main()
        self.assertEqual(
            [(action["right_stick_x"], action["right_stick_y"]) for action in sock.responses],
            [(0.0, 0.0), (0.0, 0.0), (-0.75, 0.65), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        )
        self.assertTrue(all(action["left_stick_x"] == 0.3 for action in sock.responses))


if __name__ == "__main__":
    unittest.main()
