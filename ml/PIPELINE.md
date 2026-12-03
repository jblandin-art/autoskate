# External behavior-cloning pipeline

The pipeline uses supervised behavior cloning. The game sends one schema 5
observation per fixed simulation tick over UDP. The external Python process
returns left-stick and right-stick values, X/push, L2, D-pad Up, L1, and an optional
categorical trick command.
Right-stick outputs are zero outside on-board air states.
Commands below run from the repository root; the game workspace is in
`skate-3-without-copyright`. See [COMMANDSANDINFO.md](../COMMANDSANDINFO.md) for game setup and
recording and inference launch commands.

## Recording

Set `SKATE_ML_RECORD` and press **F8** in the game. Records append to the
configured JSONL file, so remove an old dataset before a fresh demonstration.
The recorder preserves the map and tick, validates the 15-feature state vector,
and associates delayed right-bumper darkcatch input with the preceding trick.
Schema 2-4 recordings are loaded without their position coordinates.

## Training

`train.py` standardizes observation features for the continuous-action
regressor and fits a categorical classifier for non-`none` `execute_trick`
labels. The dataset
loader normalizes native `L_F_Heelflip` labels to `dark_late_heelflip` and
preserves `darkcatch:<trick>` labels.

```powershell
python ml\train.py ml\data\human.jsonl --output ml\model.joblib
```

## Inference

```powershell
python ml\agent.py ml\model.joblib --listen 127.0.0.1:5005 --minimum-speed 5.175
```

The game enables the UDP peer with `SKATE_ML_AGENT_ADDR` and toggles control
with **F11**. The bridge validates finite values and clamps outputs before
writing native controller inputs. Trick commands are translated into native
`Trick` intents; darkcatch and dark-late commands also hold `DarkCatch` briefly
so the native animation system sees the same transient input as a human.
For a scheduled dark-late heelflip, the agent releases L2 for the eight ticks
before the command and on the command tick, preventing a grab from blocking
the flip.
