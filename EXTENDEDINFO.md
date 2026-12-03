# Skate 3 - Human Behavior Model

Run every command below in PowerShell from the **repository root**, including
commands in separate terminals. The game workspace is in
`skate-3-without-copyright`, and the ML code and recorded data remain in `ml`.

Install the Python dependencies:

```powershell
python -m pip install -r .\ml\requirements.txt
```

Build and stage the development game from the repository root:

```powershell
.\skate-3-without-copyright\BUILD_DEV.bat
```

`PLAY.bat` launches the staged executable in the game folder's `bin`
directory; it does not automatically rebuild it. Close the game and repeat
the build after changing the game code. For a release build, use
`.\skate-3-without-copyright\BUILD.bat` instead.

See [the game README](skate-3-without-copyright/README.md) for build
requirements and asset setup. Local game assets are not included in the
repository.

If the launcher reports that `SKATE3_ASSETS` points to an old location after
the repository move, clear that override in the game-launching PowerShell
terminal and run the launch command again:

```powershell
Remove-Item Env:\SKATE3_ASSETS
```

This affects only that terminal. If you use a custom asset location, update
`SKATE3_ASSETS` to its correct path instead.

## Architecture Decisions
- Small Neural Network
- External supervised behavior-cloning pipeline
- The game owns fixed-tick timing and native trick execution
- Python owns dataset validation, training, and inference

## Data Structure
Each schema 5 row contains:
- 15 derived game-state and controller features:
  `velocity_x`, `velocity_y`, `velocity_z`,
  `heading_yaw`, `airborne`, `time_in_air`, `spin_angle`, `spin_velocity`,
  `state_category`, `body_flipping`, `l2`, `dpad_up`, `l1`,
  `right_stick_x`, `right_stick_y`
- the restricted action object:

```json
{
  "left_stick_x": 0.0,
  "left_stick_y": 0.0,
  "x": 0.0,
  "l2": 0.0,
  "dpad_up": 0.0,
  "l1": 0.0,
  "right_stick_x": 0.0,
  "right_stick_y": 0.0,
  "execute_trick": "none"
}
```

Schema 2-4 recordings remain usable: their position coordinates are discarded
when loading, and missing legacy controller features are padded with zeros.

The model predicts left-stick X/Y, right-stick X/Y, X/push, L2, D-pad Up, L1,
and a categorical `execute_trick`. Trick labels include ordinary native trick names,
`darkcatch:<trick>`, and `dark_late_heelflip`. Right bumper remains available
while recording so delayed darkcatch input can be associated with the
preceding trick, but it is not an agent output.
The agent sends right-stick actions only during on-board air states; on the
ground, during grinds and wipeouts, and off-board, both axes are zero.

## Game Shortcuts
F8 - start/stop demonstration recording
F11 - start/stop AI control

## Run Shortcuts
### Record Human Gameplay

```powershell
$env:SKATE_ML_RECORD = Join-Path (Get-Location).Path "ml\data\human.jsonl"
.\skate-3-without-copyright\PLAY.bat
```

Press **F8** to start or stop recording. Delete `ml\data\human.jsonl` before
recording a fresh demonstration because recording uses append mode.

### Clear Human Gameplay Data

```powershell
Remove-Item ".\ml\data\human.jsonl" -Force -ErrorAction SilentlyContinue
Remove-Item ".\ml\model.joblib" -Force -ErrorAction SilentlyContinue

Write-Host "ML dataset and model cleared."
```

### Train

```powershell
python .\ml\train.py .\ml\data\human.jsonl --output .\ml\model.joblib
```

Training fits a continuous regressor for the two stick axes, X, L2, D-pad Up,
and L1, plus a
categorical classifier for non-`none` `execute_trick` labels.

### Use Predictions for Machine Play
#### Run the agent in a separate terminal

Run the training command above first. It creates `ml\model.joblib`; the agent
cannot start until that file exists. Open this terminal at the repository root.

```powershell
python .\ml\agent.py .\ml\model.joblib --listen 127.0.0.1:5005 --minimum-speed 6.2
```

#### Run the game in agent mode

```powershell
$env:SKATE_ML_AGENT_ADDR = "127.0.0.1:5005"
$env:SKATE_ML_TRACE = Join-Path (Get-Location).Path "ml\data\gameplay-trace.log"
.\skate-3-without-copyright\PLAY.bat
```

##### Game Shortcuts
F8 - start/stop demonstration recording
F11 - start/stop AI control

Below the minimum speed the policy holds X and suppresses tricks. After
gaining speed, the learned trick classifier may request a trick. A cooldown
prevents repeated requests from sticking the animation state.
When the classifier requests a `darkcatch:<trick>`, the agent sends exactly one
`dark_late_heelflip` while airborne, at least 40 fixed ticks later. To release
the grab before the flip, L2 is suppressed for the eight ticks leading up to
the command and on the command tick; normal predictions resume afterward.

The game can append bounded tracing to `ml\data\gameplay-trace.log` when
`SKATE_ML_TRACE` is configured.
