# AutoSkate

Copyright dislaimer - This repo contains no original source code from Skate 3, and instead uses an imitation of it's mechanics. It also contains no game assets from Skate 3 and uses replacements instead. 

In order reproduce my results, follow these steps. You don't have to play the game to use the model you can simply look at the mean absolute error after training. I've included a different set of instructions for if you want to play the game or not. 

## Install Dependencies

The model was tested with Python 3.13.17. From the project root, run:

```powershell
python -m pip install -r .\ml\requirements.txt
```

## With the game
### Build the game 

From the project root, run:

```powershell
.\skate-3-without-copyright\BUILD_DEV.bat
```

See the [game README](skate-3-without-copyright/README.md) for more detailed information.

### Train
From project root run the code below

```powershell
python .\ml\train.py .\ml\data\human.jsonl --output .\ml\model.joblib
```

### Generate predictions in real time in the terminal 
From project root run the code below

```powershell
python .\ml\agent.py .\ml\model.joblib --listen 127.0.0.1:5005 --minimum-speed 6.2
```


### Launch the game from a separate terminal in agent mode

```powershell
$env:SKATE_ML_AGENT_ADDR = "127.0.0.1:5005"
$env:SKATE_ML_TRACE = Join-Path (Get-Location).Path "ml\data\gameplay-trace.log"
.\skate-3-without-copyright\PLAY.bat
```

### Finally, trigger agent mode (Make sure you have a a good bit of free space ahead of you as the model does not adapt to environment!)
Simply hit f11 to start agent mode and watch the model struggle!

### Check the statistical results of the model

```powershell
$output = Join-Path $env:TEMP ("skate-ml-check-{0}.joblib" -f [guid]::NewGuid())
python .\ml\train.py .\ml\data\human.jsonl --output $output
```

This will show you the amount of trick samples, the amount of different trick classes, and the continuous test mean absolute error. Please note that the trick samples are not the total data samples in the dataset. Only the data samples that included a trick being done. The dataset has 14,289 samples. 

### Dislaimer
Please note that this hasn't been tested on a device other than mine so if anything goes wrong in this process don't hesitate to just look at the statistical results of the model instead. 

## Without the game
### Train
From project root run the code below

```powershell
python .\ml\train.py .\ml\data\human.jsonl --output .\ml\model.joblib
```

### Check the statistical results of the model

```powershell
$output = Join-Path $env:TEMP ("skate-ml-check-{0}.joblib" -f [guid]::NewGuid())
python .\ml\train.py .\ml\data\human.jsonl --output $output
```

Note that this retrains the model rather than just printing the MAE of the model you already trained. This will show you the amount of trick samples, the amount of different trick classes, and the continuous test mean absolute error. Please note that the trick samples are not the total data samples in the dataset. Only the data samples that included a trick being done. The dataset has 14,289 samples. 