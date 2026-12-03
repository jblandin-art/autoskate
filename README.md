# AutoSkate

Copyright dislaimer - This repo contains no original source code from Skate 3, and instead uses an imitation of it's mechanics. It also contains no game assets from Skate 3 and requires a licensed copy in order to play the game.  

In order reproduce my results, follow these steps. You don't have to play the game to use the model you can simply look at the mean absolute error after training. I've included a different set of instructions for if you want to play the game or not. 

## Install Dependencies

The model was tested with Python 3.13.17. From the project root, run:

```powershell
python -m pip install -r .\ml\requirements.txt
```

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





## With the game
### Acquire the game
This repo does not contain the game files you need to build the game. You'll need to get your own copy of the Xbox 360 version of the game and build the assets with that copy. The [game README](skate-3-without-copyright/README.md) has more information on how to prepare the assets for build. Once you've extracted your game files then copy the "data" folder into "skate-3-without-copyright" and you should be good to build. 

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
