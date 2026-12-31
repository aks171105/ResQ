# ResQ

Flood and landslide early-warning prototype for Uttarakhand. The FloodSense AI dashboard displays simulated readings or live data from an Arduino Nano.

## Run locally

With Python installed, run these commands from the repository root.

```sh
python -m pip install -r requirement.txt
python app.py
```

Open http://localhost:5000. The simulator starts automatically. For live readings, follow the wiring notes in [the Arduino sketch](flood_landslide.ino), upload it to the Nano and select the serial port in the dashboard.

## Model

The trained model and scaler are included in `model/`. Run `python train_model.py` to retrain using the synthetic dataset in `data/`.

The model was evaluated on synthetic data. Its scores do not establish real-world reliability. Use this prototype for demonstrations only.
