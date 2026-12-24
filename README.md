# VehicleDamageAI

Upload a photo of a damaged car to see which parts are damaged, how severe the damage is and a rough repair cost.

**[Try it in your browser](https://aalezz.github.io/demos/car-damage/)**. Both models run on your device, so your photo is not uploaded.

![Example result](docs/example.jpg)

This repository holds the trained models, the scripts that train and test them, and a full web app with an API.

## Results

Measured on photos that were not used for training.

| Step | Model | Result |
|---|---|---|
| Find the damaged parts | YOLOv8s | **0.455 mAP50**, 0.260 mAP50-95 on 127 photos |
| Rate the severity | ConvNeXt Nano | **74.2% accuracy**, 0.736 macro F1 on 248 photos. Always guessing the most common level gives 36.7% |

Average precision (AP50) for each part:

| Windshield | Bonnet (hood) | Boot (trunk) | Light | Bumper | Door | Fender |
|---|---|---|---|---|---|---|
| 0.74 | 0.55 | 0.54 | 0.38 | 0.36 | 0.34 | 0.26 |

**How to read this**

- The part finder is the weaker half. With the setting used in the app, it finds 46% of the damaged parts, and 46% of the parts it marks are right. It is best on windscreens and weakest on fenders.
- Severity is hardest in the middle: the model recognises 82% of minor, 60% of moderate and 79% of severe damage. It confuses minor with severe in only 3 of 248 photos.
- I checked the severity test for copies as well. Two of the 248 photos also appear in training as resized copies. Without them the accuracy is 74.0%, so they do not explain the result.
- The repair cost comes from a fixed price table, not from a model. It is a rough guide, not a quote.

## What I fixed along the way

- **Copies of one photo in training and test.** The original split of the detector's data had 116 photos with copies on both sides, which makes a model look better than it is. The training script groups copies, by file name and by picture, and makes a new split.
- **Wrong boxes.** The label files mix boxes and outlines. YOLO reads the boxes in such files as outlines, so every label is now converted to a clean box first.
- **Severity guessed from size.** An earlier version called a large damaged area "severe" and then trained a model to repeat that rule. It now learns from photos that people labelled.
- **Choosing a model.** Three small models were compared on validation photos (macro F1: EfficientNetV2-B0 0.642, ConvNeXt Nano 0.759, TinyViT-11M 0.741). The choice was made on the validation photos, not on the test photos.

## Run the web app

You need Python 3.10 or later.

```bash
git clone https://github.com/Aalezz/VehicleDamageAI.git
cd VehicleDamageAI
pip install -r requirements.txt
cp .env.example .env        # set SECRET_KEY to a long random text
uvicorn app.main:app
```

Open http://localhost:8000 for the app and http://localhost:8000/docs for the API. Or run `docker compose up --build`.

The app adds what the demo does not have:

- a heatmap of what the severity model looked at
- inspections of several photos, with a grade from A to E and a PDF report
- prices adjusted to the car's make, age and country, and a VIN lookup
- accounts, API keys, monthly limits and optional Stripe payments. Payments are off until you add your own keys.

```bash
curl -X POST localhost:8000/api/v1/assess -H "X-API-Key: vda_..." -F 'file=@car.jpg'
```

## Train the models again

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/VehicleDamageAI/blob/main/training/colab.ipynb) Takes about an hour and a quarter on a free GPU.

| File | What it does |
|---|---|
| `training/train_detector.py` | Cleans the labels, makes the split, trains and tests YOLOv8s |
| `training/train_severity.py` | Compares three models, tests the best one |
| `training/check_copies.py` | Looks for near-copies between the severity training and test photos |
| `training/export_demo.py` | Converts both models to ONNX for the browser demo |
| `app/ml/pipeline.py` | Runs both models and adds the prices |
| `demo/` | The same steps in JavaScript. Run `export_demo.py` first to create the two model files |

## Tests

```bash
DEMO_MODE=true pytest
```

They cover accounts, limits, the API, the demo's prices and what happens when a model file is missing. They do not need a GPU. The browser version was compared with the Python app on 24 test photos, and both marked the same parts on all of them.

## Limits

- Works best on one clear, close photo of the damage. Damage under the bodywork cannot be seen.
- Seven parts only: bonnet, bumper, boot, door, fender, light and windscreen.
- The part finder expects a damaged car. On a car that is fine it can still mark a part.
- The detector learned from small photos (about 256 pixels), and none are known to be from Saudi roads.

## Next steps

- Collect and label local photos, and test on them.
- Tell scratches, dents and broken glass apart.
- Replace the price table with prices from real repair invoices.

## Data and licences

- Detector photos: [Car Damage Detection](https://universe.roboflow.com/capstone-nh0nc/car-damage-detection-t0g92) on Roboflow Universe, CC BY 4.0.
- Severity photos: [Car damage severity dataset](https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset) by Prajwal Bhamere on Kaggle. The photos are not included here.
- The code in this repository is [MIT](LICENSE). Ultralytics YOLO, which the detector uses, is [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), so check its terms before using the detector in a closed product.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io)
