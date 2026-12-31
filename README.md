# Vision-Based Emergency Safe Landing System for UAVs

A prototype that segments an aerial image and suggests an emergency landing spot.
It does not control a drone and has not been flight tested.

## How it works
1. U-Net (ResNet18 encoder, pretrained on ImageNet) labels each pixel as one of 7 classes:
   grass, bare soil, roads, water, trees, buildings, other obstacles.
2. The largest clear circle is found in each grass or soil region.
3. Each circle gets a Dynamic Safety Index (our own design): 70% size, 30% terrain.

## Results (test set, 40 images / 960 patches)
Mean IoU: **0.774**

| Grass | Bare soil | Roads | Water | Trees | Buildings | Other |
|---|---|---|---|---|---|---|
| 0.88 | 0.75 | 0.91 | 0.93 | 0.67 | 0.70 | 0.57 |

## Files
- `notebooks/`: preprocessing, training and demo (Kaggle)
- `app.py`: web app
- `requirements.txt`: libraries

## Run the app
1. `pip install -r requirements.txt`
2. Download `best_model.pth` from this repository's Releases and put it next to `app.py`.
3. `python app.py` and open the link shown.

## Dataset
Semantic Drone Dataset (TU Graz), used via Kaggle (AWSAF49). It is not included here.

## Limitations
Small obstacles can be missed, spot size is in pixels, and slope is not checked.
