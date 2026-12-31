from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model = smp.Unet("resnet18", encoder_weights=None, classes=7)
weights = Path(__file__).with_name("best_model.pth")
model.load_state_dict(torch.load(weights, map_location="cpu"))
model.to(device).eval()

COLORS = np.array([[50, 205, 50], [210, 180, 140], [128, 128, 128], [0, 0, 255],
                   [0, 100, 0], [255, 215, 0], [255, 0, 0]], dtype=np.uint8)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def segment(img):
    """Predict the whole photo in 512x512 tiles."""
    h, w = img.shape[:2]
    big = cv2.copyMakeBorder(img, 0, -h % 512, 0, -w % 512, cv2.BORDER_REFLECT_101)
    out = np.zeros(big.shape[:2], np.uint8)
    for r in range(0, big.shape[0], 512):
        for c in range(0, big.shape[1], 512):
            x = torch.from_numpy(big[r:r+512, c:c+512].copy()).permute(2, 0, 1) / 255
            with torch.no_grad():
                p = model(((x - MEAN) / STD)[None].to(device)).argmax(1)[0]
            out[r:r+512, c:c+512] = p.cpu().numpy()
    return out[:h, :w]


def find_spot(pred):
    """Return (dsi, x, y, radius) of the best landing circle, or None."""
    safe = np.isin(pred, [0, 1]).astype(np.uint8)
    dist = cv2.distanceTransform(np.pad(safe, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    n, regions, stats, _ = cv2.connectedComponentsWithStats(safe)
    best = None
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        if min(w, h) < 120:
            continue
        d = np.where(regions[y:y+h, x:x+w] == k, dist[y:y+h, x:x+w], 0)
        r = d.max()
        if r < 60:
            continue
        cy, cx = np.unravel_index(d.argmax(), d.shape)
        cx, cy = int(cx + x), int(cy + y)
        circle = cv2.circle(np.zeros_like(safe), (cx, cy), int(r), 1, -1)
        terrain = np.where(pred[circle == 1] == 0, 1.0, 0.8).mean()
        dsi = 100 * (0.7 * min(r / 500, 1) + 0.3 * terrain)
        if best is None or (dsi, r) > (best[0], best[3]):
            best = (dsi, cx, cy, r)
    return best


def analyse(photo):
    if photo is None:
        return None, None, "Upload a photo first"
    h, w = photo.shape[:2]
    img = cv2.resize(photo, (3000, round(h * 3000 / w)))
    pred = segment(img)
    overlay = cv2.addWeighted(img, 0.5, COLORS[pred], 0.5, 0)
    result, spot = img.copy(), find_spot(pred)
    if spot is None:
        return overlay, result, "No safe spot: keep searching"
    dsi, cx, cy, r = spot
    cv2.circle(result, (cx, cy), int(r), (0, 255, 255), 12)
    cv2.drawMarker(result, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 80, 10)
    return overlay, result, f"Recommended spot, DSI = {dsi:.0f}/100"


gr.Interface(
    analyse,
    gr.Image(label="Aerial photo"),
    [gr.Image(label="Segmentation"), gr.Image(label="Landing spot"), gr.Textbox(label="Decision")],
    title="Vision-Based UAV Emergency Landing (Prototype)",
).launch()
