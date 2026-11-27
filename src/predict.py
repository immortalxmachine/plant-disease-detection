# predict.py
"""
Single-image inference for the Multimodal Plant Disease Model.

Usage (CLI):
    python predict.py --image path/to/leaf.jpg --temperature 25.0 --humidity 80.0

Usage (Python API):
    from predict import predict
    result = predict("leaf.jpg", temperature=25.0, humidity=80.0)
    print(result)
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import (
    MODEL_DIR, IMAGE_SIZE, IDX_TO_CLASS,
    TEMP_MEAN, TEMP_STD, HUMIDITY_MEAN, HUMIDITY_STD,
)
from model import PlantDiseaseModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Eval transform (same as in dataloader)
_TRANSFORM = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.1)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])


def _load_model() -> PlantDiseaseModel:
    import os
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pth")
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model = PlantDiseaseModel()
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return model


def predict(image_path: str,
            temperature: float,
            humidity:    float,
            top_k:       int = 3) -> dict:
    """
    Predict disease from a leaf image + environmental measurements.

    Args:
        image_path  : Path to leaf image file.
        temperature : Ambient temperature in °C.
        humidity    : Relative humidity in %.
        top_k       : Return top-k predictions.

    Returns:
        dict with keys:
          'predicted_class'  – most likely disease label
          'confidence'       – probability of top prediction (0–1)
          'top_k'            – list of (label, probability) tuples
    """
    model = _load_model()

    # Image
    img = Image.open(image_path).convert("RGB")
    img_t = _TRANSFORM(img).unsqueeze(0).to(DEVICE)

    # Env features
    temp_n     = (temperature - TEMP_MEAN)     / TEMP_STD
    humidity_n = (humidity    - HUMIDITY_MEAN) / HUMIDITY_STD
    env_t = torch.tensor([[temp_n, humidity_n]], dtype=torch.float32).to(DEVICE)

    # Forward pass
    with torch.no_grad():
        logits = model(img_t, env_t)
        probs  = F.softmax(logits, dim=1).squeeze(0)

    # Top-k
    topk_probs, topk_idxs = probs.topk(min(top_k, len(IDX_TO_CLASS)))
    topk_list = [
        (IDX_TO_CLASS[idx.item()], round(prob.item(), 4))
        for idx, prob in zip(topk_idxs, topk_probs)
    ]

    return {
        "predicted_class": topk_list[0][0],
        "confidence":      topk_list[0][1],
        "top_k":           topk_list,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plant Disease Prediction")
    parser.add_argument("--image",       required=True,  help="Path to leaf image")
    parser.add_argument("--temperature", required=True,  type=float, help="Temperature in °C")
    parser.add_argument("--humidity",    required=True,  type=float, help="Relative humidity %%")
    parser.add_argument("--top_k",       default=3,      type=int,   help="Number of top predictions")
    args = parser.parse_args()

    result = predict(args.image, args.temperature, args.humidity, args.top_k)

    print(f"\n{'='*50}")
    print(f"  Predicted Disease : {result['predicted_class']}")
    print(f"  Confidence        : {result['confidence']*100:.2f}%")
    print(f"\n  Top-{args.top_k} Predictions:")
    for rank, (label, prob) in enumerate(result["top_k"], 1):
        bar = "█" * int(prob * 30)
        print(f"    {rank}. {label:35s}  {prob*100:5.1f}%  {bar}")
    print(f"{'='*50}\n")
