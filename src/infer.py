from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import build_transforms
from diagnosis import load_knowledge_base, render_diagnosis
from models import build_model


def main():
    parser = argparse.ArgumentParser(description="Infer corn leaf disease with improved ConvNeXt-Tiny.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--classes", default="configs/classes.json")
    parser.add_argument("--knowledge-base", default="data/corn_disease_knowledge_base.json")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    import torch
    from PIL import Image

    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    _, transform = build_transforms(args.image_size)
    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    predictions = [
        {"label": classes[idx]["id"], "zh_name": classes[idx]["zh_name"], "score": float(score)}
        for idx, score in enumerate(probs)
    ]
    predictions.sort(key=lambda item: item["score"], reverse=True)
    kb = load_knowledge_base(args.knowledge_base)
    result = {
        "image": args.image,
        "predictions": predictions[:4],
        "diagnosis": render_diagnosis(predictions, kb),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
