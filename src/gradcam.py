from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import build_transforms
from models import build_model


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM heatmap for corn leaf disease classifier.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--classes", default="configs/classes.json")
    parser.add_argument("--output", default="outputs/gradcam.jpg")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    import cv2
    import numpy as np
    import torch
    from PIL import Image

    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    target_layer = model.attention
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)

    _, transform = build_transforms(args.image_size)
    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    logits = model(tensor)
    class_idx = int(logits.argmax(dim=1).item())
    model.zero_grad()
    logits[0, class_idx].backward()

    act = activations[-1][0]
    grad = gradients[-1][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = (weights * act).sum(dim=0).clamp(min=0)
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.cpu().numpy()
    cam_np = cv2.resize(cam_np, (image.width, image.height))

    original = np.array(image)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.55 * original + 0.45 * heatmap)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(args.output)
    print(f"predicted={classes[class_idx]['zh_name']} saved={args.output}")


if __name__ == "__main__":
    main()
