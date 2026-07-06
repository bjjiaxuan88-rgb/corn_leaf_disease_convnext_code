from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnosis import load_knowledge_base, render_diagnosis


def main():
    parser = argparse.ArgumentParser(description="Generate diagnosis text without model checkpoint.")
    parser.add_argument("--label", default="Corn_Common_rust")
    parser.add_argument("--score", type=float, default=0.91)
    parser.add_argument("--knowledge-base", default=str(ROOT / "data" / "corn_disease_knowledge_base.json"))
    args = parser.parse_args()

    kb = load_knowledge_base(args.knowledge_base)
    predictions = [{"label": args.label, "score": args.score}]
    for label in kb:
        if label != args.label:
            predictions.append({"label": label, "score": round((1.0 - args.score) / 3, 4)})
    print(json.dumps({"predictions": predictions, "diagnosis": render_diagnosis(predictions, kb)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
