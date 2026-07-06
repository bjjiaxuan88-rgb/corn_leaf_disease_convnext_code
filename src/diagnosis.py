from __future__ import annotations

import json
from pathlib import Path


def load_knowledge_base(path: str | Path) -> dict[str, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {item["label"]: item for item in data}


def render_diagnosis(
    predictions: list[dict],
    knowledge_base: dict[str, dict],
    confidence_threshold: float = 0.70,
    gap_threshold: float = 0.08,
) -> str:
    predictions = sorted(predictions, key=lambda item: float(item["score"]), reverse=True)
    if not predictions:
        return "未获得有效预测结果，请检查输入图像。"

    top = predictions[0]
    top_label = top["label"]
    top_score = float(top["score"])
    top_entry = knowledge_base[top_label]
    gap = 1.0
    if len(predictions) > 1:
        gap = top_score - float(predictions[1]["score"])

    top3 = "；".join(
        f"{knowledge_base[item['label']]['zh_name']}({float(item['score']):.2f})"
        for item in predictions[:3]
    )

    if top_score < confidence_threshold or gap < gap_threshold:
        second_text = ""
        if len(predictions) > 1:
            second_text = f"，且与{knowledge_base[predictions[1]['label']]['zh_name']}分数接近"
        return (
            f"当前图像无法给出完全可靠的确定诊断。模型最可能判断为{top_entry['zh_name']}，"
            f"置信度为{top_score:.2f}{second_text}。候选结果为：{top3}。"
            "建议重新拍摄叶片正反面，保持光照均匀，并结合田间实际症状进行人工确认。"
        )

    symptoms = "；".join(top_entry["symptoms"][:3])
    suggestions = "；".join(top_entry["suggestions"][:3])
    return (
        f"系统检测到该玉米叶片疑似为{top_entry['zh_name']}，置信度为{top_score:.2f}。"
        f"典型症状包括：{symptoms}。本次Top-3候选为：{top3}。"
        f"初步建议：{suggestions}。该结果仅作为课程实验和辅助诊断参考。"
    )
