import io
import json
import os

import numpy as np
import requests
import torch
from peft import PeftModel
from PIL import Image


SEEN_TASKS = [
    "turn_switch",
    "click_bell",
    "place_bread_behind",
    "place_bread_stand",
    "place_bowl_stand",
    "place_glue_stand",
    "place_mic_stand",
    "place_bell_stand",
]
LORA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loras")
TOP_K = 0
INFER_URL = "http://127.0.0.1:6666/infer"
HTTP_TIMEOUT = 240


def _to_pil(rgb_img):
    if isinstance(rgb_img, Image.Image):
        return rgb_img.convert("RGB")

    if isinstance(rgb_img, np.ndarray):
        arr = rgb_img
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return Image.fromarray(arr, mode="RGB")

    raise TypeError(f"Unsupported rgb_img type: {type(rgb_img)}")


def _adapter_path(lora_root, task_name):
    return os.path.join(lora_root, task_name, "lora_adapter")


def compute_task_weights(similarity_scores, top_k_override=None):
    if not similarity_scores:
        return {}

    task_names = list(similarity_scores.keys())
    scores = torch.tensor(
        [float(similarity_scores[name]) for name in task_names],
        dtype=torch.float32,
    )
    requested_top_k = TOP_K if top_k_override is None else int(top_k_override)
    k = min(requested_top_k, len(task_names))
    if k <= 0:
        return {}

    top_indices = torch.argsort(scores, descending=True)[:k]
    weights = torch.softmax(scores[top_indices], dim=0).tolist()
    top_tasks = [task_names[index.item()] for index in top_indices]
    return dict(zip(top_tasks, weights))


def _keep_available_adapters(task_weights, lora_root):
    available = {
        task_name: weight
        for task_name, weight in task_weights.items()
        if os.path.isdir(_adapter_path(lora_root, task_name))
    }
    total = sum(available.values())
    if total > 0:
        return {task_name: weight / total for task_name, weight in available.items()}
    return {}


def get_loras_weights(
    language_str,
    rgb_img,
    take_action_cnt,
    lora_dir_override=None,
    qwen_url_override=None,
    top_k_override=None,
    seen_tasks_override=None,
    default_task_override=None,
):
    lora_root = lora_dir_override or LORA_DIR
    infer_url = qwen_url_override or INFER_URL
    selected_top_k = TOP_K if top_k_override is None else int(top_k_override)
    selected_tasks = seen_tasks_override or SEEN_TASKS
    default_task = default_task_override or "click_bell"

    if selected_top_k == 0:
        return {default_task: 1.0}

    image = _to_pil(rgb_img)
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    response = requests.post(
        infer_url,
        data={
            "instruction": language_str,
            "take_action_cnt": str(int(take_action_cnt)),
            "seen_tasks": json.dumps(selected_tasks, ensure_ascii=False),
        },
        files={"image": ("obs.png", image_buffer, "image/png")},
        timeout=HTTP_TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Memory service HTTP {response.status_code}: {response.text}")

    result = response.json()
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(f"Memory service error: {result.get('error')}")

    task_weights = compute_task_weights(
        result.get("task_similarity", {}),
        top_k_override=selected_top_k,
    )
    return _keep_available_adapters(task_weights, lora_root)


def merge_multiple_lora_adapters(model, task_weights_dict, lora_dir_override=None):
    lora_root = lora_dir_override or LORA_DIR
    task_weights = _keep_available_adapters(task_weights_dict, lora_root)
    if not task_weights:
        return model

    first_task = next(iter(task_weights))
    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(
            model,
            _adapter_path(lora_root, first_task),
            adapter_name=f"lora_{first_task}",
        )

    adapter_names = []
    weights = []
    for task_name, weight in task_weights.items():
        adapter_name = f"lora_{task_name}"
        if adapter_name not in model.peft_config:
            model.load_adapter(
                _adapter_path(lora_root, task_name),
                adapter_name=adapter_name,
            )
        adapter_names.append(adapter_name)
        weights.append(weight)

    if "merged_fused_adapter" in model.peft_config:
        model.delete_adapter("merged_fused_adapter")

    if len(adapter_names) == 1:
        model.set_adapter(adapter_names[0])
        return model

    model.add_weighted_adapter(
        adapters=adapter_names,
        weights=weights,
        adapter_name="merged_fused_adapter",
        combination_type="linear",
    )
    model.set_adapter("merged_fused_adapter")
    return model


def unload_merge_lora(model):
    if hasattr(model, "peft_config") and "merged_fused_adapter" in model.peft_config:
        model.delete_adapter("merged_fused_adapter")
    return model
