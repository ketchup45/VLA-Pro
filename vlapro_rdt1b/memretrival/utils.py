import numpy as np

import json
import os
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModel, AutoModelForVision2Seq
from peft import PeftModel
import io
import requests

# Configuration section
seen_tasks = [
    #"seen_base6k",
    "orange_bowl"
]
lora_dir = "/path/to/vlapro_rdt1b/rag/loras"  # LoRA adapter storage root directory
top_k = 0  # Return top k most similar tasks


# Fixed config: do not use command line arguments
QWEN_URL = "http://127.0.0.1:6666/infer" #127.0.0.1
HTTP_TIMEOUT = 240

def _to_pil(rgb_img):
    # rgb_img: numpy.ndarray or PIL.Image
    if isinstance(rgb_img, Image.Image):
        return rgb_img.convert("RGB")

    if isinstance(rgb_img, np.ndarray):
        arr = rgb_img
        # Common case: HWC uint8
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)

        # If CHW, convert to HWC
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))

        # If single channel, expand to 3 channels
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)

        return Image.fromarray(arr, mode="RGB")

    raise TypeError(f"Unsupported rgb_img type: {type(rgb_img)}")

def compute_task_weights(similarity_scores):
    task_names_list = list(similarity_scores.keys())
    scores_list = list(similarity_scores.values())

    scores_tensor = torch.tensor(scores_list, dtype=torch.float32)
    k = min(top_k, len(scores_tensor))
    sorted_indices = torch.argsort(scores_tensor, descending=True)  # Indices sorted in descending order
    
    top_k_indices = sorted_indices[:k]
    top_k_scores = scores_tensor[top_k_indices]

    softmax_scores = torch.softmax(top_k_scores, dim=0)

    top_task_names = [task_names_list[idx.item()] for idx in top_k_indices]
    
    task_weights = softmax_scores.tolist()
    result = dict(zip(top_task_names, task_weights))
    
    return result


def get_loras_weights(language_str: str, rgb_img: Image.Image, take_action_cnt) -> dict:
    """
    Test version: send (language_str, rgb_img, take_action_cnt) to qwen HTTP service,
    get the JSON returned by qwen, and generate a dict based on similarity containing task names and corresponding weights.
    """
    if top_k == 0:
        return {"orange_bowl": 1.0}

    # 1) PIL -> PNG bytes (without saving to disk)
    pil_img = _to_pil(rgb_img)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    # 2) multipart/form-data
    files = {
        "image": ("obs.png", buf, "image/png")
    }
    data = {
        "instruction": language_str,
        "take_action_cnt": str(int(take_action_cnt)),
        "seen_tasks": json.dumps(seen_tasks, ensure_ascii=False),  # seen_tasks is a globally defined task list
    }

    # 3) HTTP call
    resp = requests.post(QWEN_URL, data=data, files=files, timeout=HTTP_TIMEOUT)
    
    # If returned status code is not 200, print error and raise exception
    if resp.status_code != 200:
        raise RuntimeError(f"Qwen HTTP {resp.status_code}: {resp.text}")

    # 4) Parse returned JSON (assuming the return is a JSON formatted dictionary)
    out = resp.json()

    # 5) If there is an "error" field in the return result, raise an exception
    if isinstance(out, dict) and "error" in out:
        raise RuntimeError(f"Qwen server error: {out.get('error')}\nraw_output={out.get('raw_output','')}")

    # Assuming out is the task description dictionary
    task_similarity = out.get("task_similarity", {})  # This is the actual similarity dictionary you need

    # Get the weights of the top_k tasks by similarity
    task_weights = compute_task_weights(task_similarity)

    return task_weights


def merge_multiple_lora_adapters(model, task_weights_dict):
    # 1. Ensure the base model is wrapped only once
    if not isinstance(model, PeftModel):
        # First time using it, we need to find a LoRA to initialize the PeftModel structure
        first_task = list(task_weights_dict.keys())[0]
        lora_path = os.path.join(lora_dir, first_task)
        print(f"Initializing PeftModel with {first_task}")
        # Only from_pretrained can be used here
        model = PeftModel.from_pretrained(model, lora_path, adapter_name=f"lora_{first_task}")
    
    # 2. For all subsequent adapters, use load_adapter
    adapter_names = []
    weights = []
    
    for task_name, weight in task_weights_dict.items():
        adapter_name = f"lora_{task_name}"
        if adapter_name not in model.peft_config:
            lora_path = os.path.join(lora_dir, task_name)
            print(f"Adding new adapter: {adapter_name}")
            # Note: load_adapter method of model object is used here
            model.load_adapter(lora_path, adapter_name=adapter_name)
        
        adapter_names.append(adapter_name)
        weights.append(weight)
    
    # 3. Merge and activate
    # Before each merge, delete old merged layer to prevent name conflicts
    if "merged_fused_adapter" in model.peft_config:
        model.delete_adapter("merged_fused_adapter")
        
    model.add_weighted_adapter(
        adapters=adapter_names,
        weights=weights,
        adapter_name="merged_fused_adapter",
        combination_type="linear"
    )
    model.set_adapter("merged_fused_adapter")
    
    return model


def unload_merge_lora(model):
    if hasattr(model, "set_adapter"):
        try:
            print("set defalut adapter")
            model.set_adapter("default")
        except Exception:
            pass
    if hasattr(model, "peft_config") and "merged_fused_adapter" in model.peft_config:
        if hasattr(model, "delete_adapter"):
            model.delete_adapter("merged_fused_adapter")
    return model