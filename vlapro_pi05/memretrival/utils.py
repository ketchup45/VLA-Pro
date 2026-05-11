import numpy as np
import json
import os
import io
import requests
from PIL import Image
import torch 
import jax
import jax.numpy as jnp
import flax.traverse_util
from openpi.models import model as _model

#  [Content Obfuscated] 
seen_tasks = [
    "turn_switch",
    "click_bell",
    "place_bread_behind",
    "place_bread_stand",
    "place_bowl_stand",
    "place_glue_stand",
    "place_mic_stand",
    "place_bell_stand",
]
lora_dir = "/path/to/remote/work/policy/pi05_rag_new/memretrival/loras"
top_k = 0  
QWEN_URL = "http://127.0.0.1:6666/infer"
HTTP_TIMEOUT = 120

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

def compute_task_weights(similarity_scores):
    task_names_list = list(similarity_scores.keys())
    scores_list = list(similarity_scores.values())

    scores_tensor = torch.tensor(scores_list, dtype=torch.float32)
    k = min(top_k if top_k > 0 else len(scores_tensor), len(scores_tensor))
    sorted_indices = torch.argsort(scores_tensor, descending=True)
    
    top_k_indices = sorted_indices[:k]
    top_k_scores = scores_tensor[top_k_indices]
    softmax_scores = torch.softmax(top_k_scores, dim=0)

    top_task_names = [task_names_list[idx.item()] for idx in top_k_indices]
    task_weights = softmax_scores.tolist()
    return dict(zip(top_task_names, task_weights))

def get_loras_weights(language_str: str, rgb_img: Image.Image, take_action_cnt) -> dict:
    if top_k == 0:
        return {"turn_switch": 1.0}

    pil_img = _to_pil(rgb_img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    files = {"image": ("obs.png", buf, "image/png")}
    data = {
        "instruction": language_str,
        "take_action_cnt": str(int(take_action_cnt)),
        "seen_tasks": json.dumps(seen_tasks, ensure_ascii=False),
    }

    try:
        resp = requests.post(QWEN_URL, data=data, files=files, timeout=HTTP_TIMEOUT)
        if resp.status_code != 200:
            return {}
        out = resp.json()
        if isinstance(out, dict) and "error" in out:
            return {}
        task_similarity = out.get("task_similarity", {})
        return compute_task_weights(task_similarity)
    except Exception:
        return {}

def apply_merged_lora_to_model(pi0_instance, task_weights_dict):
    """
     [Content Obfuscated] ：
    1.  [Content Obfuscated]  LoRA  [Content Obfuscated] 。
    2.  [Content Obfuscated]  LoRA  [Content Obfuscated]  Base  [Content Obfuscated] 。
    """
    base_params = pi0_instance.get_base_params()
    #  [Content Obfuscated]  Base  [Content Obfuscated] 
    flat_base = flax.traverse_util.flatten_dict(base_params, sep="/")
    
    #  [Content Obfuscated]  LoRA  [Content Obfuscated]  ( [Content Obfuscated] )
    merged_lora_flat = {}

    #  [Content Obfuscated]  LoRA
    for task_name, weight in task_weights_dict.items():
        lora_path = os.path.join(lora_dir, task_name, "params")
        if not os.path.exists(lora_path):
            continue
            
        #  [Content Obfuscated]  LoRA  [Content Obfuscated]  ( [Content Obfuscated]  LoRA  [Content Obfuscated] )
        lora_p = _model.restore_params(lora_path, dtype=jnp.bfloat16)
        flat_lora = flax.traverse_util.flatten_dict(lora_p, sep="/")
        
        #  [Content Obfuscated] 
        for k, v in flat_lora.items():
            val = v.astype(jnp.bfloat16) * weight
            if k in merged_lora_flat:
                merged_lora_flat[k] += val
            else:
                merged_lora_flat[k] = val

    #  [Content Obfuscated] ： [Content Obfuscated]  Base  [Content Obfuscated] ， [Content Obfuscated] / [Content Obfuscated]  LoRA  [Content Obfuscated] 
    #  [Content Obfuscated]  Base  [Content Obfuscated] 
    final_flat_params = dict(flat_base)
    #  [Content Obfuscated]  LoRA  [Content Obfuscated] / [Content Obfuscated] 
    for k, v in merged_lora_flat.items():
        final_flat_params[k] = v

    #  [Content Obfuscated] 
    final_params = flax.traverse_util.unflatten_dict(final_flat_params, sep="/")

    #  [Content Obfuscated]  PI0  [Content Obfuscated] 
    pi0_instance.update_params(final_params)

def unload_lora_from_model(pi0_instance):
    """ [Content Obfuscated]  Base  [Content Obfuscated] """
    base_params = pi0_instance.get_base_params()
    pi0_instance.update_params(base_params)