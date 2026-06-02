import io
import json
import re
import threading
import time
import traceback
import os
import base64
import math
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import uvicorn
from openai import OpenAI

# =========================
# Configuration
# =========================

# --- 1. Chat/Vision API Config ---
CHAT_API_BASE_URL = "https://api.example.com/v1"
CHAT_API_KEY = "sk-************************************************"
CHAT_MODEL_NAME = "gemini-3-flash-preview" #gemini-2.5-flash #gemini-3-flash-preview

# --- 2. Embedding API Config ---
EMB_API_BASE_URL = "https://api.example.com/v1"
EMB_API_KEY = "sk-***********************"
EMB_MODEL_NAME = "GLM-Embedding-2"

CONNECT_PORT = 6666 #7777 #6666 #

# Cache and weights configuration
MAX_TURN_PAIRS = 30
SEEN_DESC_DIR = "/path/to/RoboTwin/policy/vlapro_rdt1b/rag/seen_descriptions"

# Fields participating in similarity calculation
SIM_FIELDS = ["action", "ee_orientation", "entity_shape", "target_point"]

# =========================
# Prompt
# =========================
SYSTEM_PROMPT = """Role: Embodied AI subtask target-point predictor with vision-language input.

Task: Given one image and one instruction, output ONE JSON describing the CURRENT subtask target point only. Do not output any extra text.

Output must be a single strictly valid JSON object with exactly this schema:
{
  "subtask": "sentence",
  "action": "word",
  "entity_shape": "word",
  "ee_orientation": "word",
  "target_point": "word"
}

Allowed Definitions:
- subtask: A concise verb-noun phrase describing the current subtask.
Allowed Enum Values:
- action: [pick, place, press, push, drag]
   (action is the current subtask implied by the image and full instruction.)
   - the full instruction may contain multiple steps; choose only the current step.
   - [CRITICAL] "place" action only happen when gripper in the iamge is holding an object.
- entity_shape: [open_container, lying_cylindrical, upright_cylindrical, cuboid, spherical, handle, other]
    - open_container: Hollow objects with an accessible top rim. Priority over lying_cylindrical.
    - Note: Must be "other" if action is not "pick".
- ee_orientation: [vertical, horizontal]
    - vertical: Gripper approaches from directly above (top-down).
    - horizontal: Gripper approaches from the side (parallel to the table)
    - [CRITICAL] If the Gripper in image is holding an object, Judged by the fingertip-to-table relationship, regardless of object orientation:
- target_point: [front, back, left, right, center, midpoint, end, top, rim]

Hard constraints:
1) Output JSON only. No markdown, no comments, no trailing commas.
2) Do not add/remove keys. Keep exactly the keys shown above.
3) Use ONLY one of the allowed enum values.
"""

#- Note: Must be "other" if action is not "pick".

USER_QUERY_TEMPLATE = """# Current Request
Input Image: [The Image Provided]
Full task Instruction: "{user_instruction}"
Generate the current subtask's JSON description:"""


# =========================
# Global objects and client initialization
# =========================

chat_client = OpenAI(
    base_url=CHAT_API_BASE_URL,
    api_key=CHAT_API_KEY,
)

emb_client = OpenAI(
    base_url=EMB_API_BASE_URL,
    api_key=EMB_API_KEY
)

_SEEN_EMB_CACHE = {}


# =========================
# Helper functions: Basic processing
# =========================
def pil_to_base64(img: Image.Image) -> str:
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def extract_and_parse_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    pattern = r"(\{.*\}|\[.*\])"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    if "```" in text:
        clean_text = text.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(clean_text)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from model output: {text[:100]}...")


def _log_description(parsed: dict, instruction: str, take_action_cnt: int):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 80)
    print(f"[{ts}] take_action_cnt={take_action_cnt}")
    print(f"Instruction: {instruction}")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))


# =========================
# Similarity calculation core logic
# =========================
def _field_to_text(field: str, value: str) -> str:
    v = str(value).strip()
    return f"{field}={v}"


def _normalize_vector(vec: list) -> list:
    if not vec:
        return []
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        return [x / norm for x in vec]
    return vec


def _calculate_dot_product(v1: list, v2: list) -> float:
    if len(v1) != len(v2):
        return 0.0
    return sum(a * b for a, b in zip(v1, v2))


def _encode_text(text: str) -> list:
    try:
        response = emb_client.embeddings.create(
            model=EMB_MODEL_NAME,
            input=[text]
        )
        embedding_list = response.data[0].embedding
        return _normalize_vector(embedding_list)
    except Exception as e:
        print(f"[Embedding Error] text='{text}' err={e}")
        raise e


def _encode_fields(desc: dict) -> dict:
    out = {}
    for f in SIM_FIELDS:
        val = desc.get(f, "")
        out[f] = _encode_text(_field_to_text(f, val))
    return out


def _load_seen_embeddings_for_task(task_name: str):
    path = os.path.join(SEEN_DESC_DIR, f"{task_name}.json")
    if not os.path.exists(path):
        return None

    mtime = os.path.getmtime(path)
    cached = _SEEN_EMB_CACHE.get(task_name, None)
    if cached is not None and cached.get("mtime", None) == mtime:
        return cached["steps"]

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        raw_stripped = raw.strip()
        if not raw_stripped:
            return None
        data = json.loads(raw_stripped)
    except Exception as e:
        print(f"[WARN] bad json file: {path} err={e}", flush=True)
        return None

    if not isinstance(data, list):
        return None

    print(f"Computing embeddings via API for task: {task_name} ...")
    steps = []
    for item in data:
        if not isinstance(item, dict):
            continue
        step_embs = {}
        for fkey in SIM_FIELDS:
            step_embs[fkey] = _encode_text(_field_to_text(fkey, item.get(fkey, "")))
        steps.append(step_embs)

    _SEEN_EMB_CACHE[task_name] = {"mtime": mtime, "steps": steps}
    return steps


def _weighted_similarity(pred_vecs: dict, step_vecs: dict, pred_action: str) -> float:
    """
    Calculate weighted cosine similarity based on the required dynamic weights
    """
    # 1. Set default weights
    weights = {
        "action": 0.35,
        "ee_orientation": 0.15,
        "entity_shape": 0.15,
        "target_point": 0.15,
    }

    # 2. Adjust weights according to action
    action_clean = str(pred_action).strip().lower()
    if action_clean == "pick":
        weights["entity_shape"] = 0.35
    elif action_clean == "place":
        weights["target_point"] = 0.35
    elif action_clean == "push":
        weights["ee_orientation"] = 0.35

    s = 0.0
    for fkey in SIM_FIELDS:
        w = float(weights.get(fkey, 0.0))
        pv = pred_vecs.get(fkey)
        sv = step_vecs.get(fkey)
        
        if pv and sv:
            sim = _calculate_dot_product(pv, sv)
            s += w * sim
            
    return float(s)


def compute_seen_similarity(pred_description: dict, seen_tasks: list) -> dict:
    if not isinstance(pred_description, dict):
        return {str(t): 0.0 for t in seen_tasks}

    try:
        pred_vecs = _encode_fields(pred_description)
        # Get the current predicted action to calculate weights
        pred_action = pred_description.get("action", "")
    except Exception as e:
        print(f"[WARN] Failed to encode current prediction: {e}")
        return {str(t): 0.0 for t in seen_tasks}

    scores = {}
    for t in seen_tasks:
        try:
            steps = _load_seen_embeddings_for_task(t)
        except Exception as e:
            print(f"[WARN] Failed to load/encode task {t}: {e}")
            steps = None

        if not steps:
            scores[t] = 0.0
            continue

        max_sim = -1e9
        for step_vecs in steps:
            ws = _weighted_similarity(pred_vecs, step_vecs, pred_action)
            if ws > max_sim:
                max_sim = ws
        scores[t] = float(max_sim)
    return scores


# =========================
# Server State & Routes
# =========================
app = FastAPI()

_state_lock = threading.Lock()
_messages = None 

def _reset_context():
    global _messages
    _messages = []


def _trim_context_if_needed():
    global _messages
    if _messages is None:
        return
    max_items = MAX_TURN_PAIRS * 2
    if len(_messages) > max_items:
        _messages = _messages[-max_items:]


def _generate_step(pil_img: Image.Image, instruction: str) -> str:
    global _messages
    base64_image = pil_to_base64(pil_img)
    full_text_prompt = f"{SYSTEM_PROMPT}\n\n{USER_QUERY_TEMPLATE.format(user_instruction=instruction)}"
    
    new_user_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": full_text_prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            }
        ],
    }
    _messages.append(new_user_message)
    _trim_context_if_needed()

    try:
        resp = chat_client.chat.completions.create(
            model=CHAT_MODEL_NAME,
            messages=_messages
        )
        output_text = resp.choices[0].message.content.strip()
    except Exception as e:
        _messages.pop()
        raise e

    _messages.append({"role": "assistant", "content": output_text})
    _trim_context_if_needed()
    return output_text


@app.on_event("startup")
def _startup():
    _reset_context()
    print(f"Server started on port {CONNECT_PORT}")


@app.post("/infer")
async def infer(
    instruction: str = Form(...),
    take_action_cnt: int = Form(...),
    seen_tasks: str = Form("[]"),
    image: UploadFile = File(...),
):
    try:
        seen_tasks_list = json.loads(seen_tasks)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": "invalid seen_tasks"})

    img_bytes = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": "invalid image"})

    with _state_lock:
        if take_action_cnt == 0 or _messages is None:
            _reset_context()

        raw_output = ""
        try:
            raw_output = _generate_step(pil_img, instruction)
            pred_description = extract_and_parse_json(raw_output)
            _log_description(pred_description, instruction, take_action_cnt)

            sim_scores = compute_seen_similarity(pred_description, seen_tasks_list)
            print(f"Similarity Scores: {sim_scores}")

            return JSONResponse(status_code=200, content={
                "task_similarity": sim_scores,
                "pred_description": pred_description,
            })

        except Exception:
            tb = traceback.format_exc()
            print(f"\n[INFER ERROR]\n{tb}")
            return JSONResponse(status_code=500, content={"error": "server_exception", "traceback": tb})

def main():
    uvicorn.run(app, host="0.0.0.0", port=CONNECT_PORT, log_level="info")

if __name__ == "__main__":
    main()