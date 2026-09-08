import base64
import io
import json
import math
import os
import re
import threading
import time
import traceback

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from openai import OpenAI
from PIL import Image


CHAT_API_BASE_URL = os.environ.get("CHAT_API_BASE_URL", "https://api.example.com/v1")
CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "EMPTY")
CHAT_MODEL_NAME = os.environ.get("CHAT_MODEL_NAME", "gemini-3-flash-preview")

EMB_API_BASE_URL = os.environ.get("EMB_API_BASE_URL", "https://api.example.com/v1")
EMB_API_KEY = os.environ.get("EMB_API_KEY", "EMPTY")
EMB_MODEL_NAME = os.environ.get("EMB_MODEL_NAME", "GLM-Embedding-2")

CONNECT_PORT = int(os.environ.get("MEM_PORT", "6666"))
MAX_TURN_PAIRS = 30
SEEN_DESC_DIR = os.environ.get(
    "SEEN_DESC_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen_descriptions"),
)
SIM_FIELDS = ["action", "ee_orientation", "entity_shape", "target_point"]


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
  - Select the current step when the full instruction contains multiple steps.
  - "place" only applies when the gripper is holding an object in the image.
- entity_shape: [open_container, lying_cylindrical, upright_cylindrical, cuboid, spherical, handle, other]
  - open_container has priority over lying_cylindrical.
  - Use "other" when action is not "pick".
- ee_orientation: [vertical, horizontal]
  - vertical: top-down approach.
  - horizontal: side approach parallel to the table.
  - If holding an object, judge from the fingertip-to-table relationship.
- target_point: [front, back, left, right, center, midpoint, end, top, rim]

Hard constraints:
1) Output JSON only. No markdown, comments, or trailing commas.
2) Keep exactly the five keys shown above.
3) Use only the allowed enum values.
"""

USER_QUERY_TEMPLATE = """# Current Request
Input Image: [The Image Provided]
Full task Instruction: "{user_instruction}"
Generate the current subtask's JSON description:"""


chat_client = OpenAI(base_url=CHAT_API_BASE_URL, api_key=CHAT_API_KEY)
emb_client = OpenAI(base_url=EMB_API_BASE_URL, api_key=EMB_API_KEY)

_SEEN_EMB_CACHE = {}
_state_lock = threading.Lock()
_messages = None
app = FastAPI()


def pil_to_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_and_parse_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    if "```" in text:
        clean_text = text.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(clean_text)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from model output: {text[:100]}...")


def _log_description(description, instruction, take_action_cnt):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 80)
    print(f"[{timestamp}] take_action_cnt={take_action_cnt}")
    print(f"Instruction: {instruction}")
    print(json.dumps(description, ensure_ascii=False, indent=2))


def _normalize_vector(vector):
    if not vector:
        return []
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def _encode_text(text):
    response = emb_client.embeddings.create(model=EMB_MODEL_NAME, input=[text])
    return _normalize_vector(response.data[0].embedding)


def _encode_fields(description):
    return {
        field: _encode_text(f"{field}={str(description.get(field, '')).strip()}")
        for field in SIM_FIELDS
    }


def _load_seen_embeddings_for_task(task_name):
    description_path = os.path.join(SEEN_DESC_DIR, f"{task_name}.json")
    if not os.path.isfile(description_path):
        return None

    modified_time = os.path.getmtime(description_path)
    cached = _SEEN_EMB_CACHE.get(task_name)
    if cached and cached["mtime"] == modified_time:
        return cached["steps"]

    with open(description_path, "r", encoding="utf-8") as file:
        descriptions = json.load(file)
    if not isinstance(descriptions, list):
        return None

    print(f"Computing embeddings for task: {task_name}")
    steps = [
        _encode_fields(description)
        for description in descriptions
        if isinstance(description, dict)
    ]
    _SEEN_EMB_CACHE[task_name] = {"mtime": modified_time, "steps": steps}
    return steps


def _dot_product(first, second):
    if len(first) != len(second):
        return 0.0
    return sum(left * right for left, right in zip(first, second))


def _weighted_similarity(predicted, seen_step, action):
    weights = {
        "action": 0.35,
        "ee_orientation": 0.15,
        "entity_shape": 0.15,
        "target_point": 0.15,
    }
    action = str(action).strip().lower()
    if action == "pick":
        weights["entity_shape"] = 0.35
    elif action == "place":
        weights["target_point"] = 0.35
    elif action == "push":
        weights["ee_orientation"] = 0.35

    return sum(
        weights[field] * _dot_product(predicted[field], seen_step[field])
        for field in SIM_FIELDS
        if predicted.get(field) and seen_step.get(field)
    )


def compute_seen_similarity(predicted_description, seen_tasks):
    predicted_vectors = _encode_fields(predicted_description)
    predicted_action = predicted_description.get("action", "")
    scores = {}

    for task_name in seen_tasks:
        try:
            task_steps = _load_seen_embeddings_for_task(task_name)
        except Exception as error:
            print(f"[WARN] Failed to load task {task_name}: {error}")
            task_steps = None

        if not task_steps:
            scores[task_name] = 0.0
            continue
        scores[task_name] = max(
            _weighted_similarity(predicted_vectors, step, predicted_action)
            for step in task_steps
        )

    return scores


def _reset_context():
    global _messages
    _messages = []


def _trim_context():
    global _messages
    max_items = MAX_TURN_PAIRS * 2
    if len(_messages) > max_items:
        _messages = _messages[-max_items:]


def _generate_step(image, instruction):
    prompt = f"{SYSTEM_PROMPT}\n\n{USER_QUERY_TEMPLATE.format(user_instruction=instruction)}"
    user_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{pil_to_base64(image)}"},
            },
        ],
    }
    _messages.append(user_message)
    _trim_context()

    try:
        response = chat_client.chat.completions.create(
            model=CHAT_MODEL_NAME,
            messages=_messages,
        )
        output_text = response.choices[0].message.content.strip()
    except Exception:
        _messages.pop()
        raise

    _messages.append({"role": "assistant", "content": output_text})
    _trim_context()
    return output_text


@app.on_event("startup")
def _startup():
    _reset_context()
    print(f"Memory inference server started on port {CONNECT_PORT}")
    print(f"Seen-task descriptions: {SEEN_DESC_DIR}")


@app.post("/infer")
async def infer(
    instruction: str = Form(...),
    take_action_cnt: int = Form(...),
    seen_tasks: str = Form("[]"),
    image: UploadFile = File(...),
):
    try:
        seen_tasks_list = json.loads(seen_tasks)
        if not isinstance(seen_tasks_list, list):
            raise ValueError("seen_tasks must be a list")
    except (json.JSONDecodeError, ValueError):
        return JSONResponse(status_code=400, content={"error": "invalid seen_tasks"})

    try:
        pil_image = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "invalid image"})

    with _state_lock:
        if take_action_cnt == 0 or _messages is None:
            _reset_context()

        try:
            raw_output = _generate_step(pil_image, instruction)
            predicted_description = extract_and_parse_json(raw_output)
            _log_description(predicted_description, instruction, take_action_cnt)
            similarity = compute_seen_similarity(predicted_description, seen_tasks_list)
            print(f"Similarity scores: {similarity}")
            return JSONResponse(
                status_code=200,
                content={
                    "task_similarity": similarity,
                    "pred_description": predicted_description,
                },
            )
        except Exception:
            error_trace = traceback.format_exc()
            print(f"\n[INFER ERROR]\n{error_trace}")
            return JSONResponse(
                status_code=500,
                content={"error": "server_exception", "traceback": error_trace},
            )


def main():
    uvicorn.run(app, host="0.0.0.0", port=CONNECT_PORT, log_level="info")


if __name__ == "__main__":
    main()
