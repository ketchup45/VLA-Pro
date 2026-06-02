#!/usr/bin/env python3
import argparse
import base64
import os
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "models"))

from configs.state_vec import STATE_VEC_IDX_MAPPING
from models.multimodal_encoder.t5_encoder import T5Embedder
from rag.ragutils import get_loras_weights, merge_multiple_lora_adapters, unload_merge_lora
from scripts.agilex_model import RoboticDiffusionTransformerModel


class SingleArmEEFModel(RoboticDiffusionTransformerModel):
    EEF_INDICES = [
        STATE_VEC_IDX_MAPPING["right_eef_pos_x"],
        STATE_VEC_IDX_MAPPING["right_eef_pos_y"],
        STATE_VEC_IDX_MAPPING["right_eef_pos_z"],
        STATE_VEC_IDX_MAPPING["right_eef_angle_0"],
        STATE_VEC_IDX_MAPPING["right_eef_angle_1"],
        STATE_VEC_IDX_MAPPING["right_eef_angle_2"],
        STATE_VEC_IDX_MAPPING["right_gripper_open"],
    ]

    def _format_joint_to_state(self, joints: torch.Tensor):
        # joints: (B, N, 7) -> state: (B, N, 128)
        bsz, seq, dim = joints.shape
        if dim != 7:
            raise ValueError(f"Expected state dim 7 ([x,y,z,rx,ry,rz,gripper]), got {dim}")

        state = torch.zeros(
            (bsz, seq, self.args["model"]["state_token_dim"]),
            device=joints.device,
            dtype=joints.dtype,
        )
        state[:, :, self.EEF_INDICES] = joints

        state_elem_mask = torch.zeros(
            (bsz, self.args["model"]["state_token_dim"]),
            device=joints.device,
            dtype=joints.dtype,
        )
        state_elem_mask[:, self.EEF_INDICES] = 1
        return state, state_elem_mask

    def _unformat_action_to_joint(self, action: torch.Tensor):
        # action: (B, N, 128) -> (B, N, 7)
        return action[:, :, self.EEF_INDICES]


class RDTSingleArm:
    def __init__(
        self,
        ckpt_path: str,
        rdt_step: int,
        control_frequency: int,
        config_path: str,
        vision_encoder_path: str,
        text_encoder_path: str,
        gpu_id: int,
        lora_path: str | None = None,
    ):
        self.rdt_step = rdt_step
        self.control_frequency = control_frequency
        self.device = torch.device(f"cuda:{gpu_id}")
        self.config = {
            "episode_len": 10000,
            "chunk_size": 64,
            "camera_names": ["cam_high", "cam_right_wrist", "cam_left_wrist"],
        }
        self.img_size = (640, 480)

        with open(config_path, "r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp)
        cfg["arm_dim"] = {"left_arm_dim": 0, "right_arm_dim": 6}

        self.policy = SingleArmEEFModel(
            cfg,
            device=str(self.device),
            control_frequency=control_frequency,
            pretrained=ckpt_path,
            pretrained_vision_encoder_name_or_path=vision_encoder_path,
        )
        
        # BUG FIX: Actually load base model weights !!!
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"Loading Base weights from {ckpt_path} ...", flush=True)
            self.policy.load_pretrained_weights(ckpt_path)

        
        # BUG FIX: Actually load base model weights !!!
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"Loading Base weights from {ckpt_path} ...", flush=True)
            self.policy.load_pretrained_weights(ckpt_path)

        if lora_path:
            self.policy.policy = PeftModel.from_pretrained(self.policy.policy, lora_path, is_trainable=False)
            self.policy.policy.eval()

        with open(ROOT / "configs" / "base.yaml", "r", encoding="utf-8") as fp:
            config = yaml.safe_load(fp)
        text_embedder = T5Embedder(
            from_pretrained=text_encoder_path,
            model_max_length=config["dataset"]["tokenizer_max_length"],
            device=self.device,
            use_offload_folder=None,
        )
        self.tokenizer, self.text_encoder = text_embedder.tokenizer, text_embedder.model
        self.text_encoder.eval()

    def set_language_instruction(self, language_instruction: str):
        device = next(self.text_encoder.parameters()).device
        with torch.no_grad():
            tokens = self.tokenizer(
                language_instruction,
                return_tensors="pt",
                padding="longest",
                truncation=True,
            )["input_ids"].to(device)
            output = self.text_encoder(tokens)
            pred = output.last_hidden_state.detach().cpu()

        self.lang_embeddings = pred

    def update_observation_window(self, img_arr: List[np.ndarray], state7: np.ndarray):
        def jpeg_mapping(img):
            img_bytes = cv2.imencode(".jpg", img)[1].tobytes()
            return cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

        if self.observation_window is None:
            self.observation_window = deque(maxlen=2)
            self.observation_window.append(
                {
                    "qpos": None,
                    "images": {
                        self.config["camera_names"][0]: None,
                        self.config["camera_names"][1]: None,
                        self.config["camera_names"][2]: None,
                    },
                }
            )

        img_front = cv2.resize(img_arr[0], self.img_size)
        img_right = cv2.resize(img_arr[1], self.img_size)
        img_left = cv2.resize(img_arr[2], self.img_size)

        img_front = jpeg_mapping(img_front)
        img_right = jpeg_mapping(img_right)
        img_left = jpeg_mapping(img_left)

        qpos = torch.from_numpy(np.asarray(state7, dtype=np.float32)).float().to(self.device)
        self.observation_window.append(
            {
                "qpos": qpos,
                "images": {
                    self.config["camera_names"][0]: img_front,
                    self.config["camera_names"][1]: img_right,
                    self.config["camera_names"][2]: img_left,
                },
            }
        )

    def get_action(self):
        if self.lang_embeddings is None:
            raise RuntimeError("Language instruction has not been set.")
        with torch.inference_mode():
            action_buffer = self._inference_fn().copy()
        return action_buffer

    def _inference_fn(self):
        from PIL import Image as PImage

        image_arrs = [
            self.observation_window[-2]["images"][self.config["camera_names"][0]],
            self.observation_window[-2]["images"][self.config["camera_names"][1]],
            self.observation_window[-2]["images"][self.config["camera_names"][2]],
            self.observation_window[-1]["images"][self.config["camera_names"][0]],
            self.observation_window[-1]["images"][self.config["camera_names"][1]],
            self.observation_window[-1]["images"][self.config["camera_names"][2]],
        ]
        images = [PImage.fromarray(arr) if arr is not None else None for arr in image_arrs]

        proprio = self.observation_window[-1]["qpos"].unsqueeze(0)
        actions = self.policy.step(proprio=proprio, images=images, text_embeds=self.lang_embeddings).squeeze(0).cpu().numpy()
        return actions

    def reset_obsrvationwindows(self):
        self.lang_embeddings = None
        self.observation_window = None


def _resolve_checkpoint_path(checkpoints_root: str, model_name: str, checkpoint_id: int) -> str:
    ckpt_dir = os.path.join(checkpoints_root, model_name, f"checkpoint-{checkpoint_id}")
    ckpt_mp = os.path.join(ckpt_dir, "pytorch_model/mp_rank_00_model_states.pt")
    ckpt_pt = os.path.join(ckpt_dir, "pytorch_model/pytorch_model.pt")
    ckpt_bin = os.path.join(ckpt_dir, "pytorch_model.bin")

    if os.path.exists(ckpt_mp):
        return ckpt_mp
    if os.path.exists(ckpt_pt):
        return ckpt_pt
    if os.path.exists(ckpt_bin):
        ckpt_converted = os.path.join(ckpt_dir, "pytorch_model.pt")
        if not os.path.exists(ckpt_converted):
            obj = torch.load(ckpt_bin, map_location="cpu")
            if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
                state = obj["state_dict"]
            else:
                state = obj
            wrapped = {
                "state_dict": state,
                "module": state,
                "model": state,
                "weights": state,
            }
            torch.save(wrapped, ckpt_converted)
        return ckpt_converted
    raise FileNotFoundError(f"Checkpoint not found in {ckpt_dir}")


def _decode_b64_rgb(image_b64: str) -> np.ndarray:
    img_bytes = base64.b64decode(image_b64.encode("utf-8"))
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image from base64")
    return img


class ObservationPayload(BaseModel):
    tcp_pose: List[float] = Field(..., min_length=6, max_length=6)
    gripper: float
    wrist_image_b64: str


class EvalRequest(BaseModel):
    instruction: str
    observation: ObservationPayload


class EvalResponse(BaseModel):
    take_action_cnt: int
    actions: List[List[float]]
    action: List[float] | None


def get_model(model_args: Dict) -> RDTSingleArm:
    ckpt_path = _resolve_checkpoint_path(model_args["checkpoints_root"], model_args["model_name"], model_args["checkpoint_id"])
    return RDTSingleArm(
        ckpt_path=ckpt_path,
        rdt_step=model_args["rdt_step"],
        control_frequency=model_args["control_frequency"],
        config_path=model_args["config_path"],
        vision_encoder_path=model_args["vision_encoder_path"],
        text_encoder_path=model_args["text_encoder_path"],
        gpu_id=model_args["gpu"],
        lora_path=model_args.get("lora_path"),
    )


def run_eval(model: RDTSingleArm, model_args: Dict, instruction: str, observation: ObservationPayload, take_action_cnt: int):
    wrist_rgb = _decode_b64_rgb(observation.wrist_image_b64)
    state7 = np.concatenate([
        np.asarray(observation.tcp_pose, dtype=np.float32),
        np.array([float(observation.gripper)], dtype=np.float32),
    ], axis=0)

    # Align with training preprocessing: only cam_high is real image.
    blank = np.zeros_like(wrist_rgb, dtype=np.uint8)
    input_rgb_arr = [wrist_rgb, blank, blank]

    # ======== FIX: Completely disable dynamic RAG LoRA switching ========
    # Because the fixed LoRA trained by yourself has already been loaded during initialization,
    # If unload is triggered here, the fixed weights you just added will be lost, degrading into a Base model that outputs all zeros!
    # if take_action_cnt % 50 == 0:
    #     model.policy.policy = unload_merge_lora(model.policy.policy)
    #     loras_weights = get_loras_weights(instruction, wrist_rgb, take_action_cnt)
    #     if loras_weights:
    #         model.policy.policy = merge_multiple_lora_adapters(model.policy.policy, loras_weights)
    #     model.policy.policy.eval()
    # ===================================================

    if model.observation_window is None:
        model.set_language_instruction(instruction)
    model.update_observation_window(input_rgb_arr, state7)
    return model.get_action()[:model.rdt_step, :]


def parse_args():
    parser = argparse.ArgumentParser(description="FastAPI real-robot single-arm model server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7777)

    # minimal required model config
    parser.add_argument("--model_name", type=str, default="base_model")
    parser.add_argument("--checkpoint_id", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)

    # optional runtime config
    parser.add_argument("--rdt_step", type=int, default=50)
    parser.add_argument("--control_frequency", type=int, default=10)
    parser.add_argument("--config_path", type=str, default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--checkpoints_root", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--vision_encoder_path", type=str, default=str(ROOT / "google" / "siglip-so400m-patch14-384"))
    parser.add_argument("--text_encoder_path", type=str, default=str(ROOT / "google" / "t5-v1_1-xxl"))
    parser.add_argument("--lora_path", type=str, default="/path/to/vlapro_rdt1b/rag/loras/carrot_bowl")
    return parser.parse_args()


def create_app(model: RDTSingleArm, model_args: Dict) -> FastAPI:
    app = FastAPI(title="RDT Real Robot Server", version="1.0.0")
    state_lock = threading.Lock()
    shared = {"take_action_cnt": 0}

    @app.get("/health")
    def health():
        return {"ok": True, "model_name": model_args["model_name"], "checkpoint_id": model_args["checkpoint_id"]}

    @app.post("/reset")
    def reset():
        with state_lock:
            model.reset_obsrvationwindows()
            shared["take_action_cnt"] = 0
        return {"ok": True}

    @app.post("/eval", response_model=EvalResponse)
    def eval_api(req: EvalRequest):
        if not req.instruction.strip():
            raise HTTPException(status_code=400, detail="instruction is empty")

        with state_lock:
            actions = run_eval(model, model_args, req.instruction, req.observation, shared["take_action_cnt"])
            shared["take_action_cnt"] += len(actions)
            actions_list = actions.tolist()

        return EvalResponse(
            take_action_cnt=shared["take_action_cnt"],
            actions=actions_list,
            action=actions_list[0] if len(actions_list) > 0 else None,
        )

    return app


def main():
    args = parse_args()
    model_args = {
        "model_name": args.model_name,
        "checkpoint_id": int(args.checkpoint_id),
        "rdt_step": int(args.rdt_step),
        "control_frequency": int(args.control_frequency),
        "config_path": args.config_path,
        "checkpoints_root": args.checkpoints_root,
        "vision_encoder_path": args.vision_encoder_path,
        "text_encoder_path": args.text_encoder_path,
        "lora_path": args.lora_path.strip() or None,
        "gpu": int(args.gpu),
    }

    model = get_model(model_args)
    app = create_app(model, model_args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
