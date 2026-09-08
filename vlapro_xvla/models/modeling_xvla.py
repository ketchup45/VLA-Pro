# ------------------------------------------------------------------------------
# Copyright 2025 2toINF (https://github.com/2toINF)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ------------------------------------------------------------------------------

from __future__ import annotations

import logging
import os
import traceback
from typing import Any, Dict, Optional

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
import uvicorn
import json_numpy
import cv2

from transformers import PreTrainedModel
from .modeling_florence2 import Florence2ForConditionalGeneration
from .transformer import SoftPromptedTransformer
from .action_hub import build_action_space
from .configuration_xvla import XVLAConfig


# ---------------------------------------------------------------------------
# PEFT traverses the full module tree with model.named_modules(remove_duplicate=False)
# when fusing multiple adapters. PyTorch uses recursive yield-from traversal, which can
# exceed Python's default recursion limit. Temporarily use an explicit stack during fusion.
# ---------------------------------------------------------------------------
def _named_modules_iterative(self, memo=None, prefix="", remove_duplicate=True):
    if memo is None:
        memo = set()
    stack = [(prefix, self)]
    while stack:
        name, mod = stack.pop()
        if remove_duplicate and mod in memo:
            continue
        if not remove_duplicate or mod not in memo:
            if remove_duplicate:
                memo.add(mod)
            yield name, mod
        for child_name, child in reversed(list(mod._modules.items())):
            if child is None:
                continue
            sub_prefix = (name + "." + child_name) if name else child_name
            stack.append((sub_prefix, child))


class _NamedModulesPatch:
    """Temporarily replace nn.Module.named_modules with iterative traversal during fusion."""

    def __init__(self):
        self._original = None

    def __enter__(self):
        self._original = torch.nn.Module.named_modules
        torch.nn.Module.named_modules = _named_modules_iterative
        return self

    def __exit__(self, *args):
        if self._original is not None:
            torch.nn.Module.named_modules = self._original
        return False


class XVLA(PreTrainedModel):
    """
    XVLA: HuggingFace-compatible Vision-Language-Action policy.

    Components:
      • Florence2 encoder-only backbone (vision-language)
      • SoftPromptedTransformer (temporal/action head)
      • Action space (pre/post-processing + loss)
    """
    config_class = XVLAConfig
    base_model_prefix = "xvla"
    supports_gradient_checkpointing = True

    def __init__(self, config: XVLAConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)

        # Core settings
        self.num_actions: int = config.num_actions
        self.use_proprio: bool = config.use_proprio
        self.action_mode: str = config.action_mode.lower()
        # Action space (dimensions + hooks)
        if config.action_mode.lower() == "auto":
            self.action_space = build_action_space(
                config.action_mode.lower(),
                real_dim=config.real_action_dim,
                max_dim=config.max_action_dim,
            )
        else:
            self.action_space = build_action_space(config.action_mode.lower())
        dim_action = self.action_space.dim_action
        dim_proprio = getattr(self.action_space, "dim_proprio", dim_action)

        # Florence2 backbone (encoder only)
        self.vlm = Florence2ForConditionalGeneration(config.florence_config).to(torch.float32)
        if hasattr(self.vlm, "language_model"):
            lm = self.vlm.language_model
            if hasattr(lm, "model") and hasattr(lm.model, "decoder"):
                del lm.model.decoder
            if hasattr(lm, "lm_head"):
                del lm.lm_head

        projection_dim = getattr(self.vlm.config, "projection_dim", None)
        if projection_dim is None:
            raise ValueError("Florence2 config must provide `projection_dim` for multimodal fusion.")

        # Temporal/action head
        self.transformer = SoftPromptedTransformer(
            hidden_size=config.hidden_size,
            multi_modal_input_size=projection_dim,
            depth=config.depth,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            num_domains=config.num_domains,
            dim_action=dim_action,
            dim_propio=dim_proprio,
            len_soft_prompts=config.len_soft_prompts,
            dim_time=config.dim_time,
            max_len_seq=config.max_len_seq,
            use_hetero_proj=config.use_hetero_proj,
        )

        # Deferred FastAPI app
        self.app: FastAPI | None = None
        # Keep a plain Python reference so PeftModel is not registered as a child of self.
        object.__setattr__(self, "_inference_model", None)
        self._mem_request_count: list = [0]  # Fallback counter when take_action_cnt is absent.
        self._mem_last_bucket: list = [-1]

    # ============================= Florence2 encoder =============================
    def forward_vlm(
        self,
        input_ids: torch.LongTensor,        # [B, L]
        pixel_values: torch.FloatTensor,    # [B, V, C, H, W]
        image_mask: torch.Tensor,           # [B, V] (bool or 0/1)
    ) -> Dict[str, torch.Tensor]:
        """
        Encode text + multi-view images via Florence2 encoder.

        Returns:
          { "vlm_features": [B, T_enc, D], "aux_visual_inputs": [B, (V-1)*N, D] }
        """
        B, V = pixel_values.shape[:2]
        flat_mask = image_mask.view(-1).to(torch.bool)         # [B*V]
        flat_images = pixel_values.flatten(0, 1)                # [B*V, C, H, W]

        num_valid = int(flat_mask.sum().item())
        if num_valid == 0:
            raise ValueError("At least one image view must be valid per batch.")

        valid_images = flat_images[flat_mask]                   # [#valid, C, H, W]
        valid_feats = self.vlm._encode_image(valid_images)      # [#valid, N, D]
        N, D = valid_feats.shape[1:]

        image_features = valid_feats.new_zeros((B * V, N, D))
        image_features[flat_mask] = valid_feats
        image_features = image_features.view(B, V, N, D)        # [B, V, N, D]

        inputs_embeds = self.vlm.get_input_embeddings()(input_ids)  # [B, L, D]

        merged_embeds, attention_mask = self.vlm._merge_input_ids_with_image_features(
            image_features[:, 0],  # first view: [B, N, D]
            inputs_embeds,         # [B, L, D]
        )

        enc_out = self.vlm.language_model.model.encoder(
            attention_mask=attention_mask,
            inputs_embeds=merged_embeds,
        )[0]  # [B, T_enc, D]

        aux_visual_inputs = image_features[:, 1:].reshape(B, -1, D)  # remaining views flattened
        return {"vlm_features": enc_out, "aux_visual_inputs": aux_visual_inputs}

    # ================================= training =================================
    def forward(
        self,
        input_ids: torch.LongTensor,
        image_input: torch.FloatTensor,
        image_mask: torch.Tensor,
        domain_id: torch.LongTensor,
        proprio: torch.Tensor,
        action: torch.Tensor,  # [B, T=num_actions, D=dim_action]
    ) -> Dict[str, torch.Tensor]:
        """
        1) Encode multimodal inputs.
        2) Diffusion-style noisy mixture of actions: x_t = t*noise + (1-t)*gt.
        3) Space-specific preprocessing, prediction, and supervised loss.
        """
        enc = self.forward_vlm(input_ids, image_input, image_mask)

        B = input_ids.shape[0]
        t = (torch.rand(1, device=input_ids.device)
             + torch.arange(B, device=input_ids.device) / B) % (1 - 1e-5)

        action_noisy = torch.randn_like(action) * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
        proprio_m, action_noisy_m = self.action_space.preprocess(proprio, action_noisy)

        pred_action = self.transformer(
            domain_id=domain_id,
            action_with_noise=action_noisy_m,
            t=t,
            proprio=proprio_m,
            **enc,
        )
        return self.action_space.compute_loss(pred_action, action)

    # ================================= inference =================================
    @torch.no_grad()
    def generate_actions(
        self,
        input_ids: torch.LongTensor,
        image_input: torch.FloatTensor,
        image_mask: torch.Tensor,
        domain_id: torch.LongTensor,
        proprio: torch.Tensor,
        steps: int = 10,
    ) -> torch.Tensor:
        """
        Iterative denoising (linear schedule).
        Applies action_space.postprocess at the end (e.g., sigmoid on gripper).
        Caller must set model to eval mode; we do not call self.eval() here to avoid
        RecursionError when this is invoked on a PeftModel wrapper.
        """
        enc = self.forward_vlm(input_ids, image_input, image_mask)

        B = input_ids.shape[0]
        D = self.action_space.dim_action

        x1 = torch.randn(B, self.num_actions, D, device=proprio.device, dtype=proprio.dtype)
        action = torch.zeros_like(x1)

        steps = max(1, int(steps))
        for i in range(steps, 0, -1):
            t = torch.full((B,), i / steps, device=proprio.device, dtype=proprio.dtype)
            x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
            proprio_m, x_t_m = self.action_space.preprocess(proprio, x_t)
            action = self.transformer(
                domain_id=domain_id,
                action_with_noise=x_t_m,
                proprio=proprio_m,
                t=t,
                **enc,
            )
        return self.action_space.postprocess(action)

    # =============================== FastAPI service =============================
    def _build_app(self, processor, mem_config: Optional[Dict[str, Any]] = None):
        """
        Minimal FastAPI app for XVLA inference.
        When mem_config is set, periodically select and merge LoRA adapters for inference.

        Args:
            processor: callable(images, text) -> Dict[str, torch.Tensor]
                       expected keys: "input_ids", "image_input", "image_mask"
            mem_config: optional dict with lora_dir, qwen_url, top_k, seen_tasks and interval
        """
        if self.app is not None:
            return

        app = FastAPI()

        @app.post("/act")
        def act(payload: Dict[str, Any]):
            try:
                # Decode multi-view images in order (image0-2 for 3-view mode)
                images = []
                for key in ("image0", "image1", "image2"):
                    if key not in payload:
                        continue
                    v = json_numpy.loads(payload[key])
                    if isinstance(v, np.ndarray):
                        if v.ndim == 1:
                            v = cv2.imdecode(v, cv2.IMREAD_COLOR)
                        images.append(Image.fromarray(v))
                    elif isinstance(v, (list, tuple)):
                        images.append(Image.fromarray(np.array(v)))
                    elif isinstance(v, str):
                        images.append(Image.open(v))
                if not images:
                    return JSONResponse({"error": "No valid images found."}, status_code=400)

                instruction = payload.get("language_instruction", "")
                # Reselect and fuse LoRA adapters once per interval.
                if mem_config is not None:
                    take_action_cnt = payload.get("take_action_cnt")
                    if take_action_cnt is None:
                        # Check before incrementing so the first request loads LoRA.
                        take_action_cnt = self._mem_request_count[0]
                        self._mem_request_count[0] += 1
                    else:
                        take_action_cnt = int(take_action_cnt)
                    interval = max(1, int(mem_config.get("interval", 50)))
                    bucket = take_action_cnt // interval
                    should_refresh = take_action_cnt == 0 or bucket != self._mem_last_bucket[0]
                    if should_refresh:
                        self._mem_last_bucket[0] = bucket
                        from memretrival import utils as mem_utils
                        try:
                            loras_weights = mem_utils.get_loras_weights(
                                instruction,
                                images[0],
                                take_action_cnt,
                                lora_dir_override=mem_config.get("lora_dir"),
                                qwen_url_override=mem_config.get("qwen_url"),
                                top_k_override=mem_config.get("top_k"),
                                seen_tasks_override=mem_config.get("seen_tasks"),
                                default_task_override=mem_config.get("default_task"),
                            )
                        except Exception as e:
                            # Fall back to the default adapter when the inference service is unavailable.
                            default_task = mem_config.get("default_task") or "click_bell"
                            loras_weights = {default_task: 1.0}
                            print(f"[MEM] infer unreachable or error ({e!r}), fallback to default_task={default_task}")
                        if loras_weights:
                            lora_dir_abs = mem_config.get("lora_dir") or ""
                            if len(loras_weights) == 1:
                                # Wrap the base model once, then reuse PeftModel to load or switch adapters.
                                task_name = next(iter(loras_weights))
                                lora_path = os.path.normpath(os.path.join(lora_dir_abs, task_name, "lora_adapter"))
                                print(f"[MEM] loras_weights: {loras_weights} -> load single on base: {task_name} -> {lora_path}")
                                logging.info("MEM loras_weights: %s -> single %s", loras_weights, task_name)
                                if os.path.isdir(lora_path):
                                    try:
                                        base_or_loaded = self._inference_model if self._inference_model is not None else self
                                        with _NamedModulesPatch():
                                            inference_model = mem_utils.merge_multiple_lora_adapters(
                                                base_or_loaded,
                                                loras_weights,
                                                lora_dir_override=mem_config.get("lora_dir"),
                                            ).to(next(self.parameters()).device)
                                        object.__setattr__(self, "_inference_model", inference_model)
                                    except Exception as e:
                                        print(f"[MEM] single adapter load failed: {e}")
                                        raise
                                else:
                                    print(f"[MEM] WARNING: lora path not found: {lora_path}, keep current _inference_model")
                            else:
                                # Use iterative module traversal while fusing multiple adapters.
                                base_or_merged = self._inference_model if self._inference_model is not None else self
                                print(f"[MEM] loras_weights: {loras_weights} -> merge multiple (iterative named_modules)")
                                logging.info("MEM loras_weights: %s -> merge multiple", loras_weights)
                                try:
                                    with _NamedModulesPatch():
                                        inference_model = mem_utils.merge_multiple_lora_adapters(
                                            base_or_merged,
                                            loras_weights,
                                            lora_dir_override=mem_config.get("lora_dir"),
                                        )
                                    object.__setattr__(self, "_inference_model", inference_model)
                                except Exception as e:
                                    print(f"[MEM] merge_multiple_lora_adapters failed: {e}, fallback to top-1 single load")
                                    task_name = max(loras_weights, key=loras_weights.get)
                                    lora_path = os.path.normpath(os.path.join(lora_dir_abs, task_name, "lora_adapter"))
                                    if os.path.isdir(lora_path):
                                        with _NamedModulesPatch():
                                            inference_model = mem_utils.merge_multiple_lora_adapters(
                                                base_or_merged,
                                                {task_name: 1.0},
                                                lora_dir_override=mem_config.get("lora_dir"),
                                            ).to(next(self.parameters()).device)
                                        object.__setattr__(self, "_inference_model", inference_model)
                        else:
                            object.__setattr__(self, "_inference_model", None)
                            logging.info("MEM: Not using any LoRA (empty weights)")
                        # Skip .eval(): PeftModel and get_base_model().eval() both cause RecursionError with this model

                model_for_inference = self._inference_model if (mem_config is not None and self._inference_model is not None) else self
                # Skip .eval() in dynamic LoRA mode to avoid PeftModel recursion issues.
                if mem_config is None:
                    model_for_inference.eval()

                # Multimodal preprocessing by processor
                inputs = processor(images, instruction)
                if not {"input_ids", "image_input", "image_mask"}.issubset(inputs):
                    return JSONResponse({"error": "Processor returned incomplete inputs."}, status_code=400)

                # Build proprio/domain tensors
                proprio = torch.as_tensor(np.asarray(json_numpy.loads(payload["proprio"]), dtype=np.float64).copy())
                domain_id = torch.tensor([int(payload["domain_id"])], dtype=torch.long)

                # Align to model's device/dtype
                device = next(self.parameters()).device
                dtype = next(self.parameters()).dtype

                def to_model(t: torch.Tensor) -> torch.Tensor:
                    if not isinstance(t, torch.Tensor):
                        t = torch.as_tensor(t)
                    return t.to(device=device, dtype=dtype) if t.is_floating_point() else t.to(device=device)

                inputs = {k: to_model(v) for k, v in inputs.items()}
                inputs.update({
                    "proprio": to_model(proprio.unsqueeze(0)),
                    "domain_id": domain_id.to(device),
                })

                steps = int(payload.get("steps", 10))
                action = model_for_inference.generate_actions(**inputs, steps=steps).squeeze(0).float().cpu().numpy()
                return JSONResponse({"action": action.tolist()})

            except Exception:
                logging.error(traceback.format_exc())
                print("[act] Request failed:", traceback.format_exc())
                return JSONResponse({"error": "Request failed"}, status_code=400)

        self.app = app

    def run(self, processor, host: str = "0.0.0.0", port: int = 8000, mem_config: Optional[Dict[str, Any]] = None):
        """
        Launch the FastAPI service.
        When mem_config is provided, /act periodically selects and merges LoRA adapters.
        """
        self._build_app(processor, mem_config=mem_config)
        assert self.app is not None
        uvicorn.run(self.app, host=host, port=port)
