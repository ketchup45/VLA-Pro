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

import argparse
import os
import os.path as osp
import json
import torch
from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor
import sys

# Default seen tasks used by memretrival.utils when --seen_tasks is omitted.
DEFAULT_SEEN_TASKS = [
    "turn_switch",
    "click_bell",
    "place_bread_behind",
    "place_bread_stand",
    "place_bowl_stand",
    "place_glue_stand",
    "place_mic_stand",
    "place_bell_stand",
]


def main():
    parser = argparse.ArgumentParser(description="Launch XVLA inference FastAPI server with optional memory LoRA fusion")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the pretrained XVLA model directory")
    parser.add_argument('--processor_path', type=str, default=None)
    parser.add_argument('--LoRA_path', type=str, default=None,
                        help="Single LoRA path. Ignored when --lora_dir is set (memory mode).")
    parser.add_argument("--output_dir", type=str, default="./logs",
                        help="Directory to save runtime info (info.json)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to load model on (cuda / cpu / auto)")
    parser.add_argument("--cuda_device", type=int, default=None,
                        help="Specific CUDA device ID (e.g., 0, 1, 2). If None, uses default cuda device.")
    parser.add_argument("--num_views", type=int, default=3,
                        help="Number of image views expected by processor")
    parser.add_argument("--port", default=8010, type=int,
                        help="Port number for FastAPI server")
    parser.add_argument("--host", default="0.0.0.0", type=str,
                        help="Host address for FastAPI server")
    parser.add_argument("--disable_slurm", action="store_true", default=False)

    # Similarity-weighted LoRA fusion implemented in memretrival/utils.py + gemini.py.
    parser.add_argument("--lora_dir", type=str, default=None,
                        help="LoRA root containing <task_name>/lora_adapter/. Enables dynamic memory and ignores --LoRA_path.")
    parser.add_argument("--infer_url", type=str, default="http://127.0.0.1:6666/infer",
                        help="Similarity inference service URL (the /infer endpoint in gemini.py).")
    parser.add_argument("--top_k", type=int, default=0,
                        help="Fuse the top-k similar tasks; 0 uses --default_task without calling the vision-language service.")
    parser.add_argument("--default_task", type=str, default="click_bell",
                        help="Default task (for example click_bell). Used when top_k=0 or when inference fails.")
    parser.add_argument("--seen_tasks", type=str, default=None,
                        help="Comma-separated task names. Uses the default list when omitted.")
    parser.add_argument("--merge_interval", type=int, default=50,
                        help="Number of action steps between LoRA fusion updates.")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    use_mem = args.lora_dir is not None and os.path.isdir(args.lora_dir)
    if use_mem and args.LoRA_path is not None:
        print("⚠️  Dynamic memory is enabled; ignoring --LoRA_path and using base + dynamically fused LoRA.")

    print("🚀 Starting XVLA Inference Server...")
    print(f"🔹 Model Path  : {args.model_path}")
    print(f"🔹 Output Dir  : {args.output_dir}")
    print(f"🔹 Device Arg  : {args.device}")
    print(f"🔹 Port        : {args.port}")
    if use_mem:
        print(f"🔹 Memory LoRA: {args.lora_dir} (top_k={args.top_k}, default_task={args.default_task}, interval={args.merge_interval})")

    # --------------------------------------------------------------------------
    # Select device automatically
    # --------------------------------------------------------------------------
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if args.cuda_device is not None:
            device = torch.device(f"cuda:{args.cuda_device}")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device(args.device)
    print(f"🧠 Using device: {device}")

    # --------------------------------------------------------------------------
    # Load processor (if available)
    # --------------------------------------------------------------------------
    processor = None
    try:
        print("\n🧩 Loading XVLAProcessor...")
        processor_path = args.processor_path if args.processor_path else args.model_path
        processor = XVLAProcessor.from_pretrained(processor_path)
        processor.num_views = args.num_views
        print("✅ XVLAProcessor loaded successfully.")
    except Exception as e:
        print(f"⚠️ No processor found or failed to load: {e}")

    # --------------------------------------------------------------------------
    # Memory mode loads only the base model at startup and selects LoRA adapters per request.
    # --------------------------------------------------------------------------
    print("\n📦 Loading XVLA model from pretrained checkpoint...")
    try:
        model = XVLA.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.float32
        ).to(device).to(torch.float32)

        if not use_mem and args.LoRA_path is not None:
            print(f"🔸 Applying LoRA weights from {args.LoRA_path} ...")
            from peft import PeftModel
            model = PeftModel.from_pretrained(
                model,
                args.LoRA_path,
                torch_dtype=torch.float32,
            ).to(device)
            print("✅ LoRA weights applied successfully.")
        elif use_mem:
            # Do not load LoRA at startup. Adapters are loaded on demand.
            object.__setattr__(model, "_inference_model", None)
            print("✅ Memory mode: no LoRA loaded at startup.")
        print("✅ Model successfully loaded and moved to device.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # --------------------------------------------------------------------------
    # Dynamic memory configuration.
    # --------------------------------------------------------------------------
    mem_config = None
    if use_mem:
        seen_list = DEFAULT_SEEN_TASKS
        if args.seen_tasks:
            seen_list = [s.strip() for s in args.seen_tasks.split(",") if s.strip()]
        mem_config = {
            "lora_dir": osp.abspath(args.lora_dir),
            "qwen_url": args.infer_url,
            "top_k": args.top_k,
            "default_task": args.default_task,
            "seen_tasks": seen_list,
            "interval": args.merge_interval,
        }
        print(f"🔹 Memory config: lora_dir={mem_config['lora_dir']}, infer_url={mem_config['qwen_url']}, top_k={mem_config['top_k']}, default_task={mem_config['default_task']}")

    # --------------------------------------------------------------------------
    # SLURM environment detection
    # --------------------------------------------------------------------------
    node_list = os.environ.get("SLURM_NODELIST")
    job_id = os.environ.get("SLURM_JOB_ID", "none")

    if node_list and not args.disable_slurm:
        print("\n🖥️  SLURM Environment Detected:")
        print(f"   Node list : {node_list}")
        print(f"   Job ID    : {job_id}")

        try:
            host = ".".join(node_list.split("-")[1:]) if "-" in node_list else node_list
        except Exception:
            host = args.host
    else:
        print("\n⚠️  No SLURM environment detected, defaulting to 0.0.0.0")
        host = args.host

    # --------------------------------------------------------------------------
    # Write info.json for bookkeeping (safe version)
    # --------------------------------------------------------------------------
    info_path = osp.join(args.output_dir, "info.json")
    infos = {
        "host": host,
        "port": args.port,
        "job_id": job_id,
        "node_list": node_list or "none",
    }

    if osp.exists(info_path):
        print(f"❌ Error: {info_path} already exists. "
              f"This usually means another server is still running or the previous job did not clean up properly.")
        print("👉 Please remove it manually or use a different --output_dir.")
        sys.exit(1)

    try:
        with open(info_path, "w") as f:
            json.dump(infos, f, indent=4)
        print(f"📝 Server info written to {info_path}")
    except Exception as e:
        print(f"⚠️ Failed to write {info_path}: {e}")
        sys.exit(1)

    # --------------------------------------------------------------------------
    # Launch FastAPI server
    # --------------------------------------------------------------------------
    print(f"\n🌐 Launching FastAPI service at http://{host}:{args.port} ...")
    try:
        if hasattr(model, "run"):
            model.run(processor=processor, host=host, port=args.port, mem_config=mem_config)
        else:
            print("❌ The loaded model does not implement `.run()` (FastAPI entrypoint).")
    except KeyboardInterrupt:
        print("\n🛑 Server stopped manually.")
    except Exception as e:
        print(f"❌ Server failed to start: {e}")


if __name__ == "__main__":
    main()
