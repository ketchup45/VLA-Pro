# import packages and module here
import sys, os
from .model import *

from .memretrival.utils import (
    get_loras_weights,
    merge_multiple_lora_adapters,
    unload_merge_lora,
)

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def encode_obs(observation):  # Post-Process Observation
    observation["agent_pos"] = observation["joint_action"]["vector"]
    return observation


def get_model(usr_args):  # keep
    model_name = usr_args["ckpt_setting"]
    checkpoint_id = usr_args["checkpoint_id"]
    left_arm_dim, right_arm_dim, rdt_step = (
        usr_args["left_arm_dim"],
        usr_args["right_arm_dim"],
        usr_args["rdt_step"],
    )

    ckpt_dir = os.path.join(
        parent_directory,
        f"checkpoints/{model_name}/checkpoint-{checkpoint_id}",
    )
    ckpt_mp = os.path.join(
        ckpt_dir,
        "pytorch_model/mp_rank_00_model_states.pt",
    )
    ckpt_pt = os.path.join(
        ckpt_dir,
        "pytorch_model/pytorch_model.pt",
    )
    ckpt_bin = os.path.join(
        ckpt_dir,
        "pytorch_model.bin",
    )
    if os.path.exists(ckpt_mp):
        ckpt_path = ckpt_mp
    elif os.path.exists(ckpt_pt):
        ckpt_path = ckpt_pt
    elif os.path.exists(ckpt_bin):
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

        ckpt_path = ckpt_converted

    rdt = RDT(
        ckpt_path,
        usr_args["task_name"],
        left_arm_dim,
        right_arm_dim,
        rdt_step,
    )
    return rdt


def eval(TASK_ENV, model, observation):
    """x
    All the function interfaces below are just examples
    You can modify them according to your implementation
    But we strongly recommend keeping the code logic unchanged
    """
    obs = encode_obs(observation)  # Post-Process Observation
    instruction = TASK_ENV.get_instruction()
    input_rgb_arr, input_state = [
        obs["observation"]["head_camera"]["rgb"],
        obs["observation"]["right_camera"]["rgb"],
        obs["observation"]["left_camera"]["rgb"],
    ], obs["agent_pos"]  # TODO

    if TASK_ENV.take_action_cnt % 50 == 0:
        model.policy.policy = unload_merge_lora(model.policy.policy)
        loras_weights = get_loras_weights(instruction, obs["observation"]["head_camera"]["rgb"],  TASK_ENV.take_action_cnt)
        # record_lora_weights(os.path.join(TASK_ENV.eval_video_path, f"_result.txt"), loras_weights)
        if loras_weights:
            print(loras_weights)
            model.policy.policy = merge_multiple_lora_adapters(model.policy.policy, loras_weights)
        else:
            print("Not Using RAG")
        model.policy.policy.eval()

    if (model.observation_window
            is None):  # Force an update of the observation at the first frame to avoid an empty observation window
        model.set_language_instruction(instruction)
        model.update_observation_window(input_rgb_arr, input_state)

    actions = model.get_action()[:model.rdt_step, :]  # Get Action according to observation chunk

    for action in actions:  # Execute each step of the action
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation)
        input_rgb_arr, input_state = [
            obs["observation"]["head_camera"]["rgb"],
            obs["observation"]["right_camera"]["rgb"],
            obs["observation"]["left_camera"]["rgb"],
        ], obs["agent_pos"]  # TODO
        model.update_observation_window(input_rgb_arr, input_state)  # Update Observation


def reset_model(
        model):  # Clean the model cache at the beginning of every evaluation episode, such as the observation window
    model.reset_obsrvationwindows()
