import numpy as np
import torch
import dill
import os, sys

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)

from pi_model import *
from memretrival.utils import get_loras_weights, apply_merged_lora_to_model, unload_lora_from_model


# Encode observation for the model
def encode_obs(observation):
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    input_state = observation["joint_action"]["vector"]

    return input_rgb_arr, input_state


def get_model(usr_args):
    train_config_name, model_name, checkpoint_id, pi0_step = (usr_args["train_config_name"], usr_args["model_name"],
                                                              usr_args["checkpoint_id"], usr_args["pi0_step"])
    return PI0(train_config_name, model_name, checkpoint_id, pi0_step)


def eval(TASK_ENV, model, observation):
    # 1. Get instruction
    instruction = TASK_ENV.get_instruction()
    
    if model.observation_window is None:
        model.set_language(instruction)

    # --- RAG logic start ---
    # Set update frequency, e.g. update weights every 50 steps
    # Assume TASK_ENV provides take_action_cnt attribute, else maintain count externally
    update_interval = 50 
    curr_step = getattr(TASK_ENV, 'take_action_cnt', 0)

    if curr_step % update_interval == 0:
        print(f"--- Step {curr_step}: Triggering RAG LoRA Retrieval ---")
        
        # a. Unload current LoRA (revert to Base state)
        unload_lora_from_model(model)
        
        # b. Retrieve and compute weight ratios
        # Use head camera image as retrieval input
        head_image = observation["observation"]["head_camera"]["rgb"]
        lora_weights_dict = get_loras_weights(instruction, head_image, curr_step)
        
        if lora_weights_dict:
            print(f"Merging LoRAs with weights: {lora_weights_dict}")
            # c. Merge LoRA weights and load to Base model
            # In JAX, this usually means modifying the params dict inside model.policy
            apply_merged_lora_to_model(model, lora_weights_dict)
        else:
            print("No matching LoRAs found, using Base model.")
    # --- RAG logic end ---

    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)

    # ======== Get Action ========
    actions = model.get_action()[:model.pi0_step]

    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)

    # ============================


def reset_model(model):
    # Before each round, it may be necessary to reset LoRA to initial state
    unload_lora_from_model(model)
    model.reset_obsrvationwindows()