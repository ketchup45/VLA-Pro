#!/home/lin/software/miniconda3/envs/aloha/bin/python
# -- coding: UTF-8
"""
#!/usr/bin/python3
"""
import json
import sys
import jax
import numpy as np
from openpi.models import model as _model
from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader

import cv2
from PIL import Image

from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader

import flax.nnx as nnx

class PI0:
    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step):
        self.train_config_name = train_config_name
        self.model_name = model_name
        
        # 1.  [Content Obfuscated] 
        self.base_model_path = "/path/to/remote/dir/cache/openpi/openpi-assets/checkpoints/pi05_base"
        self.config = _config.get_config(self.train_config_name)
        
        #  [Content Obfuscated]  LoRA ( [Content Obfuscated]  "seen_base")
        initial_lora_path = "/path/to/remote/work/policy/pi05_rag_new/rag/loras/seen_base"
        
        # 2.  [Content Obfuscated]  Policy
        #  [Content Obfuscated]  create_trained_policy  [Content Obfuscated] ， [Content Obfuscated]  base_params  [Content Obfuscated] 
        #  [Content Obfuscated] ， [Content Obfuscated]  model_obj
        self.policy, self.base_params, self.model_obj = _policy_config.create_trained_policy(
            self.config,
            initial_lora_path,
            base_model_dir=self.base_model_path,
            robotwin_repo_id=self.model_name
        )
        
        self.pi0_step = pi0_step
        self.observation_window = None

    def update_params(self, new_params):
        """
         [Content Obfuscated]  model_obj  [Content Obfuscated] 
        """
        try:
            #  [Content Obfuscated]  Pi0  [Content Obfuscated]  nnx  [Content Obfuscated] ， [Content Obfuscated]  nnx.update  [Content Obfuscated] 
            nnx.update(self.model_obj, new_params)
            #  [Content Obfuscated]  JIT  [Content Obfuscated] ， [Content Obfuscated] 。
            self.policy.refresh_jitted_sample_actions()
            print("Model params updated successfully via nnx.update")
        except Exception as e:
            print(f"Failed to update params: {e}")


    def get_base_params(self):
        return self.base_params

    # set img_size
    def set_img_size(self, img_size):
        self.img_size = img_size

    # set language randomly
    def set_language(self, instruction):
        self.instruction = instruction
        print(f"successfully set instruction:{instruction}")

    # Update the observation window buffer
    def update_observation_window(self, img_arr, state):
        img_front, img_right, img_left, puppet_arm = (
            img_arr[0],
            img_arr[1],
            img_arr[2],
            state,
        )
        img_front = np.transpose(img_front, (2, 0, 1))
        img_right = np.transpose(img_right, (2, 0, 1))
        img_left = np.transpose(img_left, (2, 0, 1))

        self.observation_window = {
            "state": state,
            "images": {
                "cam_high": img_front,
                "cam_left_wrist": img_left,
                "cam_right_wrist": img_right,
            },
            "prompt": self.instruction,
        }

    def get_action(self):
        assert self.observation_window is not None, "update observation_window first!"
        return self.policy.infer(self.observation_window)["actions"]

    def reset_obsrvationwindows(self):
        self.instruction = None
        self.observation_window = None
        print("successfully unset obs and language intruction")
