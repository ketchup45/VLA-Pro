import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms

import flax.traverse_util  #  [Content Obfuscated] 

def _merge_params_for_inference(base_params, lora_params):
    """ [Content Obfuscated]  LoRA  [Content Obfuscated]  Base  [Content Obfuscated] """
    #  [Content Obfuscated] ， [Content Obfuscated] 
    flat_base = flax.traverse_util.flatten_dict(base_params, sep="/")
    flat_lora = flax.traverse_util.flatten_dict(lora_params, sep="/")
    
    #  [Content Obfuscated] 
    new_flat_params = dict(flat_base)
    
    #  [Content Obfuscated]  LoRA  [Content Obfuscated]  Base  [Content Obfuscated] 
    for k, v in flat_lora.items():
        if k in new_flat_params:
            #  [Content Obfuscated]  dtype  [Content Obfuscated] （ [Content Obfuscated]  bfloat16）
            new_flat_params[k] = v.astype(new_flat_params[k].dtype)
        else:
            #  [Content Obfuscated]  key ( [Content Obfuscated]  LoRA  [Content Obfuscated] )
            new_flat_params[k] = v
            
    return flax.traverse_util.unflatten_dict(new_flat_params, sep="/")

def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    base_model_dir: pathlib.Path | str | None = None,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    robotwin_repo_id: str | None = None,
) -> tuple[_policy.Policy, Any, Any]: #  [Content Obfuscated] 
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    
    logging.info("Loading params...")
    
    # 1.  [Content Obfuscated]  LoRA  [Content Obfuscated] 
    #  [Content Obfuscated] 
    lora_params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    
    # 2.  [Content Obfuscated]  Base  [Content Obfuscated] 
    base_params = None
    if base_model_dir:
        base_dir = download.maybe_download(str(base_model_dir))
        base_params = _model.restore_params(base_dir / "params", dtype=jnp.bfloat16)

    #  [Content Obfuscated]  LoRA Params  [Content Obfuscated] 
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    lora_params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    
    if base_params:
        final_params = _merge_params_for_inference(base_params, lora_params)
    else:
        final_params = lora_params
        base_params = lora_params

    # 3.  [Content Obfuscated]  ( [Content Obfuscated]  model  [Content Obfuscated] )
    model = train_config.model.load(final_params)

    # 4.  [Content Obfuscated]  (Norm Stats)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        #  [Content Obfuscated]  robotwin_repo_id  [Content Obfuscated]  asset_id  [Content Obfuscated] 
        asset_id = robotwin_repo_id if robotwin_repo_id else data_config.asset_id
        if asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        
        #  [Content Obfuscated]  LoRA checkpoint  [Content Obfuscated]  assets  [Content Obfuscated] 
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", asset_id)

    # 5.  [Content Obfuscated]  Policy  [Content Obfuscated] ， [Content Obfuscated]  base_params  [Content Obfuscated]  RAG  [Content Obfuscated] 
    policy = _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
    )
    
    return policy, base_params, model