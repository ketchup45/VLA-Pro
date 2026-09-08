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

import torch
from torch.utils.data import DataLoader, default_collate
from .dataset import InfiniteDataReader

def worker_init_fn(worker_id: int):
    base_seed = torch.initial_seed() % (2**32)
    import random, numpy as np
    np.random.seed(base_seed); random.seed(base_seed); torch.manual_seed(base_seed)


def _make_collate_encode_lang(processor_path: str):
    """Collate that encodes language to tensors for multi-GPU concatenation."""
    _proc_cache = {}
    def collate_fn(batch_list):
        if processor_path not in _proc_cache:
            from models.processing_xvla import XVLAProcessor
            _proc_cache[processor_path] = XVLAProcessor.from_pretrained(processor_path)
        proc = _proc_cache[processor_path]
        lang_strs = [b["language_instruction"] for b in batch_list]
        lang_encoded = proc.encode_language(lang_strs)
        out = {}
        for k in batch_list[0].keys():
            if k == "language_instruction":
                continue
            out[k] = default_collate([b[k] for b in batch_list])
        out.update(lang_encoded)
        return out
    return collate_fn


def create_dataloader(batch_size: int,
                      metas_path: str,
                      num_actions: int,
                      training: bool,
                      action_mode: str,
                      num_views: int = 3,
                      num_workers: int = 4,
                      processor_path: str = None,
                      ):
    """
    processor_path: if set, use collate that encodes language to tensors (required for multi-GPU).
    """
    loader_kw = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
    )
    if processor_path:
        loader_kw["collate_fn"] = _make_collate_encode_lang(processor_path)
    return DataLoader(
        InfiniteDataReader(
            metas_path,
            num_actions=num_actions,
            num_views=num_views,
            training=training,
            action_mode=action_mode,
        ),
        **loader_kw,
    )