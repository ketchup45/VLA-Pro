import json

META_PATH = '/path/to/RoboTwin/data/meta.json'

FINAL_KEYS = {
    'observation_key': [
        'observation.front_camera.rgb',  # Use 3 views (X-VLA defaults to num_views=3).
        'observation.head_camera.rgb',
        'observation.left_camera.rgb'
    ],
    'action_key': 'joint_action.vector',  # Nested vector (338, 14), padded to 20D.
    'proprio_key': 'endpose',  # Group; the handler concatenates left/right_endpose (338, 14).
    'language_instruction_key': ''  # None; the task is fixed per episode (for example, "hanging mug").
}

def final_update():
    with open(META_PATH, 'r') as f:
        meta = json.load(f)
    
    for k, v in FINAL_KEYS.items():
        meta[k] = v
        print(f"Final update {k}: {v}")
    
    meta['num_views'] = 3  # Set explicitly for train.py.
    
    with open(META_PATH, 'w') as f:
        json.dump(meta, f, indent=4)
    
    print("Final metadata update completed!")

if __name__ == "__main__":
    final_update()
