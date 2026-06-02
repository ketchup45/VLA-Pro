import sys

sys.path.append("./")

import argparse
import glob
import os

import cv2
import h5py
import numpy as np

from scripts.encode_lang_batch_once import encode_lang


def load_raw_hdf5(dataset_path):
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    with h5py.File(dataset_path, "r") as root:
        rgb = root["/rgb"][()]
        tcp_pose = root["/tcp_pose"][()]
        gripper = root["/gripper"][()]

    if rgb.shape[0] != tcp_pose.shape[0] or tcp_pose.shape[0] != gripper.shape[0]:
        raise ValueError(
            f"Length mismatch in {dataset_path}: rgb={rgb.shape[0]}, tcp_pose={tcp_pose.shape[0]}, gripper={gripper.shape[0]}"
        )

    if tcp_pose.shape[1] != 6:
        raise ValueError(f"tcp_pose second dim must be 6, got {tcp_pose.shape}")

    return rgb, tcp_pose, gripper


def images_encoding(imgs):
    encoded = []
    max_len = 0
    for img in imgs:
        success, encoded_image = cv2.imencode(".jpg", img)
        if not success:
            raise RuntimeError("Failed to encode image to JPEG")
        jpeg_data = encoded_image.tobytes()
        encoded.append(jpeg_data)
        max_len = max(max_len, len(jpeg_data))
    return encoded, max_len


def build_blank_images(num_frames, height, width):
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    return [blank.copy() for _ in range(num_frames)]


def write_instruction_json(json_path, instruction):
    # encode_lang_batch_once.py expects key "seen" with a list of strings.
    content = '{\n  "seen": [\n    "' + instruction.replace('"', '\\"') + '"\n  ]\n}\n'
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(content)


def transform_one_episode(raw_h5_path, target_episode_dir, instruction):
    os.makedirs(target_episode_dir, exist_ok=True)
    target_h5_path = os.path.join(target_episode_dir, os.path.basename(target_episode_dir) + ".hdf5")

    rgb, tcp_pose, gripper = load_raw_hdf5(raw_h5_path)

    # Cast to float32 as requested.
    tcp_pose = tcp_pose.astype(np.float32)
    gripper = gripper.astype(np.float32)

    # state[t] uses current pose + gripper, action[t] uses next-step pose + gripper.
    # Keep length T-1 to avoid out-of-bounds next-step action.
    state = np.concatenate([tcp_pose[:-1], gripper[:-1, None]], axis=1)
    action = np.concatenate([tcp_pose[1:], gripper[1:, None]], axis=1)

    # Use wrist image as primary camera (cam_high) so it is consumed when num_cameras=1.
    cam_high_imgs = [img for img in rgb[:-1]]

    # Keep compatibility with existing parser by still creating the two wrist keys.
    h, w = cam_high_imgs[0].shape[:2]
    cam_right_wrist_imgs = build_blank_images(len(cam_high_imgs), h, w)
    cam_left_wrist_imgs = build_blank_images(len(cam_high_imgs), h, w)

    cam_high_enc, len_high = images_encoding(cam_high_imgs)
    cam_right_wrist_enc, len_right = images_encoding(cam_right_wrist_imgs)
    cam_left_wrist_enc, len_left = images_encoding(cam_left_wrist_imgs)

    with h5py.File(target_h5_path, "w") as f:
        f.attrs["state_type"] = "single_arm_eef"
        f.create_dataset("action", data=action)

        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=state)
        # Keep these dims for backward compatibility with existing parser.
        obs.create_dataset("left_arm_dim", data=np.array([0], dtype=np.int32))
        obs.create_dataset("right_arm_dim", data=np.array([6], dtype=np.int32))

        image = obs.create_group("images")
        image.create_dataset("cam_high", data=cam_high_enc, dtype=f"S{len_high}")
        image.create_dataset("cam_right_wrist", data=cam_right_wrist_enc, dtype=f"S{len_right}")
        image.create_dataset("cam_left_wrist", data=cam_left_wrist_enc, dtype=f"S{len_left}")

    instruction_json = os.path.join(target_episode_dir, "instruction.json")
    write_instruction_json(instruction_json, instruction)
    return instruction_json


def data_transform(input_dir, output_dir, instruction, gpu, max_episodes=None):
    os.makedirs(output_dir, exist_ok=True)

    file_paths = sorted(glob.glob(os.path.join(input_dir, "*.h5")))
    if max_episodes is not None:
        file_paths = file_paths[:max_episodes]

    if len(file_paths) == 0:
        raise RuntimeError(f"No .h5 files found in: {input_dir}")

    tokenizer, text_encoder = None, None
    for idx, raw_h5_path in enumerate(file_paths):
        episode_dir = os.path.join(output_dir, f"episode_{idx}")
        instruction_json = transform_one_episode(raw_h5_path, episode_dir, instruction)

        tokenizer, text_encoder = encode_lang(
            DATA_FILE_PATH=instruction_json,
            TARGET_DIR=episode_dir,
            GPU=gpu,
            desc_type="seen",
            tokenizer=tokenizer,
            text_encoder=text_encoder,
        )

        print(f"Processed {idx + 1}/{len(file_paths)}: {raw_h5_path}")


def main():
    parser = argparse.ArgumentParser(description="Process single-arm EEF h5 data for vlapro_rdt1b training.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory that contains raw episode .h5 files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory (model_config data_path)")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Pick up the target object and place it to the goal position.",
        help="A single fixed instruction sentence used for all episodes",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU id used by language encoder")
    parser.add_argument("--max_episodes", type=int, default=None, help="Optional cap for number of episodes")
    args = parser.parse_args()

    data_transform(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        instruction=args.instruction,
        gpu=args.gpu,
        max_episodes=args.max_episodes,
    )


if __name__ == "__main__":
    main()
