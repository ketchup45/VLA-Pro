# VLA-Pro

## 1. Installation

First, please deploy the official RoboTwin project by following the [RoboTwin Installation Guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).

The `VLA-Pro/robotwinpro` directory stores the code for training and testing tasks. More specifically, `robotwinpro/envs` contains the task execution code, and `robotwinpro/task_descriptions` contains the language descriptions for the tasks.

After deploying RoboTwin, execute the provided synchronization script to integrate the `robotwinpro` contents into your RoboTwin environment:

```bash
# Make sure to update the ROBOTWIN_DIR path inside the script before running it
./copy_to_robotwin.sh
```

## 2. Dataset Collection

Our `robotwin-vlapro` dataset consists of 8 training tasks and 9 test tasks. For specific partition details, please refer to the appendix of our paper.

We recommend collecting training trajectories by executing:
```bash
bash collect_data.sh ${task_name} ${task_config} ${gpu_id}
```
For further instructions on data collection, please refer to the [RoboTwin Data Collection Guide](https://robotwin-platform.github.io/doc/usage/collect-data.html).

Then, refer to the [Generate RoboTwin Data Guide](https://robotwin-platform.github.io/doc/usage/Pi05.html#2-generate-robotwin-data) to convert the collected hdf5 format data into the lerobot format used for Pi05 training.

## 3. Training and Testing

For the primary training and testing procedures, please refer to the official [Pi05 Documentation](https://robotwin-platform.github.io/doc/usage/Pi05.html).

### (1) Training base_lora

First, perform mixed training using multiple tasks.

To configure VLA-Pro, please refer to the following configuration file:
[vlapro_pi05/src/openpi/training/config.py](vlapro_pi05/src/openpi/training/config.py)

Specifically, look for the configuration section where `name="pi05_lora_only"`. You need to ensure that both `repo_id` and `lora_path` are properly configured in this block:
- `repo_id` should point to the lerobot directory containing the mixture of 8 training tasks.
- `lora_path` should be set to `none`.

### (2) Training finetune_lora

For fine-tuning:
- `repo_id` should point to the respective lerobot directory for each of the 8 training tasks separately.
- `lora_path` should be set to the path of your `base_lora`.

### (3) Testing Setup

During testing, you must:
1. Place the trained LoRA models inside the `vlapro_pi05/memretrival/loras` directory. The directory name of each LoRA must match the task name, corresponding to the files in `vlapro_pi05/memretrival/seen_descriptions`.
2. Properly configure your own API keys/settings to enable the retrieval functionalities.

To run the evaluation:
First, start the procedural state extractor by running:
```bash
python gemini.py
```
*(Ensure the required port is available).*

Then, refer to the [Evaluation on RoboTwin Guide](https://robotwin-platform.github.io/doc/usage/Pi05.html#6-eval-on-robotwin) and run:
```bash
bash eval.sh ${task_name} ${task_config} ${train_config_name} ${model_name} ${seed} ${gpu_id}
```
