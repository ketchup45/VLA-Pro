# VLA-Pro

## 1. Installation

First, please deploy the official RoboTwin project by following the [RoboTwin Installation Guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).

After deploying RoboTwin, execute the provided synchronization script to integrate the `robotwinpro` contents into your RoboTwin environment:

```bash
# Make sure to update the ROBOTWIN_DIR path inside the script before running it
./copy_to_robotwin.sh
```

## 2. Dataset Collection

Our `robotwin-vlapro` dataset consists of 8 training tasks and 9 test tasks. 
For instructions on collecting training data, please refer to the [RoboTwin Data Collection Guide](https://robotwin-platform.github.io/doc/usage/collect-data.html).

## 3. Training and Testing

For the primary training and testing procedures, please refer to the official [Pi05 Documentation](https://robotwin-platform.github.io/doc/usage/Pi05.html).

### VLA-Pro Configuration

To configure VLA-Pro, please refer to the following configuration file:
`vlapro_pi05/src/openpi/training/config.py`

Specifically, look for the configuration section where `name="pi05_lora_only"`. You need to ensure that both `repo_id` and `lora_path` are properly configured in this block.

### Testing Setup

During testing, you must:
1. Place the trained LoRA models inside the `vlapro_pi05/memretrival/loras` directory.
2. Properly configure your own API keys/settings to enable the retrieval functionalities.
