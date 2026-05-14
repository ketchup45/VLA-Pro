#!/bin/bash

# ==============================================================================
# 1. Manually specify the absolute or relative path to the RoboTwin directory
# (Please replace the path below with your actual path)
# ==============================================================================
ROBOTWIN_DIR="/path/to/your/RoboTwin"

echo "Starting to sync files to RoboTwin ($ROBOTWIN_DIR)..."

# If the configured path does not exist, give a warning and exit
if [ ! -d "$ROBOTWIN_DIR" ]; then
    echo "❌ Error: Cannot find the specified RoboTwin directory '$ROBOTWIN_DIR'."
    echo "Please modify the ROBOTWIN_DIR path in the script first."
    exit 1
fi

# Ensure target directories exist, output an error and exit if they don't
for dir in "$ROBOTWIN_DIR/policy" "$ROBOTWIN_DIR/envs" "$ROBOTWIN_DIR/description/task_instruction" "$ROBOTWIN_DIR/assets/objects/001_bottle"; do
    if [ ! -d "$dir" ]; then
        echo "❌ Error: Target directory '$dir' does not exist."
        echo "Please ensure the RoboTwin workspace is fully set up before running this script."
        exit 1
    fi
done

# ==============================================================================
# 2. Copy vlapro_pi05 into /RoboTwin/policy
# ==============================================================================
echo "Copying vlapro_pi05 to $ROBOTWIN_DIR/policy directory..."
cp -R vlapro_pi05 "$ROBOTWIN_DIR/policy/"

# ==============================================================================
# 3. Copy all files from robotwinpro/envs to RoboTwin/envs
# ==============================================================================
echo "Copying robotwinpro/envs to $ROBOTWIN_DIR/envs directory..."
cp -R robotwinpro/envs/* "$ROBOTWIN_DIR/envs/"

# ==============================================================================
# 4. Copy all files from robotwinpro/task_descriptions to RoboTwin/description/task_instruction
# ==============================================================================
echo "Copying robotwinpro/task_descriptions to $ROBOTWIN_DIR/description/task_instruction directory..."
cp -R robotwinpro/task_descriptions/* "$ROBOTWIN_DIR/description/task_instruction/"

# ==============================================================================
# 5. Replace the content of model_data13.json
# ==============================================================================
echo "Replacing the content of $ROBOTWIN_DIR/assets/objects/001_bottle/model_data13.json..."
cp robotwinpro/assets/001_bottle_model_data13.json "$ROBOTWIN_DIR/assets/objects/001_bottle/model_data13.json"

echo "✅ All operations completed successfully!"
