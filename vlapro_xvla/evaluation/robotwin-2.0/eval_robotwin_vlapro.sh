#!/bin/bash
# 使用 VLA-Pro 动态检索 LoRA，评测 9 个新任务（每任务 30 次）
# 用法: bash eval_robotwin_vlapro.sh [num_episodes] [gpu_id]

set -e
NUM_EPISODES=${1:-30}
GPU_ID=${2:-0}
SERVER_PORT=8010
BASE_MODEL="/path/to/X-VLA/models/X-VLA-Pt"
MEM_LORA_DIR="/path/to/X-VLA/memretrival/loras"
MEM_TOP_K=3
EVAL_BASE="/path/to/X-VLA/evaluation/robotwin-2.0"
EVAL_OUT="${EVAL_BASE}/logs_vlapro_9new_tasks"

if [ ! -d "${BASE_MODEL}" ]; then
    echo "错误: Base 模型不存在: ${BASE_MODEL}"
    exit 1
fi
if [ ! -d "${MEM_LORA_DIR}" ]; then
    echo "错误: Memory LoRA 目录不存在: ${MEM_LORA_DIR}"
    exit 1
fi
if [ ! -f "/path/to/X-VLA/memretrival/utils.py" ]; then
    echo "错误: Memory utils 不存在: /path/to/X-VLA/memretrival/utils.py"
    exit 1
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null

# 9 个新任务
TASKS=(
    "place_bell_behind"
    "stack_bowls"
    "place_apple_stand"
    "place_rcube_stand"
    "place_cup_stand"
    "place_lyingb_stand"
    "place_erectb_stand"
    "close_microwave"
    "close_cabinet"
)

echo "=========================================="
echo "评测 9 个新任务 | VLA-Pro Memory LoRA (top_k=${MEM_TOP_K}) | 每任务 ${NUM_EPISODES} 次"
echo "请确认 /path/to/X-VLA/memretrival/gemini.py 已在 6666 端口启动"
echo "=========================================="

# 1. 启动后端（deploy 服务器）
pkill -f "deploy" 2>/dev/null || true
sleep 2
rm -f /path/to/X-VLA/logs/info.json /path/to/X-VLA/logs/server_info/info.json

cd /path/to/X-VLA
conda activate XVLA
export CUDA_VISIBLE_DEVICES=${GPU_ID}
nohup python -m deploy \
    --model_path "${BASE_MODEL}" \
    --lora_dir "${MEM_LORA_DIR}" \
    --top_k ${MEM_TOP_K} \
    --port ${SERVER_PORT} \
    --host 0.0.0.0 \
    --num_views 3 \
    --cuda_device ${GPU_ID} \
    --output_dir /path/to/X-VLA/logs/server_info \
    > /tmp/xvla_server.log 2>&1 &
SERVER_PID=$!

echo "等待服务器启动..."
for i in {1..30}; do
    if grep -q "Launching FastAPI service" /tmp/xvla_server.log 2>/dev/null; then
        echo "服务器已就绪"
        break
    fi
    sleep 2
done
sleep 5

# 2. 运行前端（client）评测
mkdir -p "${EVAL_OUT}"
cd "${EVAL_BASE}"
conda activate RoboTwin

for task in "${TASKS[@]}"; do
    echo "======== 评测任务: ${task} (${NUM_EPISODES} episodes) ========"
    python client.py \
        --host 0.0.0.0 \
        --port ${SERVER_PORT} \
        --num_episodes ${NUM_EPISODES} \
        --device ${GPU_ID} \
        --seed 0 \
        --task_name "${task}" \
        --task_config demo_clean \
        --instruction_type seen \
        --eval_log_dir "${EVAL_OUT}" \
        --output_path "${EVAL_OUT}"
done

# 3. 关闭服务器
kill ${SERVER_PID} 2>/dev/null || true
sleep 2
pkill -f "deploy" 2>/dev/null || true

echo "=========================================="
echo "全部完成！"
echo "结果目录: ${EVAL_OUT}"
echo "成功率: 查看 perc.json 或 results.json"
echo "=========================================="
