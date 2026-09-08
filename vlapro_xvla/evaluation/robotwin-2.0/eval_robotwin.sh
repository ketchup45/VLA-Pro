export LOG_DIR="/path/to/logs"  # 日志路径
export SERVER_PORT=8010  # X-VLA 服务器端口 (匹配 start_server.py)
export NUM_EPISODES=5  # 测试 5 集
export TASK_CONFIG=lift_pot  # 你的任务
export DEMO_TYPE=demo_clean  # 配置

# Activate your RoboTwin conda env here:
conda activate RoboTwin

# Define your log directory here:
eval_log_dir=X-VLA/evaluation/robotwin-2.0/logs

# Start your RoboTwin client
python client.py \
    --host 0.0.0.0 \
    --port 8010 \
    --eval_log_dir $eval_log_dir \
    --num_episodes 100 \
    --device 0 \
    --seed 0 \
    --task_name all \
    --output_path $eval_log_dir \
    --task_config demo_clean
    
# Kill the server
PID=$(lsof -i :$port -t)
kill -9 $PID
