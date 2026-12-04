#!/usr/bin/env bash
set -euo pipefail

# US: 100 只股票、10 个 sector；按时间 6:2:2 划分训练/验证/测试集。
# 沿用现有训练流程，训练结束后进行最终验证/测试，并保存模型与资金曲线。
# 示例：bash run_asg_hmarl_us100.sh
# 预览：bash run_asg_hmarl_us100.sh --dry-run
# 自定义：PYTHON=/path/to/python SEEDS="32" GPUS="cuda:0" bash run_asg_hmarl_us100.sh
# 固定 100 epoch：10 warm-up + 40 guided + 50 autonomous fine-tuning。
# 默认每张 GPU 同时运行 3 个任务。

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON=${PYTHON:-python}
read -r -a SEED_LIST <<< "${SEEDS:-0 2 4 8 16 32 64 128 256 512}"
read -r -a GPU_LIST <<< "${GPUS:-cuda:0 cuda:1}"
read -r -a PORT_LIST <<< "${PORTS:-6019 6020}"
EPOCHS=100
WARMUP_EPOCHS=10
GUIDED_EPOCHS=40
EVAL_EVERY=${EVAL_EVERY:-5}
REPEATS=${REPEATS:-1}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-3}
LLM_MODEL=${LLM_MODEL:-llama3.1}
TEACHER_MODE=${TEACHER_MODE:-llm}
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
  DRY_RUN=1
  shift
fi
if (( $# > 0 )); then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi
for value in "$EPOCHS" "$WARMUP_EPOCHS" "$GUIDED_EPOCHS" "$EVAL_EVERY" "$REPEATS" "$WORKERS_PER_GPU"; do
  if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then
    echo "EPOCHS, REPEATS and WORKERS_PER_GPU must be positive integers." >&2
    exit 2
  fi
done
if (( ${#GPU_LIST[@]} == 0 || ${#PORT_LIST[@]} < ${#GPU_LIST[@]} )); then
  echo "Provide at least one GPU and one PORTS entry per GPU (in matching order)." >&2
  exit 2
fi
for name in US_100.npz US_snames10.npz US_stock_with_news_100.csv; do
  if [[ ! -f "$PROJECT_DIR/data/$name" ]]; then
    echo "Missing dataset: $PROJECT_DIR/data/$name" >&2
    exit 1
  fi
done
if (( ! DRY_RUN )) && ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python not found: $PYTHON. Activate the training environment or set PYTHON." >&2
  exit 1
fi

# 使用独立结果目录和 teacher cache，避免与默认 15 股票实验混用。
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}
if [[ ! $RUN_ID =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID may contain only letters, digits, dot, underscore and hyphen." >&2
  exit 2
fi
OUTPUT_DIR="$PROJECT_DIR/results_asg_hmarl_us100_s10/$RUN_ID"
MODEL_TAG=${LLM_MODEL//\//_}
CACHE_PATH="$SCRIPT_DIR/cache/asg_hmarl_teacher_cache_${MODEL_TAG}_us100_s10.json"
tasks=()
for ((r=1; r<=REPEATS; r++)); do
  for seed in "${SEED_LIST[@]}"; do
    tasks+=("$r $seed")
  done
done
total_workers=$(( ${#GPU_LIST[@]} * WORKERS_PER_GPU ))

run_worker() {
  local worker_id=$1 gpu=$2 port=$3
  local task_id repeat_id seed task_dir status=0
  local -a cmd
  # 各 worker 按固定步长领取任务，无需共享临时队列或文件锁。
  for ((task_id=worker_id; task_id<${#tasks[@]}; task_id+=total_workers)); do
    read -r repeat_id seed <<< "${tasks[$task_id]}"
    task_dir="$OUTPUT_DIR/repeat_${repeat_id}_seed_${seed}"
    cmd=("$PYTHON" -u "$SCRIPT_DIR/run_asg_hmarl.py"
      --market US
      --num-stocks 100
      --num-sectors 10
      --device "$gpu"
      --port "$port"
      --seed "$seed"
      --gamma 0.99
      --buffer-size 10000
      --low-level-critic-type mlp
      --rl-algo ddpg
      --update-every 10
      --batch-size 512
      --max-grad-norm 0.5
      --actor-lr 0.0001
      --high-level-actor-lr 0.0001
      --share-low-level
      --high-level-expl-noise 0.05
      --expl-noise 0.10
      --high-expl-guided-final 0.02
      --low-expl-guided-final 0.05
      --high-expl-finetune-final 0.001
      --low-expl-finetune-final 0.002
      --high-teacher-tau 1
      --teacher-mode "$TEACHER_MODE"
      --llm-model "$LLM_MODEL"
      --teacher-cache-path "$CACHE_PATH"
      --high-alpha-init 0.10
      --high-alpha-final 0.01
      --low-alpha-init 0.10
      --low-alpha-final 0.01
      --high-level-interval 1
      --inference-momentum-weight 0.995
      --inference-equity-exposure 0.85
      --momentum-lookback 10
      --momentum-skip 5
      --momentum-topk 5
      --momentum-rebalance-interval 21
      --epochs "$EPOCHS"
      --warmup-epochs "$WARMUP_EPOCHS"
      --guided-epochs "$GUIDED_EPOCHS"
      --eval-every "$EVAL_EVERY"
      --checkpoint-metric sharpe
      --results_dir_name "$task_dir/results/"
      --ckpt "$task_dir/model.pt")
    echo "GPU=$gpu port=$port repeat=$repeat_id seed=$seed epochs=$EPOCHS"
    if (( DRY_RUN )); then
      printf '%q ' "${cmd[@]}"
      printf '\n'
      continue
    fi
    mkdir -p "$task_dir"
    echo "Log: $task_dir/train_test.log"
    printf '%q ' "${cmd[@]}" > "$task_dir/command.sh"
    printf '\n' >> "$task_dir/command.sh"
    if "${cmd[@]}" >"$task_dir/train_test.log" 2>&1; then
      echo "Completed: repeat=$repeat_id seed=$seed"
    else
      echo "Failed: repeat=$repeat_id seed=$seed; see $task_dir/train_test.log" >&2
      tail -n 12 "$task_dir/train_test.log" >&2
      status=1
    fi
  done
  return "$status"
}

echo "US / 100 stocks / 10 sectors | tasks=${#tasks[@]} | workers=$total_workers"
echo "Results: $OUTPUT_DIR"
pids=()
worker_id=0
for i in "${!GPU_LIST[@]}"; do
  for ((w=0; w<WORKERS_PER_GPU; w++)); do
    if (( DRY_RUN )); then
      run_worker "$worker_id" "${GPU_LIST[$i]}" "${PORT_LIST[$i]}"
    else
      run_worker "$worker_id" "${GPU_LIST[$i]}" "${PORT_LIST[$i]}" &
      pids+=("$!")
    fi
    worker_id=$((worker_id + 1))
  done
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status == 0 && DRY_RUN == 0 )); then
  echo "All training/testing tasks completed. Running offline performance analysis."
  "$PYTHON" "$PROJECT_DIR/analyse/analyse_asg_hmarl_us100.py" --run-dir "$OUTPUT_DIR" || status=1
elif (( status != 0 )); then
  echo "Some training/testing tasks failed." >&2
fi
if (( status == 0 )); then
  echo "All done."
fi
exit "$status"
