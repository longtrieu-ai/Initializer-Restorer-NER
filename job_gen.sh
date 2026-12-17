CONFIG_DIR="${1:-./configs/1}"   
PY_CMD="python diffusionner.py train --config"
LOG_DIR="./logs"
START_DELAY=30
mkdir -p "$LOG_DIR"

if [[ ! -d "$CONFIG_DIR" ]]; then
  echo "ERROR: Thư mục '$CONFIG_DIR' không tồn tại."
  exit 1
fi

mapfile -t CONF_FILES < <(ls -1 "$CONFIG_DIR"/*.conf 2>/dev/null || true)

if [[ ${#CONF_FILES[@]} -eq 0 ]]; then
  echo "ERROR: Không tìm thấy file .conf trong '$CONFIG_DIR'."
  exit 1
fi

echo "[INFO] Found ${#CONF_FILES[@]} config(s) in '$CONFIG_DIR'"
echo "[INFO] Logs will be saved to '$LOG_DIR'"
echo "[INFO] Running ALL configs with ${START_DELAY}s stagger to avoid same timestamp folders."

pids=()
cleanup() {
  echo -e "\n[INFO] Nhận tín hiệu, đang dừng các job..."
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" || true
    fi
  done
  wait || true
  echo "[INFO] Đã dừng."
  exit 130
}
trap cleanup INT TERM

for conf in "${CONF_FILES[@]}"; do
  base="$(basename "$conf" .conf)"
  log_file="${LOG_DIR}/${base}.log"

  echo "[RUN] $conf -> log: $log_file"
  echo "[INFO] Sleeping ${START_DELAY}s before starting to prevent same-second timestamp collisions..."
  sleep "$START_DELAY"   

  # Bạn có thể đặt env tuỳ ý trước khi chạy (nếu cần):
  # export CUDA_VISIBLE_DEVICES=0
  export TOKENIZERS_PARALLELISM=false
  # export TORCH_DTYPE=float16  # nếu mô hình hỗ trợ fp16/bf16 để giảm VRAM

  # Chạy nền và ghi log (stdbuf để flush theo dòng)
  (stdbuf -oL -eL $PY_CMD "$conf" 2>&1 | tee "$log_file") &
  pids+=("$!")
done

wait
echo "[INFO] All jobs finished."
