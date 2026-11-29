#!/usr/bin/env bash
# 起本地 Qwen3.5-9B 的推理服务（vLLM，OpenAI 兼容接口），给评测和 Agent 用。
#
# 用法:
#     scripts/serve_local_model.sh                   # 后台启动，等到服务就绪才返回
#     scripts/serve_local_model.sh --stop            # 关闭服务，释放显存
#     scripts/serve_local_model.sh --foreground      # 在前台运行、直接看日志；Ctrl+C 关闭
#     scripts/serve_local_model.sh --port 8001 --gpu-memory-utilization 0.8
#
# 说明:
#     - 服务地址 http://127.0.0.1:8000/v1，模型名 Qwen3.5-9B，对应 configs/models.toml 里的
#       local-qwen3-5-9b。改了 --port 或 --host，那边的 base_url 也要跟着改。
#     - 判断服务是否就绪: curl -s http://127.0.0.1:8000/v1/models | grep -q Qwen3.5-9B
#     - 起好之后先检查后端: uv run python -I scripts/check_backend.py --model local-qwen3-5-9b
#     - 后台模式的日志在 runs/local_qwen_vllm.log，进程号写在 runs/local_qwen_vllm.pid。
#       服务已经在运行时再执行一次，不会重复启动，直接返回。
#     - 权重用 scripts/download_models.py 下载到 models/Qwen3.5-9B/（不入库），缺了脚本会提示。
#     - vLLM 不在项目的 uv 环境里，要单独装一个环境（实测的版本见 README）。按这个顺序找：
#       环境变量 QWEN_VLLM_ENV 指定的环境根目录；$HOME/miniconda3/envs/qwen35；当前 PATH 里的 vllm。
#     - 显卡可能是和别人共用的: 启动后占用的显存约为"显存总量 × --gpu-memory-utilization"
#       （默认 0.6，48 GB 的卡上约 29 GB），用完记得 --stop。
#     - vLLM 的几个参数照 Qwen3.5 官方模型卡的写法: --language-model-only 只加载语言模型;
#       --enable-auto-tool-choice 和 --tool-call-parser qwen3_coder 开启原生工具调用，少了它们
#       check_backend.py 不会通过; --reasoning-parser qwen3 把思考内容单独放进 reasoning_content。

set -euo pipefail

MODEL_NAME=Qwen3.5-9B # 权重目录 models/<名字>/，也是服务上的模型名
CONFIG_NAME=local-qwen3-5-9b # configs/models.toml 里对应的配置
VLLM_ENV=${QWEN_VLLM_ENV:-$HOME/miniconda3/envs/qwen35} # vLLM 所在环境的根目录
VLLM="" # vllm 可执行文件的位置，由 find_vllm 确定
HOST=127.0.0.1
PORT=8000
GPU_MEMORY_UTILIZATION=0.6
MAX_MODEL_LEN=131072
READY_TIMEOUT=600 # 最多等多久（秒）；权重不在系统缓存里时，加载要几分钟
FOREGROUND=0
STOP=0

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_DIR=$PROJECT_ROOT/models/$MODEL_NAME
RUNS_DIR=$PROJECT_ROOT/runs
LOG_FILE=$RUNS_DIR/local_qwen_vllm.log
PID_FILE=$RUNS_DIR/local_qwen_vllm.pid

log() { echo "[$(date '+%F %T')] $*"; }

die() {
  log "错误：$*"
  exit 1
}

usage() { # 打印文件开头的说明
  sed -n '2,/^[^#]/p' "$0" | sed '$d' | sed -e 's/^# \{0,1\}//'
}

server_ready() { curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$MODEL_NAME\""; }

listener_pid() { # 监听这个端口的进程号；只看得到自己启动的进程
  ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true
}

gpu_users() { # 显卡上现在有哪些进程在占显存
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null |
    tr '\n' ';' || true
}

find_vllm() { # 定出 vllm 在哪：默认位置找不到时，退回当前 PATH 上的 vllm；指定过的环境找不到就报错
  if [[ -x $VLLM_ENV/bin/vllm ]]; then
    VLLM=$VLLM_ENV/bin/vllm
    export CUDA_HOME=$VLLM_ENV # CUDA 的工具和库也从 vLLM 所在的环境里找
  elif [[ -n ${QWEN_VLLM_ENV:-} ]]; then
    die "找不到 vLLM：$VLLM_ENV/bin/vllm。QWEN_VLLM_ENV 要指向装了 vLLM 的环境根目录"
  else
    VLLM=$(command -v vllm || true)
    [[ -n $VLLM ]] ||
      die "找不到 vLLM：$HOME/miniconda3/envs/qwen35 下没有，PATH 上也没有。装法见 README，或者用环境变量 QWEN_VLLM_ENV 指定环境根目录"
    VLLM_ENV=""
  fi
}

build_command() { # 实际执行的命令，放在 VLLM 数组里
  VLLM=("$VLLM" serve "$MODEL_DIR" --served-model-name "$MODEL_NAME" --language-model-only
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --host "$HOST" --port "$PORT")
}

preflight() {
  [[ -f $MODEL_DIR/config.json && -f $MODEL_DIR/model.safetensors.index.json ]] ||
    die "找不到模型权重：$MODEL_DIR。先运行 uv run python -I scripts/download_models.py"
  local part
  part=$(find "$MODEL_DIR" -name '*.part' -print -quit 2>/dev/null || true)
  [[ -z $part ]] || die "权重还没下载完（有 $part）。重新运行 scripts/download_models.py 会接着下"
  command -v nvidia-smi >/dev/null || die "找不到 nvidia-smi，这台机器上没有可用的 NVIDIA 驱动"

  if server_ready; then
    log "服务已经在运行：http://$HOST:$PORT/v1（模型 $MODEL_NAME）"
    exit 0
  fi
  local other
  other=$(listener_pid)
  [[ -z $other ]] || die "端口 $PORT 已经被别的进程占用（pid $other）"

  local gpu
  gpu=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null |
    head -1 | tr -d ',') || gpu=""
  local users
  users=$(gpu_users)
  log "显卡：${gpu:-读不到显卡信息}；占显存的进程：${users:-无}"
}

stop_server() {
  local pid=""
  if [[ -s $PID_FILE ]]; then
    pid=$(cat "$PID_FILE")
    kill -0 "$pid" 2>/dev/null || pid=""
  fi
  pid=${pid:-$(listener_pid)}
  if [[ -z $pid ]]; then
    log "服务没有在运行（端口 $PORT 上没有监听进程）"
    rm -f "$PID_FILE"
    return 0
  fi
  log "关闭服务（pid $pid）"
  kill -TERM "$pid" 2>/dev/null
  local _
  for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  if kill -0 "$pid" 2>/dev/null; then # 一分钟还没退出：连同子进程（引擎进程）一起强制结束
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    sleep 2
  fi
  rm -f "$PID_FILE"
  local left
  left=$(gpu_users)
  log "已关闭；显卡上还在运行的进程：${left:-无}"
}

start_detached() {
  mkdir -p "$RUNS_DIR"
  log "后台启动 vLLM，日志在 $LOG_FILE"
  log "命令：$(printf '%q ' "${VLLM[@]}")"
  # setsid 让服务自成一组：调用这个脚本的那个终端或任务结束时，不会被一并带走
  setsid nohup "${VLLM[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  local pid=$!
  echo "$pid" >"$PID_FILE"

  local waited=0
  until server_ready; do
    # setsid 在个别调用方式下会派生新进程，所以进程号没了不等于启动失败：还要看端口上有没有人在听
    if ! kill -0 "$pid" 2>/dev/null && [[ -z $(listener_pid) ]]; then
      rm -f "$PID_FILE"
      tail -n 15 "$LOG_FILE"
      die "vLLM 启动失败，上面是日志的最后几行（$LOG_FILE）"
    fi
    if ((waited >= READY_TIMEOUT)); then
      stop_server
      die "等了 ${READY_TIMEOUT}s 服务还没就绪（日志：$LOG_FILE）"
    fi
    sleep 5
    waited=$((waited + 5))
  done
  kill -0 "$pid" 2>/dev/null || pid=$(listener_pid)
  echo "$pid" >"$PID_FILE"
  log "服务就绪：http://$HOST:$PORT/v1（模型 $MODEL_NAME，pid $pid，用时 ${waited}s）"
  log "对应的模型配置是 $CONFIG_NAME。检查后端：uv run python -I scripts/check_backend.py --model $CONFIG_NAME"
  log "用完以后关闭：scripts/serve_local_model.sh --stop"
}

start_foreground() {
  mkdir -p "$RUNS_DIR"
  local pid=""
  shutdown() { # Ctrl+C 或被终止时，把服务一起关掉
    if [[ -n $pid ]]; then
      kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  }
  trap shutdown INT TERM
  log "前台运行，Ctrl+C 关闭"
  log "命令：$(printf '%q ' "${VLLM[@]}")"
  "${VLLM[@]}" &
  pid=$!
  echo "$pid" >"$PID_FILE"
  local status=0
  wait "$pid" || status=$?
  rm -f "$PID_FILE"
  exit "$status"
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --stop)
      STOP=1
      shift
      ;;
    --foreground)
      FOREGROUND=1
      shift
      ;;
    --host)
      [[ $# -ge 2 ]] || die "--host 后面要跟一个地址"
      HOST=$2
      shift 2
      ;;
    --port)
      [[ $# -ge 2 ]] || die "--port 后面要跟一个端口号"
      [[ $2 =~ ^[0-9]+$ ]] || die "端口号要是整数，收到的是：$2"
      PORT=$2
      shift 2
      ;;
    --gpu-memory-utilization)
      [[ $# -ge 2 ]] || die "--gpu-memory-utilization 后面要跟一个 0 到 1 之间的数"
      [[ $2 =~ ^(1(\.0*)?|0?\.[0-9]+)$ && ! $2 =~ ^0*\.?0*$ ]] ||
        die "--gpu-memory-utilization 要是大于 0、不超过 1 的数，收到的是：$2"
      GPU_MEMORY_UTILIZATION=$2
      shift 2
      ;;
    --max-model-len)
      [[ $# -ge 2 ]] || die "--max-model-len 后面要跟一个 token 数"
      [[ $2 =~ ^[0-9]+$ ]] || die "--max-model-len 要是整数，收到的是：$2"
      MAX_MODEL_LEN=$2
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      usage
      die "不认识的参数：$1"
      ;;
  esac
done

if ((STOP)); then # 放在参数解析之后，--stop --port 8001 这样的写法才对得上端口
  stop_server
  exit 0
fi

find_vllm
build_command
preflight
if ((FOREGROUND)); then
  start_foreground
else
  start_detached
fi
