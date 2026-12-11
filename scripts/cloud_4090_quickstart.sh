#!/usr/bin/env bash
# SchemaGuard JSS Study — One-Click RTX 4090 (24GB) Cloud Runner (AutoDL / RunPod / Vast.ai)
# Usage:
#   bash scripts/cloud_4090_quickstart.sh setup   # Install deps (~2 min, can run in CPU/no-GPU mode!)
#   bash scripts/cloud_4090_quickstart.sh smoke   # ¥3-¥5 probe: Qwen3-1.7B + Qwen3-8B on smoke_80.jsonl (~20 min)
#   bash scripts/cloud_4090_quickstart.sh full    # ¥25-¥45 full run: 1.7B/4B/8B/14B + Llama-3.1-8B on all 754 items
set -euo pipefail

MODE="${1:-smoke}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$MODE" == "setup" ]]; then
  echo "[Setup] Installing pinned inference dependencies..."
  pip install -U "transformers>=4.51.0" "xgrammar>=0.1.18" "accelerate>=1.2.0" "bitsandbytes>=0.45.0" "jsonschema>=4.23.0" "sentencepiece" "protobuf"
  python tests/test_schemaguard.py -v
  echo "[Setup] Done! Next run: bash scripts/cloud_4090_quickstart.sh smoke"
  exit 0
fi

mkdir -p runs_smoke runs_full results_smoke results_full

if [[ "$MODE" == "smoke" ]]; then
  echo "=== Phase 1: RTX 4090 Low-Cost Smoke Probe (< ¥5, ~20 min) ==="
  for MODEL in "Qwen/Qwen3-1.7B" "Qwen/Qwen3-8B"; do
    TAG="$(echo "$MODEL" | tr '/:' '__')"
    python scripts/run_inference.py \
      --model "$MODEL" \
      --dataset data/smoke_80.jsonl \
      --out "runs_smoke/${TAG}_smoke80.jsonl" \
      --arms smoke \
      --max-new-tokens 256
  done
  python scripts/evaluate_results.py --data-dir data --runs-dir runs_smoke --out-dir results_smoke
  echo "=== Smoke Complete! Inspect results_smoke/rq1_rq2_summary.csv ==="
  exit 0
fi

if [[ "$MODE" == "full" ]]; then
  echo "=== Phase 2: RTX 4090 Full JSS Benchmark Suite (¥25-¥45) ==="
  DATASETS=(
    "data/sroie_flat.jsonl"
    "data/sroie_nested.jsonl"
    "data/sgd_mixed.jsonl"
    "data/sgd_multi.jsonl"
    "data/public_notices.jsonl"
  )

  # 1.7B / 4B / 8B in bf16 (~4GB - 16GB VRAM on 24GB 4090)
  for MODEL in "Qwen/Qwen3-1.7B" "Qwen/Qwen3-4B" "Qwen/Qwen3-8B" "HuggingFaceTB/SmolLM2-1.7B-Instruct" "meta-llama/Llama-3.1-8B-Instruct"; do
    TAG="$(echo "$MODEL" | tr '/:' '__')"
    for DS in "${DATASETS[@]}"; do
      DS_NAME="$(basename "$DS" .jsonl)"
      python scripts/run_inference.py \
        --model "$MODEL" \
        --dataset "$DS" \
        --out "runs_full/${TAG}__${DS_NAME}.jsonl" \
        --arms default \
        --max-new-tokens 256
    done
  done

  # 14B in 8-bit (~15GB VRAM on 24GB 4090)
  for DS in "${DATASETS[@]}"; do
    DS_NAME="$(basename "$DS" .jsonl)"
    python scripts/run_inference.py \
      --model "Qwen/Qwen3-14B" \
      --dataset "$DS" \
      --out "runs_full/Qwen__Qwen3-14B-8bit__${DS_NAME}.jsonl" \
      --arms default \
      --load-in-8bit \
      --max-new-tokens 256
  done

  python scripts/evaluate_results.py --data-dir data --runs-dir runs_full --out-dir results_full
  echo "=== Full Run Complete! Package runs_full/ and results_full/ back to local machine. ==="
  exit 0
fi

echo "Unknown mode: $MODE (use setup | smoke | full)"
exit 1
