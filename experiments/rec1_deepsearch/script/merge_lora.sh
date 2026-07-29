#!/usr/bin/env bash
set -euo pipefail

: "${ADAPTER_PATH:?Set ADAPTER_PATH to an SFT checkpoint directory}"

swift export \
    --adapters "$ADAPTER_PATH" \
    --merge_lora true
