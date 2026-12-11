#!/usr/bin/env bash
set -euo pipefail

# One-Click Local Installer for Qwen3.5-9B-AppSec-v2.1 (Linux / WSL2 CUDA, Vulkan & CPU)

HF_REPO="alfonsomartin/Qwen3.5-9B-AppSec-v2.1"
INSTALL_DIR="${HOME}/qwen35-appsec-local"
QUANT="auto"
PORT="8080"
LLAMA_BIN_DIR=""
LOCAL_MODEL_PATH=""
NON_INTERACTIVE="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hf-repo) HF_REPO="$2"; shift 2 ;;
        --install-dir) INSTALL_DIR="$2"; shift 2 ;;
        --quant) QUANT="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --llama-bin-dir) LLAMA_BIN_DIR="$2"; shift 2 ;;
        --local-model-path) LOCAL_MODEL_PATH="$2"; shift 2 ;;
        --non-interactive) NON_INTERACTIVE="1"; shift ;;
        -h|--help)
            echo "Usage: $0 [--hf-repo REPO] [--install-dir DIR] [--quant auto|Q5_K_M|Q4_K_M|IQ4_XS|IQ3_M] [--port 8080] [--non-interactive]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

echo ""
echo "=============================================================="
echo "  Qwen3.5-9B-AppSec-v2.1  -  One-Click Linux Installer"
echo "  Apache-2.0  |  Zero Eval Leakage  |  imatrix Quant Pack"
echo "=============================================================="
echo ""

# 1. Detect NVIDIA GPU VRAM & Driver CUDA Version
GPU_NAME="CPU / Non-NVIDIA GPU"
VRAM_MIB=0
HAS_NVIDIA=0
DRIVER_CUDA=""

if command -v nvidia-smi >/dev/null 2>&1; then
    RAW_GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
    if [[ "$RAW_GPU" =~ ^(.+),\ *([0-9]+)$ ]]; then
        GPU_NAME="${BASH_REMATCH[1]}"
        VRAM_MIB="${BASH_REMATCH[2]}"
        HAS_NVIDIA=1
    fi
    SMI_FULL="$(nvidia-smi 2>/dev/null || true)"
    if [[ "$SMI_FULL" =~ CUDA(\ UMD)?\ Version:\ *([0-9]+\.[0-9]+) ]]; then
        DRIVER_CUDA="${BASH_REMATCH[2]}"
    fi
fi

if [[ "$HAS_NVIDIA" -eq 1 ]]; then
    VRAM_GB="$(awk -v m="$VRAM_MIB" 'BEGIN { printf "%.1f", m / 1024.0 }')"
    if [[ -n "$DRIVER_CUDA" ]]; then
        echo "[GPU] Detected: ${GPU_NAME} (${VRAM_GB} GB VRAM, Driver CUDA ${DRIVER_CUDA})"
    else
        echo "[GPU] Detected: ${GPU_NAME} (${VRAM_GB} GB VRAM)"
    fi
else
    echo "[GPU] No NVIDIA GPU detected via nvidia-smi. CPU / Vulkan fallback mode ready."
fi

# 2. Recommend Quant & Flags
RECOMMENDED="IQ3_M"
if [[ "$HAS_NVIDIA" -eq 1 ]]; then
    if [[ "$VRAM_MIB" -ge 10000 ]]; then
        RECOMMENDED="Q5_K_M"
    elif [[ "$VRAM_MIB" -ge 7000 ]]; then
        RECOMMENDED="Q4_K_M"
    elif [[ "$VRAM_MIB" -ge 5500 ]]; then
        RECOMMENDED="IQ4_XS"
    else
        RECOMMENDED="IQ3_M"
    fi
fi

CHOSEN_QUANT="$QUANT"
if [[ "$QUANT" == "auto" ]]; then
    CHOSEN_QUANT="$RECOMMENDED"
    if [[ "$NON_INTERACTIVE" -eq 0 && -z "$LOCAL_MODEL_PATH" && -t 0 ]]; then
        echo ""
        echo "Available imatrix-calibrated quantizations:"
        echo "  [1] Q5_K_M  - 12-32 GB VRAM (recommended for >=10 GB GPUs)"
        echo "  [2] Q4_K_M  - 8-10 GB VRAM  (recommended for 8 GB GPUs)"
        echo "  [3] IQ4_XS  - 6-8 GB VRAM   (recommended for 6 GB GPUs)"
        echo "  [4] IQ3_M   - 4-6 GB VRAM   (ultra-compact / partial offload / CPU)"
        echo ""
        read -rp "Press Enter for recommended [${RECOMMENDED}], or pick 1-4: " CHOICE
        case "${CHOICE:-}" in
            1) CHOSEN_QUANT="Q5_K_M" ;;
            2) CHOSEN_QUANT="Q4_K_M" ;;
            3) CHOSEN_QUANT="IQ4_XS" ;;
            4) CHOSEN_QUANT="IQ3_M" ;;
            *) CHOSEN_QUANT="$RECOMMENDED" ;;
        esac
    fi
fi

NGL=$([[ "$HAS_NVIDIA" -eq 1 ]] && echo 99 || echo 0)
case "$CHOSEN_QUANT" in
    Q5_K_M)
        MODEL_FILE="Qwen3.5-9B-AppSec-v2.1-Q5_K_M.gguf"
        CTX=32768
        DESC="12-32 GB VRAM  |  Highest accuracy (~99.5% quality)"
        ;;
    Q4_K_M)
        MODEL_FILE="Qwen3.5-9B-AppSec-v2.1-Q4_K_M.gguf"
        CTX=16384
        DESC="8-10 GB VRAM   |  Gold standard balance"
        ;;
    IQ4_XS)
        MODEL_FILE="Qwen3.5-9B-AppSec-v2.1-IQ4_XS.gguf"
        CTX=16384
        DESC="6-8 GB VRAM    |  Best low-VRAM smart pick"
        ;;
    IQ3_M)
        MODEL_FILE="Qwen3.5-9B-AppSec-v2.1-IQ3_M.gguf"
        CTX=8192
        if [[ "$HAS_NVIDIA" -eq 1 && "$VRAM_MIB" -lt 4500 ]]; then
            NGL=22
        fi
        DESC="4-6 GB VRAM    |  Ultra-compact imatrix floor (or CPU/partial offload)"
        ;;
    *)
        echo "Unsupported quant: $CHOSEN_QUANT" >&2
        exit 1
        ;;
esac

echo "[PLAN] Quant=${CHOSEN_QUANT} | Ctx=${CTX} | NGL=${NGL} | ${DESC}"

BIN_DIR="${INSTALL_DIR}/bin"
MODEL_DIR="${INSTALL_DIR}/models"
mkdir -p "$BIN_DIR" "$MODEL_DIR"

# 3. Ensure llama-server
RESOLVED_SERVER=""
if [[ -n "$LLAMA_BIN_DIR" && -x "${LLAMA_BIN_DIR}/llama-server" ]]; then
    BIN_DIR="$LLAMA_BIN_DIR"
    RESOLVED_SERVER="${BIN_DIR}/llama-server"
    echo "[LLAMA] Using provided llama-server at ${RESOLVED_SERVER}"
elif [[ -x "${BIN_DIR}/llama-server" ]]; then
    RESOLVED_SERVER="${BIN_DIR}/llama-server"
    echo "[LLAMA] Found existing llama-server at ${RESOLVED_SERVER}"
else
    if ! command -v python3 >/dev/null 2>&1; then
        echo "python3 is required to resolve GitHub release assets." >&2
        exit 1
    fi
    echo "[LLAMA] Fetching latest llama.cpp releases from GitHub..."
    RESOLVED_ASSETS="$(python3 - "$HAS_NVIDIA" "$DRIVER_CUDA" <<'PY'
import json
import re
import sys
import urllib.request

has_nvidia = sys.argv[1] == "1"
driver_cuda_str = sys.argv[2].strip()

def parse_ver(v):
    return tuple(int(x) for x in v.split("."))

driver_cuda = parse_ver(driver_cuda_str) if driver_cuda_str else None
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20",
    headers={"User-Agent": "Qwen35-AppSec-Installer"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    releases = json.loads(resp.read().decode("utf-8"))

inspected = []
for rel in releases:
    if rel.get("draft"):
        continue
    assets = rel.get("assets") or []
    if not assets:
        continue
    tag = rel.get("tag_name", "")
    inspected.append(tag)
    primary = None
    runtime = None

    if has_nvidia:
        cands = []
        for a in assets:
            m = re.match(r"^llama-.*-bin-ubuntu-cuda-(\d+\.\d+)-x64\.tar\.gz$", a["name"])
            if m:
                cands.append((parse_ver(m.group(1)), m.group(1), a))
        if cands:
            chosen = None
            if driver_cuda is not None:
                compat = sorted([c for c in cands if c[0] <= driver_cuda], key=lambda c: c[0], reverse=True)
                if compat:
                    chosen = compat[0]
            if chosen is None:
                c12 = sorted([c for c in cands if c[0][0] == 12], key=lambda c: c[0])
                chosen = c12[0] if c12 else sorted(cands, key=lambda c: c[0])[0]
            primary = chosen[2]
            ver_pat = re.escape(chosen[1])
            for a in assets:
                if re.match(rf"^cudart-llama-.*bin-ubuntu-cuda-{ver_pat}-x64\.tar\.gz$", a["name"]):
                    runtime = a
                    break

    if primary is None:
        for pat in (r"^llama-.*-bin-ubuntu-vulkan-x64\.tar\.gz$", r"^llama-.*-bin-ubuntu-x64\.tar\.gz$"):
            for a in assets:
                if re.match(pat, a["name"]):
                    primary = a
                    break
            if primary is not None:
                break

    if primary is not None:
        print(tag)
        print(primary["name"])
        print(primary["browser_download_url"])
        print(runtime["name"] if runtime else "")
        print(runtime["browser_download_url"] if runtime else "")
        sys.exit(0)

print(f"ERROR: no compatible Linux llama.cpp release in: {', '.join(inspected)}", file=sys.stderr)
sys.exit(1)
PY
)"
    mapfile -t ASSET_LINES <<< "$RESOLVED_ASSETS"
    REL_TAG="${ASSET_LINES[0]}"
    PRIMARY_NAME="${ASSET_LINES[1]}"
    PRIMARY_URL="${ASSET_LINES[2]}"
    RUNTIME_NAME="${ASSET_LINES[3]:-}"
    RUNTIME_URL="${ASSET_LINES[4]:-}"

    echo "[LLAMA] Selected release ${REL_TAG}: ${PRIMARY_NAME}"
    for pair in "${PRIMARY_NAME}|${PRIMARY_URL}" "${RUNTIME_NAME}|${RUNTIME_URL}"; do
        ANAME="${pair%%|*}"
        AURL="${pair#*|}"
        [[ -z "$ANAME" ]] && continue
        TMP_ARC="/tmp/${ANAME}"
        echo "[DOWNLOAD] ${ANAME}..."
        curl -fL -C - --retry 3 -o "$TMP_ARC" "$AURL"
        tar -xzf "$TMP_ARC" -C "$BIN_DIR"
        rm -f "$TMP_ARC"
    done

    RESOLVED_SERVER="$(find "$BIN_DIR" -type f -name "llama-server" | head -n 1 || true)"
    if [[ -z "$RESOLVED_SERVER" ]]; then
        echo "llama-server not found after extracting archive." >&2
        exit 1
    fi
    chmod +x "$RESOLVED_SERVER"
    BIN_DIR="$(dirname "$RESOLVED_SERVER")"
    echo "[LLAMA] Ready: ${RESOLVED_SERVER}"
fi

# 4. Model Path or Hugging Face Download
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
if [[ -n "$LOCAL_MODEL_PATH" ]]; then
    if [[ ! -f "$LOCAL_MODEL_PATH" ]]; then
        echo "LocalModelPath not found: $LOCAL_MODEL_PATH" >&2
        exit 1
    fi
    MODEL_PATH="$(realpath "$LOCAL_MODEL_PATH")"
    echo "[MODEL] Using local GGUF: ${MODEL_PATH}"
elif [[ -f "$MODEL_PATH" ]]; then
    echo "[MODEL] Found cached GGUF: ${MODEL_PATH}"
else
    URL="https://huggingface.co/${HF_REPO}/resolve/main/${MODEL_FILE}"
    echo "[DOWNLOAD] Fetching ${MODEL_FILE} from Hugging Face (resumable)..."
    curl -fL -C - --retry 5 -o "$MODEL_PATH" "$URL"
    echo "[MODEL] Saved to ${MODEL_PATH}"
fi

# 5. Write Launcher Scripts
START_SH="${INSTALL_DIR}/start_server.sh"
STOP_SH="${INSTALL_DIR}/stop_server.sh"

cat > "$START_SH" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${BIN_DIR}:\${LD_LIBRARY_PATH:-}"
echo "Starting Qwen3.5-9B-AppSec-v2.1 (${CHOSEN_QUANT}) on http://127.0.0.1:${PORT} ..."
exec "${RESOLVED_SERVER}" \\
  -m "${MODEL_PATH}" \\
  -ngl "${NGL}" \\
  -c "${CTX}" \\
  -ctk q8_0 \\
  -ctv q8_0 \\
  --jinja \\
  --host 127.0.0.1 \\
  --port "${PORT}"
EOF

cat > "$STOP_SH" <<'EOF'
#!/usr/bin/env bash
pkill -f "llama-server" 2>/dev/null || true
echo "Stopped llama-server (if running)."
EOF

chmod +x "$START_SH" "$STOP_SH"

echo ""
echo "=============================================================="
echo "  INSTALLATION COMPLETE"
echo "=============================================================="
echo "  Launcher     : ${START_SH}"
echo "  Stop Script  : ${STOP_SH}"
echo "  Web Chat UI  : http://127.0.0.1:${PORT}"
echo "  OpenAI API   : http://127.0.0.1:${PORT}/v1"
echo ""
echo "  Hermes Agent Setup:"
echo "    Base URL   : http://127.0.0.1:${PORT}/v1"
echo "    Model ID   : ${MODEL_FILE}"
echo "    API Key    : local-no-key-needed"
echo ""
