#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Idempotent one-shot environment installer for ProMoE-Plus GPU servers.
#
# Sets up:
#   1. Training / sampling env (default: `promoe_gemm`, Python 3.10, PyTorch 2.9.1 +
#      CUDA 12.8 + Triton 3.5.1): supports A100/A800 (SM80) via unpadded Triton
#      Grouped GEMM, H100/H800/H200 (SM90) via CUTLASS 3.x torch._grouped_mm
#      (with Triton fallback), and B200 (SM100) seamlessly without reinstalling.
#   2. Evaluation env (default: `fid_eval`, Python 3.9, TensorFlow 2.6.0 +
#      cudatoolkit 11.2 / cuDNN 8.1) matching scripts/_python_env.sh.
#
# Usage:
#   bash scripts/setup_env.sh [options]
#
# Options:
#   --mode all|train|eval       Which environment(s) to install (default: all)
#   --train-only                Shorthand for --mode train
#   --eval-only                 Shorthand for --mode eval
#   --cuda cu128|cu126|cu128-pytorch
#                               CUDA wheel source for PyTorch 2.9.1 (default: cu128).
#                               `cu128` uses PyPI / --pip-index-url directly (Linux
#                               x86_64 PyPI torch==2.9.1 natively bundles CUDA 12.8
#                               + triton==3.5.1). `cu126` / `cu128-pytorch` install
#                               torch & torchvision from download.pytorch.org/whl/.
#   --envs-dir DIR              Install environments at DIR/<train-env> and
#                               DIR/<eval-env> (env: PROMOE_CONDA_ENVS_DIR).
#                               If omitted, uses /mnt/data2/yujie/.conda/envs
#                               when /mnt/data2/yujie/.conda exists & is writable,
#                               otherwise uses the active conda installation's envs dir.
#   --train-env NAME            Training conda env name (default: promoe_gemm)
#   --eval-env NAME             Evaluation conda env name (default: fid_eval)
#   --pip-index-url URL         Optional PyPI mirror URL (env: PROMOE_PIP_INDEX_URL)
#   --with-preprocess           Also install pyarrow (<22 for Py3.10) for parquet prep
#   --recreate                  Remove existing target env(s) before creating
#   --skip-verify               Skip post-install Python/Triton/CUDA import checks
#   --dry-run                   Print planned commands without modifying anything
#   -h, --help                  Show this help message
# ---------------------------------------------------------------------------
set -euo pipefail
unset CDPATH

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename -- "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CALLER_PWD="$(pwd)"

MODE="all"
CUDA_FLAVOR="${PROMOE_CUDA_FLAVOR:-cu128}"
ENVS_DIR="${PROMOE_CONDA_ENVS_DIR:-}"
TRAIN_ENV="${PROMOE_TRAIN_ENV_NAME:-promoe_gemm}"
EVAL_ENV="${PROMOE_EVAL_ENV_NAME:-fid_eval}"
PIP_INDEX_URL="${PROMOE_PIP_INDEX_URL:-}"
WITH_PREPROCESS=0
RECREATE=0
SKIP_VERIFY=0
DRY_RUN=0

TORCH_VERSION="2.9.1"
TORCHVISION_VERSION="0.24.1"
TRAIN_PYTHON_VERSION="3.10"
EVAL_PYTHON_VERSION="3.9"

usage() {
    awk '
        /^# -+$/ { block++; next }
        block == 1 { sub(/^# ?/, ""); print }
        block == 2 { exit }
    ' "${SCRIPT_PATH}"
}

require_opt_arg() {
    local opt="$1"
    local argc="$2"
    local val="${3:-}"
    if [[ "$argc" -lt 2 || -z "$val" || "$val" == -* ]]; then
        echo "ERROR: ${opt} requires a non-flag value" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            require_opt_arg "$1" "$#" "${2:-}"
            MODE="$2"; shift 2 ;;
        --train-only)
            MODE="train"; shift ;;
        --eval-only)
            MODE="eval"; shift ;;
        --cuda)
            require_opt_arg "$1" "$#" "${2:-}"
            CUDA_FLAVOR="$2"; shift 2 ;;
        --envs-dir)
            require_opt_arg "$1" "$#" "${2:-}"
            ENVS_DIR="$2"; shift 2 ;;
        --train-env)
            require_opt_arg "$1" "$#" "${2:-}"
            TRAIN_ENV="$2"; shift 2 ;;
        --eval-env)
            require_opt_arg "$1" "$#" "${2:-}"
            EVAL_ENV="$2"; shift 2 ;;
        --pip-index-url)
            require_opt_arg "$1" "$#" "${2:-}"
            PIP_INDEX_URL="$2"; shift 2 ;;
        --with-preprocess)
            WITH_PREPROCESS=1; shift ;;
        --recreate)
            RECREATE=1; shift ;;
        --skip-verify)
            SKIP_VERIFY=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

case "$MODE" in
    all|train|eval) ;;
    *) echo "ERROR: --mode must be one of: all, train, eval (got: ${MODE})" >&2; exit 2 ;;
esac

case "$CUDA_FLAVOR" in
    cu128|cu126|cu128-pytorch) ;;
    *) echo "ERROR: --cuda must be one of: cu128, cu126, cu128-pytorch (got: ${CUDA_FLAVOR})" >&2; exit 2 ;;
esac

if [[ -z "$TRAIN_ENV" || "$TRAIN_ENV" == "." || "$TRAIN_ENV" == */* || "$TRAIN_ENV" == *".."* ]]; then
    echo "ERROR: invalid --train-env name: ${TRAIN_ENV}" >&2
    exit 2
fi
if [[ -z "$EVAL_ENV" || "$EVAL_ENV" == "." || "$EVAL_ENV" == */* || "$EVAL_ENV" == *".."* ]]; then
    echo "ERROR: invalid --eval-env name: ${EVAL_ENV}" >&2
    exit 2
fi
if [[ "$MODE" == "all" && "$TRAIN_ENV" == "$EVAL_ENV" ]]; then
    echo "ERROR: --train-env and --eval-env must be distinct when --mode all (both are '${TRAIN_ENV}')" >&2
    exit 2
fi
if [[ -n "$PIP_INDEX_URL" && "$PIP_INDEX_URL" =~ [[:space:]] ]]; then
    echo "ERROR: --pip-index-url must not contain whitespace" >&2
    exit 2
fi

redact_url() {
    local url="$1"
    if [[ "$url" =~ ^([[:space:]]*[A-Za-z][A-Za-z0-9+.-]*://)([^/]+)@([^/]+.*)$ ]]; then
        printf '%s***@%s' "${BASH_REMATCH[1]}" "${BASH_REMATCH[3]}"
    else
        printf '%s' "$url"
    fi
}

run_cmd() {
    local arg
    printf '[setup_env] +'
    for arg in "$@"; do
        if [[ "$arg" =~ ^[[:space:]]*[A-Za-z][A-Za-z0-9+.-]*://[^/]+@ ]]; then
            arg="$(redact_url "$arg")"
        fi
        printf ' %q' "$arg"
    done
    printf '\n'
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}

find_conda() {
    if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
        echo "${CONDA_EXE}"
        return 0
    fi
    local from_path
    from_path="$(type -P conda 2>/dev/null || true)"
    if [[ -n "$from_path" && -x "$from_path" ]]; then
        echo "$from_path"
        return 0
    fi
    local candidates=(
        "/mnt/data2/yujie/.conda/bin/conda"
        "/mnt/data2/yujie/miniforge3/bin/conda"
        "/mnt/data2/yujie/miniconda3/bin/conda"
        "/mnt/workspace/yujie/.conda/bin/conda"
        "/mnt/workspace/yujie/miniforge3/bin/conda"
        "/mnt/workspace/yujie/miniconda3/bin/conda"
        "/opt/conda/bin/conda"
    )
    if [[ -n "${HOME:-}" ]]; then
        candidates+=(
            "${HOME}/miniforge3/bin/conda"
            "${HOME}/miniconda3/bin/conda"
            "${HOME}/anaconda3/bin/conda"
        )
    fi
    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

CONDA_BIN="$(find_conda || true)"
if [[ -z "$CONDA_BIN" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
        CONDA_BIN="conda"
    else
        echo "ERROR: conda executable not found in PATH or standard locations." >&2
        echo "Install miniforge/miniconda or set CONDA_EXE before running scripts/setup_env.sh." >&2
        exit 1
    fi
fi

resolve_envs_dir() {
    if [[ -n "$ENVS_DIR" ]]; then
        local resolved="$ENVS_DIR"
        if [[ "$resolved" != /* ]]; then
            while [[ "$resolved" == ./* ]]; do
                resolved="${resolved#./}"
            done
            if [[ "$resolved" == "." || -z "$resolved" ]]; then
                resolved="${CALLER_PWD%/}"
            else
                resolved="${CALLER_PWD%/}/${resolved}"
            fi
        fi
        echo "${resolved%/}"
        return 0
    fi
    if [[ -d "/mnt/data2/yujie/.conda" && -w "/mnt/data2/yujie/.conda" ]]; then
        echo "/mnt/data2/yujie/.conda/envs"
        return 0
    fi
    if [[ "$CONDA_BIN" != "conda" && -x "$CONDA_BIN" ]]; then
        local conda_base
        conda_base="$("$CONDA_BIN" info --base 2>/dev/null || true)"
        if [[ -n "$conda_base" ]]; then
            echo "${conda_base%/}/envs"
            return 0
        fi
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "<conda-base>/envs"
        return 0
    fi
    echo "ERROR: failed to resolve conda base directory from ${CONDA_BIN}; pass --envs-dir explicitly." >&2
    return 1
}

RESOLVED_ENVS_DIR="$(resolve_envs_dir)"
TRAIN_PREFIX="${RESOLVED_ENVS_DIR}/${TRAIN_ENV}"
EVAL_PREFIX="${RESOLVED_ENVS_DIR}/${EVAL_ENV}"
TRAIN_PYTHON="${TRAIN_PREFIX}/bin/python"
EVAL_PYTHON="${EVAL_PREFIX}/bin/python"

PIP_INDEX_ARGS=()
if [[ -n "$PIP_INDEX_URL" ]]; then
    PIP_INDEX_ARGS=(-i "$PIP_INDEX_URL")
fi

echo "[setup_env] repo_root      = ${REPO_ROOT}"
echo "[setup_env] conda          = ${CONDA_BIN}"
echo "[setup_env] mode           = ${MODE}"
echo "[setup_env] cuda_flavor    = ${CUDA_FLAVOR} (PyTorch ${TORCH_VERSION} + torchvision ${TORCHVISION_VERSION})"
echo "[setup_env] train_prefix   = ${TRAIN_PREFIX}"
echo "[setup_env] eval_prefix    = ${EVAL_PREFIX}"
[[ -n "$PIP_INDEX_URL" ]] && echo "[setup_env] pip_index_url  = $(redact_url "$PIP_INDEX_URL")"
[[ "$DRY_RUN" -eq 1 ]] && echo "[setup_env] dry_run        = 1 (no changes will be made)"

ensure_conda_env() {
    local prefix="$1"
    local py_ver="$2"

    if [[ "$RECREATE" -eq 1 && ( -d "$prefix" || "$DRY_RUN" -eq 1 ) ]]; then
        run_cmd "$CONDA_BIN" env remove -p "$prefix" -y
    fi

    if [[ "$RECREATE" -eq 1 || ! -x "${prefix}/bin/python" ]]; then
        run_cmd "$CONDA_BIN" create -p "$prefix" "python=${py_ver}" pip -y
    else
        echo "[setup_env] Reusing existing environment at ${prefix}"
    fi
}

install_non_torch_requirements() {
    local py_bin="$1"
    local req_pkgs=()
    local line
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        case "$line" in
            torch==*|torchvision==*|torch\ *|torchvision\ *) continue ;;
        esac
        req_pkgs+=("$line")
    done < "${REPO_ROOT}/requirements.txt"
    run_cmd "$py_bin" -m pip install "${req_pkgs[@]}" ${PIP_INDEX_ARGS[@]+"${PIP_INDEX_ARGS[@]}"}
}

install_train_env() {
    echo "[setup_env] === Installing training/sampling env (${TRAIN_ENV}) ==="
    ensure_conda_env "$TRAIN_PREFIX" "$TRAIN_PYTHON_VERSION"

    run_cmd "$TRAIN_PYTHON" -m pip install --upgrade pip setuptools wheel ${PIP_INDEX_ARGS[@]+"${PIP_INDEX_ARGS[@]}"}

    case "$CUDA_FLAVOR" in
        cu128)
            # On Linux x86_64, standard PyPI torch==2.9.1 natively bundles CUDA 12.8 + triton==3.5.1.
            # If reusing an existing env (without --recreate) that has a non-12.8 PyTorch build
            # (e.g., 2.9.1+cu126 or +cpu), PEP 440 treats it as satisfying torch==2.9.1; uninstall
            # first so PyPI cu128 replaces it. Run this read-only probe even in --dry-run so the
            # planned uninstall command is accurately previewed.
            if [[ "$RECREATE" -eq 0 && -x "$TRAIN_PYTHON" && "$(uname -s)" == "Linux" ]]; then
                local existing_torch_info
                existing_torch_info="$("$TRAIN_PYTHON" -IB -c 'import torch; print(torch.__version__, torch.version.cuda or "none", sep="|")' 2>/dev/null || true)"
                if [[ -n "$existing_torch_info" && "${existing_torch_info#*|}" != "12.8" ]]; then
                    echo "[setup_env] Replacing existing PyTorch (${existing_torch_info}) with CUDA 12.8"
                    run_cmd "$TRAIN_PYTHON" -m pip uninstall -y torch torchvision
                fi
            fi
            run_cmd "$TRAIN_PYTHON" -m pip install -r "${REPO_ROOT}/requirements.txt" ${PIP_INDEX_ARGS[@]+"${PIP_INDEX_ARGS[@]}"}
            ;;
        cu128-pytorch)
            run_cmd "$TRAIN_PYTHON" -m pip install \
                "torch==${TORCH_VERSION}+cu128" "torchvision==${TORCHVISION_VERSION}+cu128" \
                --index-url "https://download.pytorch.org/whl/cu128"
            install_non_torch_requirements "$TRAIN_PYTHON"
            ;;
        cu126)
            run_cmd "$TRAIN_PYTHON" -m pip install \
                "torch==${TORCH_VERSION}+cu126" "torchvision==${TORCHVISION_VERSION}+cu126" \
                --index-url "https://download.pytorch.org/whl/cu126"
            install_non_torch_requirements "$TRAIN_PYTHON"
            ;;
    esac

    if [[ "$WITH_PREPROCESS" -eq 1 ]]; then
        run_cmd "$TRAIN_PYTHON" -m pip install "pyarrow>=16.0.0,<22" ${PIP_INDEX_ARGS[@]+"${PIP_INDEX_ARGS[@]}"}
    fi

    if [[ "$SKIP_VERIFY" -eq 0 ]]; then
        echo "[setup_env] Verifying ${TRAIN_ENV} imports & MoE Grouped GEMM capability..."
        run_cmd "$TRAIN_PYTHON" -IB -c '
import platform, sys
sys.path.insert(0, sys.argv[1])
import torch, torchvision, diffusers, huggingface_hub, timm, accelerate
import numpy, scipy, sklearn, matplotlib, tensorboard, yaml, einops, easydict, colorlog, PIL, tqdm, thop
from models import triton_grouped_gemm as tgg
from models import moe_grouped_gemm as mgg

triton_ver = None
if tgg.is_triton_available():
    import triton
    triton_ver = getattr(triton, "__version__", "unknown")

print(f"Python          : {sys.version.split()[0]}")
print(f"PyTorch         : {torch.__version__} (CUDA={torch.version.cuda}, cuDNN={torch.backends.cudnn.version()})")
print(f"TorchVision     : {torchvision.__version__}")
print(f"Triton          : {triton_ver}")
print(f"Diffusers       : {diffusers.__version__} (huggingface_hub={huggingface_hub.__version__})")
print(f"timm/accelerate : timm={timm.__version__}, accelerate={accelerate.__version__}")
print(f"numpy/scipy     : numpy={numpy.__version__}, scipy={scipy.__version__}")

if platform.system() == "Linux" and platform.machine() == "x86_64" and triton_ver is None:
    raise RuntimeError("Triton is not importable on Linux x86_64; Triton Grouped GEMM will be unavailable")

if torch.cuda.is_available():
    dev = torch.device("cuda", 0)
    cc = torch.cuda.get_device_capability(dev)
    name = torch.cuda.get_device_name(dev)
    cap = mgg.probe_grouped_mm_support(dev)
    print(f"GPU[0]          : {name} (SM{cc[0]}{cc[1]})")
    print(f"MoE GroupedGEMM : supported={cap.supported}, backend={cap.backend}, requires_padding={cap.requires_padding}, reason={cap.reason}")
else:
    print("GPU[0]          : none visible (CPU-only verification passed)")
' "${REPO_ROOT}"
    fi
}

install_eval_env() {
    echo "[setup_env] === Installing evaluation env (${EVAL_ENV}) ==="
    ensure_conda_env "$EVAL_PREFIX" "$EVAL_PYTHON_VERSION"

    run_cmd "$CONDA_BIN" install -p "$EVAL_PREFIX" -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y
    run_cmd "$EVAL_PYTHON" -m pip install -r "${REPO_ROOT}/evaluation/requirements.txt" ${PIP_INDEX_ARGS[@]+"${PIP_INDEX_ARGS[@]}"}

    if [[ "$SKIP_VERIFY" -eq 0 ]]; then
        echo "[setup_env] Verifying ${EVAL_ENV} imports..."
        run_cmd "$EVAL_PYTHON" -IB -c '
import sys, tensorflow as tf, scipy, requests, tqdm
from PIL import Image
print(f"Eval Python     : {sys.version.split()[0]}")
print(f"TensorFlow      : {tf.__version__}")
print(f"Pillow          : {Image.__name__} OK")
'
    fi
}

if [[ "$MODE" == "all" || "$MODE" == "train" ]]; then
    install_train_env
fi

if [[ "$MODE" == "all" || "$MODE" == "eval" ]]; then
    install_eval_env
fi

echo "[setup_env] Done."
if [[ "$MODE" == "all" || "$MODE" == "train" ]]; then
    echo "[setup_env] Next (optional ~15s GPU parity & speedup check on A100/H800):"
    echo "  ${TRAIN_PYTHON} ${REPO_ROOT}/scripts/bench_moe_grouped_gemm.py"
fi
