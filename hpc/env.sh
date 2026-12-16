#!/usr/bin/env bash
if [[ $0 == "${BASH_SOURCE[0]}" || $- == *i* ]]; then echo "Use bash hpc/setup.sh or bash hpc/run.sh, do not source env.sh interactively."; return 1 2>/dev/null || exit 1; fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export SCRATCH_ROOT="/scratch/$USER"
base=$(realpath -m "$SCRATCH_ROOT")
case "$(pwd -P)/" in "$base"/*) ;; *) echo "Run from $SCRATCH_ROOT only" >&2; exit 1;; esac
umask 077
r="$SCRATCH_ROOT/loopquant_runtime"
export LOOPQUANT_DATA="$SCRATCH_ROOT/loopquant_data_v1"
export VENV="$SCRATCH_ROOT/conda/envs/loopquant311"
export CONDA_PKGS_DIRS="$r/conda-pkgs" CONDA_ENVS_PATH="$SCRATCH_ROOT/conda/envs"
export HF_HOME="$LOOPQUANT_DATA/hf" HF_HUB_CACHE="$LOOPQUANT_DATA/hf/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_MODULES_CACHE="$HF_HOME/modules" HF_XET_CACHE="$HF_HOME/xet"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE" TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export XDG_CACHE_HOME="$r/cache" XDG_CONFIG_HOME="$r/config" XDG_DATA_HOME="$r/data" XDG_STATE_HOME="$r/state"
export TMPDIR="$r/tmp/${SLURM_JOB_ID:-setup}" TMP="$r/tmp/${SLURM_JOB_ID:-setup}" TEMP="$r/tmp/${SLURM_JOB_ID:-setup}"
export PIP_CACHE_DIR="$r/pip" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
export TORCH_HOME="$r/torch" TORCH_EXTENSIONS_DIR="$r/extensions" TORCHINDUCTOR_CACHE_DIR="$r/inductor"
export TRITON_CACHE_DIR="$r/triton" CUDA_CACHE_PATH="$r/cuda" MPLCONFIGDIR="$r/matplotlib"
export PYTHONUSERBASE="$r/python-user" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME PYTHONPYCACHEPREFIX PIP_TARGET PIP_PREFIX PIP_USER PIP_LOG
# Private home only inside project subprocesses, never in the calling login shell.
export HOME="$r/home"
for d in "$HOME" "$VENV" "$TMPDIR" "$CONDA_PKGS_DIRS" "$LOOPQUANT_DATA" "$HF_HOME" "$HF_HUB_CACHE" "$ROOT/logs" "$ROOT/results" "$SCRATCH_ROOT/sbatch" "$r"/{cache,config,data,state,pip,torch,extensions,inductor,triton,cuda,matplotlib}; do
    case "$(realpath -m "$d")/" in "$base"/*) ;; *) echo "Outside scratch: $d" >&2; exit 1;; esac
    if [[ $d != "$VENV" ]]; then mkdir -p "$d"; fi
done
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export LOOPQUANT_RESUME=1 LOOPQUANT_MEM_GB="${LOOPQUANT_MEM_GB:-36}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset LOOPQUANT_T
PY="$VENV/bin/python"
