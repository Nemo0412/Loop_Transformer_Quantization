#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
echo "Python=$PY cache=$r temp=$TMPDIR data=$LOOPQUANT_DATA"
df -h "$SCRATCH_ROOT"
if [[ ! -x "$PY" ]]; then
    "${CONDA_EXE:-conda}" create -y -p "$VENV" python=3.11 pip
fi
"$PY" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10-3.12"'
"$PY" -c 'import sys,tempfile,os; from pathlib import Path; root=Path(os.environ["SCRATCH_ROOT"]).resolve(); paths=[Path(x).resolve() for x in (sys.prefix,tempfile.gettempdir(),Path.home())]; print(paths); assert all(p.is_relative_to(root) for p in paths)'
"$PY" -m pip install 'torch==2.8.0' --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
"$PY" -m pip install transformers==4.55.0 tokenizers==0.21.4 huggingface-hub==0.34.4 safetensors==0.6.2 numpy==1.26.4 pyarrow==18.1.0 scipy==1.13.1 matplotlib==3.9.4 accelerate==1.10.1
"$PY" -m pip check
"$PY" hpc/prepare.py "$@"
