#!/bin/bash
# render.sh OUTDIR [dpi]: deck -> PDF -> one JPEG per slide, for checking the layout
D="$(cd "$(dirname "$0")" && pwd)"; export PATH=/mnt/ssd_ext/lls/tools/lo/opt/libreoffice26.8/program:$PATH
SK=${PPTX_SKILL:-/home/lls/.claude/skills/synced/8e4807d0-9aab-4aa1-ae51-0b05fc6f38f3_a990f294-d4b0-4178-a229-43f7279e205b/pptx}
mkdir -p "$1"; cd "$1" && rm -f s-*.jpg && /mnt/ssd_ext/lls/loopquant_venv/bin/python "$SK/scripts/office/soffice.py" --headless --convert-to pdf "$D/loop_quant.pptx" && pdftoppm -jpeg -r "${2:-70}" loop_quant.pdf s && ls
