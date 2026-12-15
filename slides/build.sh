#!/bin/bash
# Rebuild slides/loop_quant.pptx from results/. Needs node with pptxgenjs (PPT_TOOLS) and the pptx helper scripts (PPTX_SKILL).
export PPT_TOOLS=${PPT_TOOLS:-/mnt/ssd_ext/lls/tools/pptjs} PPTX_SKILL=${PPTX_SKILL:-/home/lls/.claude/skills/synced/8e4807d0-9aab-4aa1-ae51-0b05fc6f38f3_a990f294-d4b0-4178-a229-43f7279e205b/pptx}
export PATH=/mnt/ssd_ext/lls/tools/node/bin:/mnt/ssd_ext/lls/tools/lo/opt/libreoffice26.8/program:$PATH NODE_PATH=$PPT_TOOLS/node_modules
cd "$(dirname "$0")"; PY=/mnt/ssd_ext/lls/loopquant_venv/bin/python
node build.js && $PY "$PPTX_SKILL/scripts/office/validate.py" loop_quant.pptx
