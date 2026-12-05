#!/usr/bin/env bash
# Assemble a Hugging Face Space (Streamlit SDK) for the demo in build/space/.
# Then: cd build/space && git init && git remote add origin https://huggingface.co/spaces/<user>/<name>
#       git add . && git commit -m "Deploy demo" && git push -u origin main
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/space
rm -rf "$OUT"
mkdir -p "$OUT/app" "$OUT/src" "$OUT/docs/results" "$OUT/.streamlit"
cp deploy/huggingface/README.md deploy/huggingface/requirements.txt "$OUT/"
cp app/streamlit_app.py "$OUT/app/"
cp -r src/expplatform "$OUT/src/"
find "$OUT/src" -name "__pycache__" -prune -exec rm -rf {} +
cp docs/results/real_data.json "$OUT/docs/results/"
cp .streamlit/config.toml "$OUT/.streamlit/"
echo "Space files in $OUT"
