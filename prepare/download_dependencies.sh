#!/bin/bash
# Download all external dependencies required for MDM generation and evaluation.
# Run from the repo root: bash prepare/download_dependencies.sh

set -e

echo "=== Downloading SMPL body model ==="
mkdir -p body_models
cd body_models
gdown "https://drive.google.com/uc?id=1INYlGA76ak_cKGzvpOV2Pe6RkYTlXTW2"
unzip smpl.zip
rm smpl.zip
cd ..
echo "SMPL done."

echo ""
echo "=== Downloading GloVe embeddings (used by HumanML3D evaluators) ==="
gdown --fuzzy https://drive.google.com/file/d/1cmXKUT31pqd7_XpJAiWEo1K81TMYHA5n/view?usp=sharing
unzip glove.zip
rm glove.zip
echo "GloVe done."

echo ""
echo "=== Downloading T2M evaluator checkpoints (HumanML3D + KIT) ==="
gdown --fuzzy https://drive.google.com/file/d/1O_GUHgjDbl2tgbyfSwZOUYXDACnk25Kb/view
gdown --fuzzy https://drive.google.com/file/d/12liZW5iyvoybXD8eOw4VanTgsMtynCuU/view
unzip t2m.zip
unzip kit.zip
rm t2m.zip kit.zip
echo "T2M evaluators done."

echo ""
echo "All dependencies downloaded successfully."
