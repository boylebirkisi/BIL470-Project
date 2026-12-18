#!/bin/bash
# Fine-tunes ResNet18 on 1x H100 and extracts embeddings (finetune_extract.py). Run
# submit_rebuild_split.sbatch first -- this needs train_clean.txt / val_clean.txt.
# Submit with:
#   sbatch submit_finetune.sbatch "/absolute/path/to/selected_images-001"
#SBATCH --job-name=u5_finetune
#SBATCH --partition=gpu        # adjust to match this cluster's GPU partition name (check `sinfo`)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1           # bump to gpu:2 (and pass --batch accordingly) to use both H100s via
                                # DataParallel -- not required at this model/dataset size, 1x H100
                                # already finishes this in well under an hour
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=finetune_%j.log

set -euo pipefail
if [ -z "${1:-}" ]; then
    echo "Usage: sbatch submit_finetune.sbatch /path/to/selected_images-001" >&2
    exit 1
fi
IMAGES_DIR="$1"

module purge
module load cuda/12.4   # adjust to the exact module name from `module avail` on this cluster

cd "$SLURM_SUBMIT_DIR"
if [ ! -d env ]; then
    python3 -m venv env
    source env/bin/activate
    pip install --upgrade pip
    pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
else
    source env/bin/activate
fi

echo "GPUs visible to this job:"
nvidia-smi -L

python finetune_extract.py \
    --images "$IMAGES_DIR" \
    --data-dir . \
    --out features_ft \
    --batch 256 \
    --embed-batch 512 \
    --workers "$SLURM_CPUS_PER_TASK"
