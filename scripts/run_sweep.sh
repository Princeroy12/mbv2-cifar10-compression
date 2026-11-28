#!/usr/bin/env bash
# Alternative to `wandb agent`: run the sweep as a plain loop. Every run is logged to the same
# W&B project, so the Parallel Coordinates panel works the same way.
#   bash scripts/run_sweep.sh            (QAT_EPOCHS=2 by default)
#   QAT_EPOCHS=0 bash scripts/run_sweep.sh   (post-training quantization only, much faster)
set -e
QAT=${QAT_EPOCHS:-2}
WANDB_FLAG=${WANDB_FLAG:---wandb}

# 12-run grid: weight bits x activation bits (stem/classifier at 8 bit, depthwise at 8 bit)
for W in 8 6 4 3; do
  for A in 8 6 4; do
    python test.py --weight_quant_bits $W --activation_quant_bits $A \
      --first_last_bits 8 --dw_bits 8 --qat_epochs $QAT $WANDB_FLAG
  done
done

# Extra runs: what happens if the depthwise layers are also pushed to low precision
python test.py --weight_quant_bits 4 --activation_quant_bits 8 --dw_bits 4 --qat_epochs $QAT $WANDB_FLAG
python test.py --weight_quant_bits 4 --activation_quant_bits 4 --dw_bits 4 --qat_epochs $QAT $WANDB_FLAG
python test.py --weight_quant_bits 2 --activation_quant_bits 8 --dw_bits 8 --qat_epochs $QAT $WANDB_FLAG

python scripts/summarize.py
