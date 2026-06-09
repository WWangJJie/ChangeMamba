#!/bin/bash

# 初始化 Conda
eval "$(conda shell.bash hook)"
# 设置环境变量（如果需要）
conda activate changemamba
export CUDA_VISIBLE_DEVICES=3,4

python3 changedetection/script/infer_MambaBCD.py \
  --dataset LEVIR-CD+ \
  --model_type MambaBCD_Tiny \
  --cfg /data/mnt/MambaCD/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml \
  --test_dataset_path /data/mnt/MambaCD/LEVIR-CD+/test \
  --test_data_list_path /data/mnt/MambaCD/LEVIR-CD+/test_list.txt \
  --result_saved_path /data/mnt/MambaCD/changedetection/results/chaged_models \
  --resume /data/mnt/MambaCD/changedetection/checkpoints/changed_models/LEVIR-CD+/MambaBCD_Tiny_ep2_800k/17000_model.pth