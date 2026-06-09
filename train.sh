#!/bin/bash

# 初始化 Conda
eval "$(conda shell.bash hook)"
# 设置环境变量（如果需要）
conda activate changemamba
export CUDA_VISIBLE_DEVICES=3,4

# 设置 PYTHONPATH，让 Python 能找到 MambaCD 模块
export PYTHONPATH="/data/mnt/MambaCD:$PYTHONPATH"

python3 /data/mnt/MambaCD/changedetection/script/train_MambaBCD.py \
  --dataset LEVIR-CD+ \
  --batch_size 16 \
  --crop_size 256 \
  --max_iters 800000 \
  --model_type MambaBCD_Tiny \
  --model_param_path /data/mnt/MambaCD/changedetection/checkpoints/changed_models \
  --train_dataset_path /data/mnt/MambaCD/LEVIR-CD+/train \
  --train_data_list_path /data/mnt/MambaCD/LEVIR-CD+/train_list.txt \
  --test_dataset_path /data/mnt/MambaCD/LEVIR-CD+/test \
  --test_data_list_path /data/mnt/MambaCD/LEVIR-CD+/test_list.txt \
  --cfg /data/mnt/MambaCD/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml \
  --pretrained_weight_path /data/mnt/MambaCD/pretrained_weight/vssm_tiny_0230_ckpt_epoch_262.pth