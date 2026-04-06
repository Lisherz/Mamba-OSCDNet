# Mamba-OSCDNet
This repository contains the code for Mamba-OSCDNet: A Mamba-Based Siamese Network with Cross-Attention Fusion and Contrastive Learning for Optical-SAR Change Detection.(https://link.springer.com/chapter/10.1007/978-981-96-9952-0_7)

🧠 Introduction

![18](https://github.com/user-attachments/assets/6e2f0aa6-74a4-40fa-b2e8-86344671fa22)

This study introduces Mamba-OSCDNet, a Mamba-based heterogeneous image change detection network, with its full structure depicted in Fig. The Mamba-OSCDNet consists of three key components: (i) a Siamese Mamba Encoder for heterogeneous image feature extraction, (ii) the proposed CAMFM for feature interaction, and (iii) a Channel-Aware Visual State Space (CAVSS) Decoder. Specifically, the optical-SAR image pair is first input into a Siamese network for initial feature extraction, followed by cross-modal interaction via the CAMFM module using multi-level features. During decoding, the fused features at each hierarchy are enhanced by the CAVSS module, which integrates upsampling operations to optimize feature representation. The refined features are then sent to the classifier to produce the change detection map.

🌟 Datasets

California、Gloucester I/II、Shuguang from https://github.com/lixinghua5540/MTCDN?tab=readme-ov-fileCD

📌 Training and evaluation

单GPU训练：CUDA_VISIBLE_DEVICES="0" python train.py -d 0 -n "dataset_name"

多GPU训练：NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES="0,1" python -m torch.distributed.launch --nproc_per_node=2 --master_port 29502 train.py -p 29502 -d 0,1 -n "dataset_name




