# EFE

This is the open-source code for the work *Equivariant Feature Extraction: Enhancing 3D Point Cloud Analysis with Robust Rotational Invariance*.



### Installation

Please first install "torch" and "torch_geometric". Then you can use the following command for installation.

```
pip install -r requirements.txt
```

Code has been tested with Ubuntu 18.04, gcc 7.5.0, python 3.10, pytorch 1.12.0+cu113 and cuda 11.3.



### Data preparation

The training dataset can be accessed and downloaded from [Upload modelnet40_ply_hdf5_2048.zip · Msun/modelnet40 at d5dc795](https://huggingface.co/datasets/Msun/modelnet40/commit/d5dc795541800feeb7a4b3bd3142729a0d2adf7a). After downloading, extract it to the data/ folder.



### Training

The command for ModelNet40 training is following.

```
CUDA_VISIBLE_DEVICES=0,1,2,3 python main_cls.py --exp_name train --model selfdgcnn --rotate True
```



### Testing

Use the following command for testing.

```
CUDA_VISIBLE_DEVICES=0,1,2,3 python main_cls.py --exp_name test --model selfdgcnn --eval True --model_path model1.t7 --rotate True
CUDA_VISIBLE_DEVICES=0,1,2,3 python main_cls.py --exp_name test --model selfdgcnn --eval True --model_path model1.t7 --so3 True
```

