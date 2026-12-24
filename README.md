# PEOT

![PEOT](figures/teaser.png)

Official implementation of the ECCV2026 paper "Learning Probabilistic Embeddings for Unsupervised Action Segmentation" by Shuai Li, Duc Manh Vu and Juergen Gall.

## Preparing your data
The `data` folder should be aranged in the following way:

```data
data
|--Breakfast
|  `--features
|     `--cereals
|        `--P03_cam01_P03_cereals.txt
|        `...
|     `--coffee
|     `--friedegg
|     `...
|  `--groundTruth
|     `--P03_cam01_P03_cereals
|     `...
|  `--mapping
|     `--mapping.txt
|
|--YTI
|  `...
|
|--FS
|  `...
|--desktop_assembly
|  `...
```

## Training

change into the PEOT directory `cd PEOT`, then run

`python train.py -s --rho 0.2 -r 0.04 -at 0.4 -ae 0.7 -lat 0.1 -ua -lc 1e-4 -d Breakfast` for **deter embeddings**.

`python train.py -pr -s --rho 0.2 -r 0.04 -at 0.4 -ae 0.7 -lat 0.1 -ua -lc 1e-4 -d Breakfast` for **prob embeddings**.

`python train.py -s --rho 0.2 -r 0.02 -lat 0.12 -ua -lc 5e-4 -d YTI` for **deter embeddings**.

`python train.py -pr -s --rho 0.2 -r 0.02 -lat 0.12 -ua -lc 5e-4 -d YTI` for **prob embeddings**.

`python train.py -s --rho 0.05 -r 0.02 -lat 0.1 -ua -lc 1e-4 -d FSeval` for **deter embeddings** (eval split).

`python train.py -pr -s --rho 0.05 -r 0.02 -lat 0.1 -ua -lc 1e-4 -d FSeval` for **prob embeddings** (eval split).

`python train.py -s --rho 0.25 -r 0.01 -lat 0.16 -ua -lr 5e-3 -lc 1e-3 -d desktop_assembly` for **deter embeddings**.

`python train.py -pr -ns 1 -s --rho 0.25 -r 0.01 -lat 0.16 -ua -lr 5e-3 -lc 1e-3 -d desktop_assembly` for **prob embeddings**.

## Inference

> **Warning:** training unsupervised action segmentation can be very tricky. The system architecture, randomness and PyTorch version may yield different initializations and therefore the results can vary even if you train with the same hyperparameters in your own machine, we
> therefore provide our trained checkpoints for reference. 

First, download the checkpoints for each of the dataset

| Breakfast | YTI | FSeval | desktop_assembly |
|:---:|:---:|:---:|:---:|
| [Checkpoint](https://drive.google.com/file/d/1eCFYpmUCaltJzCu2ec6-V3AhlaJ2zKCh/view) | [Checkpoint](https://drive.google.com/file/d/1_B_DiA3PBOZkDKxk99CwSGcnZ-ZJXvc6/view?usp=drive_link) | [Checkpoint](https://drive.google.com/file/d/13b_TTGSK7OUGUD75s_WlR2hdK4D5BMr5/view?usp=drive_link) | [Checkpoint](https://drive.google.com/file/d/1h-A3a9chCGYATghEzmyJ0Ze-QkgS8ST9/view?usp=drive_link) |

and put them under the `checkpoints` directory, then run

`python test.py -pr -s -d Breakfast` for MoF/F1/mIoU.

`python test.py -pr -s -d Breakfast -v` in addition to plot the visualizations.

`python test.py -pr -s -co -d Breakfast` to save the covariance matrix of the learned per-frame Gaussian.

change `Breakfast` to `YTI`, `FSeval` or `desktop_assembly` for other datasets.

for example, on Breakfast dataset you should be able to achieve results like this:

![PEOT](figures/Breakfast.png)

If you have any questions using this code, please open an issue. I'll respond ASAP.

## Working with your own data

The system takes feature matrix as input, rather than raw RGB videos, so you have to extract features first before running the code.

## Citing
If you find this code useful in your research, please consider citing:
```bibtex
@inproceedings{li2026learning,
  title={Learning Probabilistic Embeddings for Unsupervised Action Segmentation},
  author={Li, Shuai and Vu, Duc Manh and Gall, Juergen},
  booktitle={European Conference on Computer Vision},
  pages={432--450},
  year={2026},
  organization={Springer}
}
