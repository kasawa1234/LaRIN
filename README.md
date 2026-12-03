# LaRIN: Latent Relation Induction for Gene Regulatory Network Inference

This is the official codebase of the paper [LaRIN: Latent Relation Induction for Gene Regulatory Network Inference](https://openreview.net/forum?id=naobVpVbJG), accepted by **AAAI 2027**.

[Jiaze Song](https://kasawa1234.github.io), Runhao Zhao, [Minghao Xu](https://chrisallenming.github.io), [Bin Cui](https://cuibinpku.github.io)

## Overview

We present **LaRIN**, a latent relation induction framework that reformulates binary GRN inference as latent multi-relational graph learning without requiring relation annotations. A shared vector-quantization codebook induces discrete latent relation types that condition both message passing and edge prediction, while the **Residual Latent-Relation Odds Decoder** combines shared base odds with marginalized relation-specific evidence for binary prediction. We further propose **PreLaRIN**, a pretrained variant of LaRIN with a **Masked Latent Relation Recovery (MLRR)** objective that jointly recovers teacher-generated relation targets and masked regulatory interactions from residual-graph context, improving relation inference for unobserved edges. Extensive benchmark results on BEELINE-KGC show the superiority of **LaRIN** and the further improvements of **PreLaRIN**.

This codebase is based on PyTorch and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/). It relies on [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) for the relation codebook.

## Installation

You may install the dependencies of LaRIN as below. The experiments were run with Python 3.9 and PyTorch 2.6.0.

```bash
conda create -n larin python=3.9
conda activate larin

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

We provide the seven cell-type networks of BEELINE (`hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, `mHSC-L`), each with the `TFs+500` and `TFs+1000` regulator subsets, under the inductive gene-holdout setting:

```
benchmark_dataset
 └── Specific Dataset
     ├── hESC
     │   ├── TFs+500
     │   │   ├── BL--ExpressionData.csv
     │   │   ├── TF.csv
     │   │   └── ...
     └── ...
data_tf_holdout
 └── Specific
     ├── hESC
     │   ├── TFs+500
     │   │   ├── Train_set.csv
     │   │   ├── Validation_set.csv
     │   │   ├── Test_set.csv
     │   │   ├── TF.csv
     │   │   ├── TF_train.csv
     │   │   └── TF_holdout.csv
     └── ...
```

`Train_set.csv`, `Validation_set.csv` and `Test_set.csv` list directed regulator–target pairs (`TF`, `Target`, `Label`) by gene index. `TF_holdout.csv` holds the held-out regulators, which are absent from the training graph and revealed only at validation and test time.

## Model Training

### Experimental Configurations

We provide a yaml based config for the experiments in our paper, stored in `./configs/larin.yaml`. It contains the final architecture, MLRR pretraining and downstream training hyperparameters shared by all 14 tasks; the launcher only fills in the task, seed and output paths.

The code is organized as follows:

```
src
 ├── larin.py       # LaRIN: relation encoder, VQ codebook, relation-conditioned message passing,
 │                  #        Residual Latent-Relation Odds Decoder
 ├── relation.py    # discrete relation induction (latent multi-relational graph)
 ├── mlrr.py        # Masked Latent Relation Recovery (MLRR) objective
 ├── pretrain.py    # MLRR pretraining entry point (PreLaRIN)
 ├── train.py       # downstream training, checkpoint selection and testing
 ├── data.py        # BEELINE-KGC data loading
 └── evaluation.py  # filtered Hits@K / MRR
```

### Launch Experiments

**LaRIN.** LaRIN is trained from scratch with the latent relation model and the residual latent-relation odds decoder. You can use the following command to run on one task with seed 0:

```bash
python scripts/run_larin.py --method larin --dataset hESC --tf-num 500 --seed 0 --gpu 0
```

**PreLaRIN.** PreLaRIN is first pretrained with the MLRR objective and then fine-tuned from the last pretraining checkpoint of the same seed. Both stages run with a single command:

```bash
python scripts/run_larin.py --method prelarin --dataset hESC --tf-num 500 --seed 0 --gpu 0
```

Each run writes to `runs/<method>/<dataset>/TFs+<n>/seed_<seed>/`, containing the resolved `train_config.yaml` (and `pretrain_config.yaml` for PreLaRIN), the logs, the pretraining checkpoint (for PreLaRIN), and `results.csv` with the test metrics of the selected checkpoint. In our paper every task is reported over seeds 0, 1 and 2.

## License

This codebase is released under the Apache License 2.0 as in the [LICENSE](LICENSE) file.

## Citation

If you find this codebase helpful in your research, please cite the following paper.

```
@inproceedings{song2027larin,
  title={LaRIN: Latent Relation Induction for Gene Regulatory Network Inference},
  author={Jiaze Song and Runhao Zhao and Minghao Xu and Bin Cui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
