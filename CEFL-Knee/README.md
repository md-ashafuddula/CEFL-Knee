# CEFL-Knee: Communication-Efficient Federated Learning for Knee MRI Diagnosis Across Heterogeneous Institutions

Code for federated multiplane, multi-label knee MRI diagnosis using low-rank adaptation. The experiments use publicly available de-identified, MRNet and the Rijeka knee MRI dataset.

## Installation

Run the commands from the repository root in a Python environment with a compatible PyTorch and torchvision installation.

```bash
pip install -r requirements.txt
mkdir -p log
```

## Models

Efficient pretrained backbone for kne MRI, AlexNet variants use one encoder per available plane and a diagnostic classifier. FedELNet uses the ELNet backbone. Multiplane predictions are combined using logistic regression (LR). Existing runs (training.lr 5e-5, lora_lr_mult 10, patience 5, up to 60 rounds)

| Method | `--design` | Trainable convolutional parameters |
|---|---|---|
| FFL-Knee | `ffl_knee` | Conv1–5 |
| PFL-Knee | `pfl_knee` | Conv3–5 |
| CEFL-Knee | `cefl_knee` | LoRA on Conv2–5 |
| PFL-KLoRA | `pfl_klora` | LoRA on Conv3–5 |
| FedELNet | `fedelnet` | ELNet |

The LoRA configurations use rank 32 and alpha 64. The diagnostic classifiers are trained in all designs. The four aggregation options are `fedavg`, `fedprox`, `moon`, and `fednova`.

## Data and configurations

Obtain MRNet and Rijeka separately. Set `paths.mrnet_root`, `paths.rijeka_root`, `paths.partition_dir`, `paths.checkpoint_dir`, and `paths.results_dir` in the selected YAML file. The supplied paths are local examples relative to the repository root; **replace them with the actual locations on your system**. 
Existing partition manifests may themselves contain source volume paths that must match the local dataset locations.

| Federated evaluation settings | `--split` | Configuration |
|---|---|---|
| Centralized | `central` | `config/config_central.yaml` |
| Four clients | `multilabel_c4` | `config/config_multilabel_c4.yaml` |
| Six clients | `multilabel_c6fp` | `config/config_multilabel_c6fp.yaml` |
| Two clients, heterogeneous planes | `multilabel_c2` | `config/config_multilabel_c2.yaml` |
| MRNet–Rijeka | `medsplit` | `config/config_medsplit.yaml` |


Federated evaluation partitions are generated offline per seed and setting, with their paths specified in the configuration file.
We use the partition menifest to reproduce existing experiments. 


## Plot
```bash
python paper_plots/box_plot.py
python paper_plots/plot_fedklora_fedelnet_radar.py
```

## Run all five designs with FedAvg 

The recommended `run_pipeline.py` automatically performs:
`Split audit → Training → Best checkpoint selection using Tune set → MRNet valid evaluation → Rijeka external evaluation`

```bash
python scripts/split_audit.py --config config/config_multilabel_c4.yaml
```

```bash
nohup python -u scripts/run_all.py \
  --gpus 0 1 2 3 \
  --splits medsplit \
  --designs ffl_knee pfl_knee cefl_knee pfl_klora fedelnet \
  --aggs fedavg \
  --seeds 42 \
  > log/c4_all_designs_fedavg.log 2>&1 &
tail -f log/c4_all_designs_fedavg.log
```

First check that the dataset and partition directories in `config/config_multilabel_c4.yaml, config/config_multilabel_c2.yaml, and config/config_medsplit.yaml` match your server.

## Single experiment
2. Train + tune + final evaluation
Example: `FedKLoRA + FedAvg, split` 
<!-- splits (`multilabel_c4, multilabel_c6fp, multilabel_c2, medsplit, central`), 
seed 42, GPU 0`.
Four designs (`ffl_knee, pfl_knee, cefl_knee, pfl_klora, fedelnet`) -->
  <!-- --resume \ -->
  
```bash
nohup python -u scripts/run_pipeline.py \
  --config config/config_multilabel_c2.yaml \
  --split multilabel_c2 \
  --design cefl_knee \
  --aggregation fedavg \
  --seed 44 \
  --device cuda:2 \
  > log-c2ph/multilabel_c2_cefl_knee_FedAvg_s44.log 2>&1 &
tail -f log-c2ph/multilabel_c2_cefl_knee_FedAvg_s44.log
```
This selects the best checkpoint using the tune partition and subsequently evaluates that checkpoint on MRNet valid and Rijeka.

## To run all 15 experiment simultaneously
<!-- splits (`multilabel_c4, multilabel_c6fp, multilabel_c2, medsplit, central`),  -->
```bash
nohup python -u scripts/run_all.py \
  --gpus 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 \
  --splits medsplit \
  --designs ffl_knee pfl_knee cefl_knee pfl_klora fedelnet \
  --aggs fedavg \
  --seeds 42 \
  > log/medsplit_all_designs_fedavg.log 2>&1 &
tail -f log/medsplit_all_designs_fedavg.log
```

## Training and evaluation

The pipeline check the split, trains the model, selects the checkpoint on the tuning set, and evaluates on MRNet valid and Rijeka.

```bash
python scripts/run_pipeline.py \
  --config config/config_multilabel_c4.yaml \
  --split multilabel_c4 \
  --design cefl_knee \
  --aggregation fedavg \
  --seed 42 \
  --device cuda:0
```

For the centralized FFL-Knee reference, select `config/config_central.yaml`, `--split central`, and `--design ffl_knee`.

Run multiple experiments using the GPU queue:
```bash
python scripts/run_all.py \
  --gpus 0 1 \
  --splits multilabel_c4 multilabel_c6fp multilabel_c2 medsplit \
  --designs ffl_knee pfl_knee cefl_knee fedelnet \
  --aggs fedavg \
  --seeds 42
```

Add `--resume` to resume unfinished runs. Per-run queue logs are stored in `log/runs/`.

For standalone evaluation, use the resolved `config.yaml` saved in the run's results directory and its exact run name:
```bash
python scripts/test_mrnet.py --config <resolved-config> --run-name <run-name> --device cuda:0
python scripts/test_rijeka.py --config <resolved-config> --run-name <run-name> --device cuda:0
```

Replace angle-bracket placeholders with actual values. To summarize runs, point the summary script to the corresponding results directory:

```bash
python scripts/summarize.py --results-dir <results-dir> --expect-seeds 3
```

## Source layout

- `models/`: pretrained feature backbone: `AlexNet variants`, `ELNet`, and `fusion`
- `data/`: datasets, preprocessing, and partitioning
- `federation/`: client/server aggregation
- `training/`: local optimization and evaluation
- `scripts/`: experiment entry points and summaries
- `analysis/`: checkpoint and feature analysis

## Baseline adaptation and reimplemented

The ELNet implementation is adapted from [Maxwell Tsai's ELNet repository](https://github.com/mxtsai/ELNet). The source identifies the original license as GNU AGPL-3.0.


## 7. Generate final summary across seeds
```bash
nohup python -u scripts/summarize.py \
  --results-dir results \
  --expect-seeds 3 \
  --csv results/fedklora_summary.csv \
  > log/summary.log 2>&1 &
tail -f log/summary.log
```
The summary reports tune AUC, valid fusion/backbone AUC, Rijeka results, communication per round, cumulative communication, and best-round statistics.

## Data distrubtion

### C6 Label-stratified IID
/Project-Code/FedL/KneeMRI-FedLSplit/KneeMRI-FedSplit$ python Partition_info.py \
>         --dir /data/c00579118/Dataset-List/FedLKneePartition/1_1_legacy_iid_fp_c6/iid_acl42
1. Samples per client (unique exams; each has all planes)
client      train   tune  total
client_0      169     20    189
client_1      169     20    189
client_2      168     19    187
client_3      168     20    188
client_4      168     21    189
client_5      168     20    188
ALL          1010    120   1130

2. Label counts per client (train+tune), pos [train/tune] | neg
client                      abnormal                       acl                  meniscus
client_0           154 [138/16] | 35           31 [28/3] | 158           74 [66/8] | 115
client_1           149 [133/16] | 40           34 [30/4] | 155           76 [68/8] | 113
client_2           156 [140/16] | 31           33 [30/3] | 154           67 [60/7] | 120
client_3           151 [135/16] | 37           38 [34/4] | 150           65 [58/7] | 123
client_4           146 [130/16] | 43           35 [31/4] | 154           62 [56/6] | 127
client_5           157 [140/17] | 31           37 [33/4] | 151           53 [47/6] | 135
ALL                913 | 217                 208 | 922                 397 | 733        

Positive rate (train+tune)
client        abnormal         acl    meniscus
client_0        0.8148      0.1640      0.3915
client_1        0.7884      0.1799      0.4021
client_2        0.8342      0.1765      0.3583
client_3        0.8032      0.2021      0.3457
client_4        0.7725      0.1852      0.3280
client_5        0.8351      0.1968      0.2819

[OK] partition_summary.json matches label_distribution.json (same train/tune counts in every plane).
(torc_env) c00579118@liclambda1:~/Project-Code/FedL/KneeMRI-FedLSplit/KneeMRI-FedSplit$ 

### C4 Label-stratified IID
/Project-Code/FedL/KneeMRI-FedLSplit/KneeMRI-FedSplit$ python partition_info.py \
>     --dir /data/c00579118/Dataset-List/FedLKneePartition/1_1_strat_legacy_iidstrat_fp/iid_acl42
1. Samples per client (unique exams; each has all planes)
client      train   tune  total
client_0      253     31    284
client_1      253     29    282
client_2      252     30    282
client_3      252     30    282
ALL          1010    120   1130

2. Label counts per client (train+tune), pos [train/tune] | neg
client                      abnormal                       acl                  meniscus
client_0           229 [204/25] | 55           53 [47/6] | 231          98 [88/10] | 186
client_1           227 [204/23] | 55           52 [47/5] | 230          99 [89/10] | 183
client_2           229 [204/25] | 53           52 [46/6] | 230         101 [89/12] | 181
client_3           228 [204/24] | 54           51 [46/5] | 231          99 [89/10] | 183
ALL                913 | 217                 208 | 922                 397 | 733        

Positive rate (train+tune)
client        abnormal         acl    meniscus
client_0        0.8063      0.1866      0.3451
client_1        0.8050      0.1844      0.3511
client_2        0.8121      0.1844      0.3582
client_3        0.8085      0.1809      0.3511

IID check (chi-square, client x label; high p / small spread = more IID)
task          chi2  dof       p    rate spread (pp)
abnormal      0.05    3   0.997                 0.7
acl           0.03    3   0.998                 0.6
meniscus      0.11    3   0.991                 1.3

[OK] partition_summary.json matches label_distribution.json (same train/tune counts in every plane).

### C2 Label-stratified IID with plane heterogeneity

/Project-Code/FedL/KneeMRI-FedLSplit/KneeMRI-FedSplit$ python partition_info.py \
>     --dir /data/c00579118/Dataset-List/FedLKneePartition/1_2_c2_legacy_iid_ph/iid_acl42
1. Samples per client (unique exams; each has all planes)
client      train   tune  total
client_0      505     59    564
client_1      505     61    566
ALL          1010    120   1130

2. Label counts per client (train+tune), pos [train/tune] | neg
client                      abnormal                       acl                  meniscus
client_0          456 [408/48] | 108         104 [93/11] | 460        198 [177/21] | 366
client_1          457 [408/49] | 109         104 [93/11] | 462        199 [178/21] | 367
ALL                913 | 217                 208 | 922                 397 | 733        

Positive rate (train+tune)
client        abnormal         acl    meniscus
client_0        0.8085      0.1844      0.3511
client_1        0.8074      0.1837      0.3516

IID check (chi-square, client x label; high p / small spread = more IID)
task          chi2  dof       p    rate spread (pp)
abnormal      0.00    1   1.000                 0.1
acl           0.00    1   1.000                 0.1
meniscus      0.00    1   1.000                 0.1

[OK] partition_summary.json matches label_distribution.json (same train/tune counts in every plane).

### MedSplit
/Project-Code/FedL/KneeMRI-FedLSplit/KneeMRI-FedSplit$ python partition_info.py \
>     --dir /data/c00579118/Dataset-List/FedLKneePartition/5_med_split/iid_acl
1. Samples per client (unique exams; each has all planes)
client      train   tune  total
client_0     1010    120   1130
client_1      499     89    588
ALL          1509    209   1718

2. Label counts per client (train+tune), pos [train/tune] | neg
client                      abnormal                       acl                  meniscus
client_0          913 [816/97] | 217        208 [186/22] | 922        397 [355/42] | 733
client_1                 0 [0/0] | 0        151 [128/23] | 437               0 [0/0] | 0
ALL                913 | 217                 359 | 1359                397 | 733        

Positive rate (train+tune)
client        abnormal         acl    meniscus
client_0        0.8080      0.1841      0.3513
client_1        0.0000      0.2568      0.0000