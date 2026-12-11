# CEFL-Knee: Federated Knee MRI Diagnosis (Reproducibility)

## 1. Directory Structure

- **`Environment/`** contains the Python packages and dependencies used in our experimental environment.
- **`CEFL-Knee/`** contains the experimental source code, all baseline implementations, and configurations
- **Note:** we use offline client partitions for all four federated settings (C4, C6, C2, and MedSplit).

## 2. Environment Setup

1. Install the required Python packages using the provided environment specifications.
2. Activate the configured Python environment before running experiments.

## 3. Dataset Preparation and Federated Partitioning

- The Rijeka dataset is converted into an MRNet-compatible format to maintain a consistent data-loading pipeline.
- Client partitions are generated offline for each federated setting and seed (42, 43, and 44) for consistency.
- The same predefined client partitions are reused across all compared methods to ensure consistent training samples and data distributions for fair comparison.
- Configure the dataset and client-partition paths for the corresponding federated setting before execution.

## 4. Reproducing Experimental Results

1. Select the federated setting (C4, C6, C2, or MedSplit).
2. Set the corresponding predefined client-partition paths.
3. Ensure that the partition seed, experiment configuration seed, and execution seed match.
4. Run the selected method using its corresponding configuration and execution command.
`For example, experiments using client partitions generated with seed `42` must also use seed `42` in the configuration and execution command. Repeat this procedure for seeds `43` and `44` to reproduce the reported results.`

### Run command

- For detailed run command, experimental data distribution across settings please see `README.md` file inside the project `CEFL-Knee`

#### Experimental Configurations

The project supports `five model designs` and `five experimental configurations`, including centralized training and `four federated settings`.

**Model designs**

| Method | `--design` | Trainable backbone parameters |
|---|---|---|
| FFL-Knee | `ffl_knee` | AlexNet Conv1–5 |
| PFL-Knee | `pfl_knee` | AlexNet Conv3–5 |
| CEFL-Knee | `cefl_knee` | LoRA on AlexNet Conv2–5 |
| PFL-KLoRA | `pfl_klora` | LoRA on AlexNet Conv3–5 |
| FedELNet | `fedelnet` | All ELNet layers |

**Experimental settings**

| Setting | `--split` | Configuration file |
|---|---|---|
| Centralized | `central` | `config/config_central.yaml` |
| C4: Four clients | `multilabel_c4` | `config/config_multilabel_c4.yaml` |
| C6: Six clients | `multilabel_c6fp` | `config/config_multilabel_c6fp.yaml` |
| C2: Heterogeneous planes | `multilabel_c2` | `config/config_multilabel_c2.yaml` |
| MedSplit: MRNet–Rijeka | `medsplit` | `config/config_medsplit.yaml` |

For federated experiments, select the desired design and split using `--design` and `--split`, respectively. Ensure that the seed matches the predefined client partitions and experiment configuration. The reported experiments use seeds `42`, `43`, and `44`.

## Run all `five designs` with `FedAvg` for `MedSplit` settings

```bash
nohup python -u scripts/run_all.py \
  --gpus 0 1 2 3 \
  --splits medsplit \
  --designs ffl_knee pfl_knee cefl_knee pfl_klora fedelnet \
  --aggs fedavg \
  --seeds 42 \
  > log/c4_all_designs_fedavg.log 2>&1 &
tail -f log/c4_all_designs_fedavg.log