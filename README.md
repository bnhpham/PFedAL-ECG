# PFedAL-ECG: Heartbeat Classification with Personalized Federated Active Learning

This repo is an unofficial reimplementation of the paper [PFedAL-ECG: A lightweight arrhythmia diagnostic system leveraging personalized federated active learning](https://www.sciencedirect.com/science/article/abs/pii/S1566253525009224) by He et al. (Information Fusion 127, 2026).

## Overview

Automatic arrhythmia detection from electrocardiogram (ECG) faces three practical obstacles:

1. Patient data is sensitive and should not be pooled on a central server.
2. Heartbeats and class distributions differ strongly between patients. A shape that is normal for one person can be unusual for another.
3. Expert annotation is expensive.

PFedAL-ECG addresses these with personalized federated active learning:

<img src="assets/system_architecture.jpg?" width="820" alt="System architecture: the server pre-trains a model and averages the convolutional layers of the clients, a medical professional labels the most uncertain heartbeats">

A server first pre-trains a global model on a public labeled dataset and classifies heartbeats as normal (N), supraventricular (S), ventricular (V) or fusion (F). It then sends the model to all clients' IoT devices, respectively training their own lightweight CNN locally. In each round, clients upload only the weights of their convolutional layers, which the server combines by weighted averaging. The batch normalization (BN) and fully connected (FC) layers stay on the client, which personalizes the model and reduces communication cost. Heartbeats a local model is most uncertain are labeled by an external medical staff. Active learning is incorporated to reduce that manual annotation cost and allow each client to quickly adapt to the local data distribution. According to the paper, a local model can run on resource-constrained edge devides such as a Raspberry Pi 4 with 1 GB of RAM. With 1.6 million parameters, the model has a size of 6.13 MB and requires 5.3 million floating-point operations (FLOPs) for a feed-forward pass of 1 single heartbeat.

## Key Features

- **Preprocessing**: Cuts ECG recordings into single heartbeats of 128 values and adds two RR-interval ratios (pre-RR and near-pre-RR) that describe the rhythm, resulting in a model input size of [1 x 3 x 128] ([preprocessing.py](src/pfedal-ecg/code/preprocessing.py)).
- **Model**: Lightweight CNN in PyTorch with 3 convolutional, 3 BN, 3 max pooling and 2 FN layers, about 1.6 million parameters ([model.py](src/pfedal-ecg/code/model.py)).
- **Clients**: One client per ECG recording. Each trains its own model and shares only the convolutional layers, about 1.9 % of the parameters ([client.py](src/pfedal-ecg/code/client.py)).
- **Server**: Pre-trains the model on public data and averages the convolutional layers of all clients in each of the 30 rounds ([server.py](src/pfedal-ecg/code/server.py)).
- **Active learning**: Each client asks for labels of the 10 heartbeats per round the model is most unsure about, up to 80 in total, using the Best-versus-Second-Best (BvSB) margin as a selection strategy ([active_learning.py](src/pfedal-ecg/code/active_learning.py)).
- **Modified softmax**: Protects what the model knows about minority classes that are missing from a client's local data distribution. It reduces the gradients used for weight updates associated with these missing classes during training ([losses.py](src/pfedal-ecg/code/losses.py)). Inference still uses the standard softmax.
- **Evaluation**: Each client is tested on the second half of its own recording, which is never used for training ([evaluation.py](src/pfedal-ecg/code/evaluation.py)). Accuracy, positive predictive/precision (Pp), sensitivity/recall (Se), F1, AUROC and AUPRC are reported and evaluation is done on three public PhysioNet databases (`mitdb`, `incartdb` and `svdb`). An additional notebook compares label budgets for active learning from 10 to 300 heartbeats per client ([03_budget_benchmark.ipynb](src/pfedal-ecg/notebooks/03_budget_benchmark.ipynb)).

## Data

| Database | Recordings | N | V | S | F |
|---|---|---|---|---|---|
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (`mitdb`) | 48, of which 43 are used | 87,616 (89.32%) | 6,960 (7.10%) | 2,719 (2.77%) | 800 (0.82%) |
| [St. Petersburg INCART Database](https://physionet.org/content/incartdb/1.0.0/) (`incartdb`) | 75 | 152,939 (87.38%) | 19,920 (11.38%) | 1,953 (1.12%) | 219 (0.13%) |
| [MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) (`svdb`) | 78 | 161,542 (87.98%) | 9,903 (5.39%) | 12,150 (6.62%) | 23 (0.01%) |

The class columns show the number of heartbeats after preprocessing and their share of the database. For `mitdb`, they cover the 43 recordings used within one database.

Each recording is one client. The method is evaluated in two ways:

- **Within one database**: Server and clients both use `mitdb`, but different patients. The server gets DS1, the clients get DS2.
  - DS1 (22 recordings): 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230
  - DS2 (21 recordings): 100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234
- **Cross-database**: The server is pre-trained on all 44 `mitdb` recordings without paced beats, and the clients come from `incartdb` or `svdb`. This shows how well the method works on data from other patients and recording devices.

Excluded from `mitdb`:

- **102, 104, 107 and 217**: These patients have a pacemaker. Paced beats are not natural heartbeats, so the paper excludes them too.
- **202**: This recording comes from the same patient as 201, which is in DS1. Keeping it in DS2 would put one patient on both sides. The paper keeps it. In the cross-database evaluation, it stays in the server data because no `mitdb` recording is a client there.

In `svdb`, class F is left out because it has only 23 beats. The 75 recordings of `incartdb` come from only 32 patients, so several clients can be the same person.

## Results

All results are for seed 1234567 and use the second half of each client's recording as test data (first half is used for active learning, so it is excluded from the test data). All values are in %. Macro F1 is the average F1 of all classes, so rare classes count as much as normal beats.

| Clients | Model | Accuracy | Macro F1 | Macro AUROC | Macro AUPRC |
|---|---|---|---|---|---|
| `mitdb` (DS2) | pre-trained | 92.54 | 60.43 | 94.15 | 66.27 |
| | **personalized** | **99.05** | **90.59** | **99.36** | **93.69** |
| | paper | 98.87 | 89.38 | – | – |
| `incartdb` | pre-trained | 95.29 | 60.89 | 95.02 | 66.74 |
| | **personalized** | **98.65** | **80.06** | **99.02** | **82.63** |
| | paper | 99.34 | 80.38 | – | – |
| `svdb` | pre-trained | 86.06 | 59.80 | 91.29 | 68.93 |
| | **personalized** | **97.43** | **91.47** | **99.07** | **95.38** |
| | paper | 97.18 | 89.28 | – | – |

Results per class before (pre-trained model) and after personalization:

| Clients | Class | Pp before | Se before | F1 before | Pp after | Se after | F1 after | F1 (paper) | Test beats |
|---|---|---|---|---|---|---|---|---|---|
| `mitdb` (DS2) | N | 96.31 | 95.48 | 95.89 | 99.44 | 99.66 | 99.55 | 99.52 | 20,982 |
| | S | 69.25 | 36.21 | 47.56 | 98.24 | 91.68 | 94.85 | 93.45 | 914 |
| | V | 92.69 | 93.80 | 93.24 | 97.27 | 98.12 | 97.69 | 95.99 | 1,596 |
| | F | 3.05 | 14.56 | 5.04 | 70.25 | 70.25 | 70.25 | 68.54 | 158 |
| `incartdb` | N | 98.79 | 96.82 | 97.79 | 99.71 | 98.88 | 99.29 | 99.69 | 76,522 |
| | S | 42.57 | 74.28 | 54.12 | 87.02 | 92.22 | 89.55 | 89.82 | 1,003 |
| | V | 83.79 | 86.26 | 85.01 | 92.92 | 98.14 | 95.46 | 98.01 | 9,832 |
| | F | 3.89 | 22.55 | 6.63 | 32.54 | 40.20 | 35.96 | 33.99 | 102 |
| `svdb` | N | 95.71 | 90.39 | 92.97 | 98.79 | 98.87 | 98.83 | 98.84 | 80,413 |
| | S | 57.60 | 24.77 | 34.64 | 83.29 | 84.67 | 83.98 | 82.69 | 6,152 |
| | V | 36.07 | 91.71 | 51.77 | 93.15 | 90.12 | 91.61 | 86.31 | 5,172 |

The macro F1 of the paper is calculated from its F1 values per class. The paper does not state how it splits the client data, so the numbers cannot be compared exactly. With another seed, the results can differ, most of all for the rare class F (e.g., seed 42 reaches a macro F1 of 82.69 on `mitdb`).

### Accuracy per client (`mitdb`)

<img src="assets/clients.png" width="820" alt="Test accuracy per client before and after personalization">

Personalization helps most where the pre-trained model fails, which is the case for patients 232 and 233:

| Patient | Test beats | N | S | V | F | Accuracy pre-trained | Accuracy personalized |
|---|---|---|---|---|---|---|---|
| 232 | 884 | 187 | 697 | 0 | 0 | about 52 | about 100 |
| 233 | 1,533 | 1,113 | 4 | 414 | 2 | about 58 | about 99 |
<!--| 213 | 1,619 | 1,352 | 13 | 107 | 147 | about 89 | about 95 |-->

- **Patient 232** (female, 76) has a rhythm compatible with sick sinus syndrome. 79% of the test beats are S beats, while S makes up only about 2% of the server data. These are 76% of all S beats in the test data, so the S result depends strongly on this one patient.
- **Patient 233** (male, 57) has many V beats of different shapes. They make up 27% of the test beats, but only about 7% of the server data. They often come as single extra beats between normal ones. Missed V beats explain only a small part of the low pre-trained accuracy: the model makes about 640 errors for this patient, but misses only 99 V beats across all clients. Most of the errors are therefore N beats assigned to another class.
<!--
- **Patient 213** has 147 of the 158 F beats in the test data (93%), so the F result depends almost entirely on this one patient. F makes up only 0.8% of the server data. Across all clients, the pre-trained model detects 23 of the 158 F beats (sensitivity 14.56%, precision 3.05%), the personalized models 111 (70.25% for both).-->

The beat counts follow from the [PhysioNet annotations](https://physionet.org/content/mitdb/1.0.0/), the patient details from the [record descriptions](https://archive.physionet.org/physiobank/database/html/mitdbdir/records.htm).

### Progress over the rounds (`mitdb`)

<img src="assets/rounds.png" width="600" alt="Average client accuracy per communication round">

The average client accuracy rises from about 93% to about 99% and hardly changes after round 14. Each client has used its 80 labels after round 8. The curve is only for information: no decision, such as when to stop, is based on it.

### Label budget (`mitdb`)

The complete method was run for different label budgets (the maximum number of labeled beats per client), with all other settings unchanged.

<img src="assets/budget.png" width="600" alt="Accuracy and macro metrics per label budget">

| Budget per client | Labeled beats (21 clients) | Accuracy | Macro F1 | F1 N | F1 S | F1 V | F1 F |
|---|---|---|---|---|---|---|---|
| 10 | 210 | 94.47 | 74.04 | 96.89 | 83.75 | 88.63 | 26.90 |
| 20 | 420 | 94.43 | 75.63 | 96.90 | 92.60 | 96.34 | 16.67 |
| 40 | 840 | 98.52 | 85.51 | 99.30 | 93.94 | 96.73 | 52.09 |
| 60 | 1,260 | 98.96 | 89.46 | 99.50 | 94.65 | 97.60 | 66.07 |
| **80** | **1,680** | **99.05** | **90.59** | **99.55** | **94.85** | **97.69** | **70.25** |
| 100 | 2,100 | 99.20 | 92.31 | 99.63 | 95.31 | 97.76 | 76.55 |
| 200 | 4,200 | 99.19 | 92.30 | 99.64 | 94.88 | 97.54 | 77.14 |
| 300 | 6,300 | 99.18 | 92.27 | 99.63 | 94.78 | 97.69 | 76.98 |

<!--
- **Up to 40 labels**: The largest step is from 20 to 40 labels, where accuracy rises by about 4 and macro F1 by about 10 percentage points.
- **From 40 to 100 labels**: Accuracy gains less than 1 point, while macro F1 still rises from 85.51 to 92.31. Most of this comes from the rare class F.
- **Above 100 labels**: There is no further gain, although 300 labels mean three times the annotation effort of 100.
- **Class F** needs the most labels. Its sensitivity stays between 67% and 73% for all budgets, but its precision (Pp) rises from 16.50% to 89.17%: with more labels, fewer other beats are wrongly classified as F.

This is one run per budget with one seed, so small differences can be chance, especially for class F with its 158 test beats. Clients ask for 10 labels per round, so large budgets are used up later (200 after round 20, 300 only after the last round) and their last labels are used for less training.-->

## Differences from the paper

The paper leaves some details open. All of them can be changed in the settings.

| Topic | Paper | This project |
|---|---|---|
| split of the client data | not stated | first half pool, second half test, no overlap |
| patient 202 | included | excluded by default |
| `alpha` of the improved Softmax | between 0 and 1 | 0.5, only during training |
| labels per round | only the limit of 80 | 10 per round, so 80 after 8 rounds |
| epochs of the pre-training | not stated | early stopping on four DS1 patients |
| learning rate decay | "after each iteration" | after each epoch (after each batch, it would be almost 0 after one epoch) |
| momentum | not stated | 0.9 |
| dropout | shown in a figure, no value | 0.5 |
| normalization | not stated | every beat on its own (mean 0, standard deviation 1) |
| first beats of a recording | not stated | the first beats are skipped (no rhythm history yet) |
| weights of the average | "amount of data" of a client | number of pool beats |
| AUROC, AUPRC, macro F1 | not reported | reported |

Because of these differences, the results cannot be compared exactly with the paper.
