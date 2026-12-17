<style>
  body {
    background-color: #0d1117;
    color: #c9d1d9;
  }
  a {
    color: #58a6ff;
  }
  pre, code {
    background-color: #161b22 !important;
    color: #c9d1d9 !important;
    border-color: #30363d !important;
  }
</style>


# ECG Arrhythmia Classification with Deep Learning

A PyTorch-based deep-learning project for five-class ECG heartbeat classification using the MIT-BIH Arrhythmia Database. The project investigates 1D Residual CNN architectures, RR-interval features, systematic hyperparameter optimization, and cross-dataset generalisation to the St Petersburg INCART database.

## 1. Project Objectives

The project has two primary objectives:

1. **Classification performance:** Develop a 1D CNN capable of distinguishing the five AAMI heartbeat classes, with particular attention to minority-class recognition.
2. **Cross-dataset generalisation:** Evaluate how well the trained model generalises to independent ECG recordings from different patients and acquisition conditions.

Additional objectives include:
- Develop a reproducible deep-learning pipeline.
- Systematically investigate CNN architectures and hyperparameters.
- Evaluate the contribution of RR-interval information.
- Benchmark classification performance and computational efficiency.
- Analyse model errors and limitations.

## 2. Datasets

### MIT-BIH Arrhythmia Database

The primary dataset is the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/).

- 48 half-hour recordings from 47 subjects.
- Two ECG channels per recording.
- Sampling frequency: 360 Hz.
- Expert beat annotations provided in `.atr` files.
- MLII selected wherever available.
- Records 102 and 104 excluded because they do not contain MLII.
- Records 201 and 202 kept in the same subject-level split (because they came from the same patient).

<div style="text-align: center;">
    <img src="images/psd_inspect.png" alt="Image Title" style="width:625px; height:auto;"/>
    <figcaption>Inspection of signals' PSD</figcaption>
</div>

### St Petersburg INCART 12-lead Arrhythmia Database

The [INCART database](https://physionet.org/content/incartdb/1.0.0/) is used for independent external evaluation.

- 75 annotated recordings from 32 patients.
- 12 standard ECG leads.
- Sampling frequency: 257 Hz.
- Lead II selected for external evaluation.
- Signals resampled to 360 Hz.
- Processed signals, labels, and RR features stored in `data/incart/processed/ecg_external.npz`.
- Aligned annotation metadata stored in `metadata_external.csv`.

<figure style="display: grid; text-align: center">
  <img src="images\orig_sig.png" alt="Image 1" style="width: 100%;">
  <img src="images\resampled_sig.png" alt="Image 2" style="width: 100%;">

  <figcaption>Original and resampled signal</figcaption>
</figure>

The external dataset is kept separate from model development and hyperparameter selection.



## 3. Data Preparation

### MIT-BIH preprocessing

Heartbeat-centred ECG segments are extracted around annotated R-peaks.

| Parameter | Value |
|---|---:|
| Sampling frequency | 360 Hz |
| Pre-R-peak window | 90 samples (250 ms) |
| Post-R-peak window | 162 samples (450 ms) |
| Total window length | 252 samples (700 ms) |
| ECG lead | MLII |
| Filtering | No additional filtering |

Annotations are mapped to the five AAMI heartbeat classes:

- N: Normal and bundle branch block beats.
- S: Supraventricular ectopic beats (out-of-place beats originating from parts above the ventricles, e.g. atria).
- V: Ventricular ectopic beats (out-of-place beats originating from ventricles).
- F: Fusion beats (fusion of any of the above).
- Q: Unknown or unclassifiable beats.

Boundary segments extending beyond recording limits are discarded.

<figure style="display: grid; text-align: center">
  <img src="images\pre_classification.png" alt="Image 1" style="width: 100%;">

  <figcaption>Original and resampled signal</figcaption>
</figure>

### Data splitting

The MIT-BIH dataset is divided into training, validation, and test sets using subject-independent splitting.

- Training, validation, and test subjects are mutually exclusive.
- Recordings 201 and 202 belong to the same subject and remain together.
- Validation data is used for model selection and optimization.
- The held-out test set is reserved for final evaluation.

Processed arrays and split metadata are saved in `data/mitdb/processed/`.

### RR-interval features

Three additional features are extracted:

1. Previous RR interval (ms).
2. Next RR interval (ms).
3. Relative RR interval: previous RR divided by the mean of previous and next RR intervals.

RR features are standardized using statistics calculated from the MIT-BIH training set. The same statistics are retained for subsequent validation, test, and external evaluation.

Invalid and unusually long RR intervals are handled through the established RR preprocessing pipeline.

## 4. Model Architecture

The project uses custom 1D Residual CNNs implemented in PyTorch, implemented similarly to the figure under.

<div style="text-align: center;">
    <img src="images/ResBlock.png" alt="Image Title" style="width:250px; height:auto;"/>
    <figcaption>Residual Block configuration</figcaption>
</div>

Two architectures were developed:

**Morphology-only ResNet**
- Processes fixed-length ECG waveform segments.
- Input shape: `(batch_size, 1, 252)`.
- Uses residual convolutional blocks, normalization, ReLU activations, and global average pooling.
- Produces five class logits.

**RR-enhanced ResNet**
- Uses the same waveform CNN backbone.
- Processes three RR-derived features through a separate fully connected branch.
- Concatenates waveform and RR representations before classification.
- Investigates whether temporal information improves recognition of heartbeat classes.

<figure style="text-align: center;">
  <img src="images\RR_net_diagram.svg" alt="Image 1" style="width: 50%;">

  <figcaption>RR-enhanced ResNet architecture and data flow</figcaption>
</figure>

Both architectures use `CrossEntropyLoss`, the Adam optimizer, and maximum channel-count capped at 256 (so training doesn't go on for too long). For simplicity in optimization sweeping sake and because RR-enhanced ResNet's initial training did better, optimizations and modifications in the next stage will be applied to RR-enhanced network.

<figure style="display: grid; text-align: center">
  <img src="images\raw_baseline.png" alt="Image 1" style="width: 100%;">
  <img src="images\RR_enhanced_baseline.png" alt="Image 2" style="width: 100%;">

  <figcaption>Morphology-only and RR-enhanced ResNets initial training</figcaption>
</figure>

<div style="text-align: center;">

    HOX!! Best baseline (and later on optimized) models were chosen based on their macro F1 score because choosing purely based on loss or accuracy may not be the best for generalization (maybe, this is just me purely guessing)
</div>

## 5. Model Optimization

Controlled experiments were conducted to investigate the effects of architecture and training configurations.

The investigated areas included:

- Residual network depth.
- Normalization methods: BatchNorm, GroupNorm, and LayerNorm.
- Dropout.
- Learning rate.
- Weight decay.
- Batch size.
- Class-weighted loss.
- Class-aware sampling.
- Alternative loss functions.
- RR-enhanced classification.

Experiments were evaluated primarily using validation macro-F1, alongside validation loss, accuracy, parameter count, and training time.

<figure style="display: grid; text-align: center">
  <img src="images\final1.png" alt="Image 1" style="width: 100%;">
  <img src="images\final2.png" alt="Image 2" style="width: 100%;">
  <img src="images\final3.png" alt="Image 3" style="width: 100%;">
  <img src="images\final4.png" alt="Image 4" style="width: 100%;">
  <figcaption>Training the RR-enhanced networks with final optimized parameters</figcaption>
</figure>

### Selected model configuration

The best-performing configuration from the optimization experiments was:

| Hyperparameter | Selected value |
|---|---:|
| Architecture | RR-enhanced ResNet |
| Residual blocks | 16 |
| Base channels | 32 |
| Channel progression | 32, 64, 96, ... |
| Normalization | BatchNorm |
| Dropout | 0.2 |
| Stride | 2 |
| Batch size | 128 |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Maximum epochs | 20 |
| Random seed | 42 |

The selected optimization experiment achieved:

- Best epoch: 15.
- Validation accuracy: 0.8219.
- Validation macro-F1: 0.4708.
- Validation loss: 0.9491.
- Trainable parameters: 5,005,861.

These metrics describe the optimization experiment, not the held-out test performance.

### Final model retraining

After selecting the configuration, the RR-enhanced ResNet was retrained from scratch using the selected hyperparameters.

The final training workflow includes:

- Model initialization with the selected configuration.
- Training and validation over up to 20 epochs.
- Best-checkpoint selection using validation macro-F1.
- Training and validation loss visualization.
- Evaluation on the held-out MIT-BIH test set.
- Saving the selected model checkpoint and training history.

The final checkpoint is saved as:

`checkpoints/final_rr_resnet.pth`

Training history is saved as:

`results/final_training_history.csv`

The final retraining run is distinct from the original optimization experiment. Its best epoch and validation metrics are recorded separately.

## 6. Evaluation

### Classification performance

The following metrics are used:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrix.

Macro-F1 and per-class recall are particularly important because of the substantial class imbalance.

### Generalisation

Evaluation includes:

- Patient-independent MIT-BIH test performance.
- External INCART cross-dataset performance.
- Per-class performance differences between datasets.
- Robustness to differences in sampling frequency, ECG lead, amplitude scaling, and recording conditions.

### Training behaviour

- Training and validation loss curves.
- Validation macro-F1 across epochs.
- Convergence behaviour.
- Overfitting analysis.

### Computational benchmarking

- Number of trainable parameters.
- Training time.
- Inference latency.
- Model checkpoint size.

The external dataset and held-out MIT-BIH test set are not used for hyperparameter optimization.

## 7. Repository Structure

```text
ecg-deep-learning/
├── notebooks/
│   ├── 01_data_exploration_preprocessing.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_cnn_optimisation.ipynb
│   └── 04_model_benchmarking.ipynb
├── src/
│   └── recover.py (because google collab likes to disconnect my runtime before i get to save everything!)
├── data/
│   ├── mitdb/
│   │   └── processed/
│   │       └── ecg_dataset.npz
│   └── incart/
│       └── processed/
│           ├── ecg_external.npz
│           └── metadata_external.csv
├── checkpoints/
│   └── baseline_best.pth
│   └── rr_enhanced_best.pth
│   └── final_rr_resnet.pth
├── results/
│   └── final_training_history.csv
├── README.md
├── requirements.txt
└── .gitignore
```


## 8. Completed Work

### Data preparation

- [x] MIT-BIH dataset downloaded and explored.
- [x] ECG channel selection implemented.
- [x] Records without MLII excluded.
- [x] AAMI annotation mapping implemented.
- [x] Heartbeat-centred ECG extraction implemented.
- [x] Fixed 252-sample windows generated.
- [x] Boundary filtering implemented.
- [x] Subject-independent data splitting completed.
- [x] Patient independence verified.
- [x] RR-interval features extracted and processed.
- [x] Processed MIT-BIH dataset saved.
- [x] INCART Lead II extracted and resampled.
- [x] INCART RR features extracted.
- [x] Processed INCART dataset saved.

### Deep learning and optimization

- [x] PyTorch Dataset and DataLoaders implemented.
- [x] Initial 1D ResNet implemented and trained.
- [x] RR-enhanced ResNet implemented and trained.
- [x] Training and validation metrics recorded.
- [x] Normalization experiments completed.
- [x] Architecture-depth experiments completed.
- [x] Dropout experiments completed.
- [x] Learning-rate experiments completed.
- [x] Weight-decay experiments completed.
- [x] Batch-size experiments completed.
- [x] Class-imbalance experiments conducted.
- [x] Alternative loss-function experiments conducted.
- [x] Best configuration selected using validation macro-F1.
- [x] Final RR-enhanced ResNet retrained from scratch.
- [x] Final checkpoint saved.
- [x] Training and validation loss visualization implemented.
- [x] Final training history saved.

## 9. Remaining Work

- [ ] Independently verify the AAMI annotation mapping.
- [ ] Finalize and document the waveform normalization strategy.
- [ ] Complete the final consolidated notebook.
- [ ] Evaluate the final model on the held-out MIT-BIH test set.
- [ ] Perform external INCART cross-dataset evaluation.
- [ ] Verify external annotation and class compatibility.
- [ ] Compare MIT-BIH and INCART per-class performance.
- [ ] Benchmark inference latency and computational efficiency.
- [ ] Perform confusion-matrix and error analysis.
- [ ] Document limitations, generalisation challenges, and final conclusions.

## 10. Outstanding Considerations

- **Class imbalance:** S and F recognition remain challenging. Previous class-weighted loss and sampling approaches did not produce meaningful improvements.
- **Validation performance:** The selected experiment achieved a validation macro-F1 of 0.4708. This indicates that minority-class recognition remains an important limitation.
- **Subject-independent splitting:** The existing split is unstratified. Class-wise results should be interpreted with the corresponding sample counts.
- **RR features:** Their contribution to classification and generalisation must be assessed through controlled comparisons.
- **External generalisation:** INCART differs from MIT-BIH in sampling frequency, lead configuration, patients, and acquisition conditions.
- **Reproducibility:** Preserve the selected configuration, random seed, training history, preprocessing statistics, and model checkpoint.
- **Evaluation integrity:** Do not use held-out test data for hyperparameter selection or model development.

## 11. Technologies

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- WFDB
- Scikit-learn
- PyTorch
- Jupyter Notebook
