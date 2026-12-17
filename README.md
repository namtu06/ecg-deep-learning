


# [ECG Arrhythmia Classification with Deep Learning](https://github.com/namtu06/ecg-deep-learning)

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

### 6.1 Evaluation protocol

The final model was evaluated on two datasets:

1. **MIT-BIH held-out test set:** Patient-independent evaluation on subjects excluded from training and validation.
2. **INCART external dataset:** Independent cross-dataset evaluation using the model trained exclusively on MIT-BIH, without fine-tuning or retraining.

The same trained checkpoint, class encoding, and MIT-BIH training-set RR normalization statistics were used for both evaluations.

The following metrics were calculated:

- Accuracy.
- Macro precision, recall, and F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrices.
- Classification loss.

### 6.2 Final model configuration

| Hyperparameter | Value |
|---|---:|
| Architecture | RR-enhanced ResNet |
| Residual blocks | 16 |
| Maximum channels | 256 |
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
| Trainable parameters | 5,005,861 |

### 6.3 MIT-BIH held-out test results

The final retrained model achieved the following results on the 31,734-sample held-out test set:

| Metric | Result |
|---|---:|
| Test loss | 1.1022 |
| Accuracy | 0.8273 |
| Macro precision | 0.3727 |
| Macro recall | 0.3690 |
| Macro F1-score | 0.3305 |

**Per-class performance:**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| N | 0.8773 | 0.9427 | 0.9088 | 25,991 |
| S | 0.3562 | 0.0173 | 0.0329 | 1,506 |
| V | 0.6280 | 0.8080 | 0.7067 | 2,135 |
| F | 0.0020 | 0.0769 | 0.0039 | 26 |
| Q | 0.0000 | 0.0000 | 0.0000 | 2,076 |

The model performs well on normal (N) and ventricular (V) beats but struggles to identify supraventricular (S), fusion (F), and unknown (Q) beats. Its predictions are strongly biased toward the majority N class.

The final test metrics were independently recalculated from the saved checkpoint and matched the metrics recorded during final retraining.

<figure style="text-align: center;">
  <img src="results\figures\mitbih_confusion_matrix.png" alt="Image 1" style="width: 100%;">

  <figcaption>MIT-BIH Confusion Matrix</figcaption>
</figure>

### 6.4 INCART external evaluation

The final MIT-BIH-trained model was evaluated directly on 56,745 heartbeat segments from the INCART database.

| Metric | Result |
|---|---:|
| External test loss | 0.2834 |
| Accuracy | 0.9174 |
| Macro precision | 0.3912 |
| Macro recall | 0.3600 |
| Macro F1-score | 0.3543 |

**Per-class performance:**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| N | 0.9601 | 0.9748 | 0.9674 | 49,705 |
| S | 0.0667 | 0.2162 | 0.1019 | 643 |
| V | 0.9202 | 0.5468 | 0.6860 | 6,330 |
| F | 0.0092 | 0.0625 | 0.0160 | 64 |
| Q | 0.0000 | 0.0000 | 0.0000 | 3 |

The model achieved higher accuracy and macro-F1 on INCART than on the MIT-BIH test set. N and S classification improved, while V performance decreased slightly. Q-class performance cannot be meaningfully assessed from only three external examples.

<figure style="text-align: center;">
  <img src="results\figures\incart_confusion_matrix.png" alt="Image 1" style="width: 100%;">

  <figcaption>INCART Confusion Matrix</figcaption>
</figure>


### 6.5 Cross-dataset comparison

| Metric | MIT-BIH | INCART |
|---|---:|---:|
| Number of beats | 31,734 | 56,745 |
| Accuracy | 0.8273 | 0.9174 |
| Macro precision | 0.3727 | 0.3912 |
| Macro recall | 0.3690 | 0.3600 |
| Macro F1-score | 0.3305 | 0.3543 |
| Test loss | 1.1022 | 0.2834 |

INCART achieved a 9.01 percentage-point increase in accuracy and a 0.0238 increase in macro-F1 compared with the MIT-BIH test set.

These results demonstrate that the model can produce strong aggregate performance on an independently collected dataset. However, the different class distributions must be considered when interpreting the comparison. Both datasets remain challenging for minority-class recognition.




### 6.6 Computational Benchmarking

The final RR-enhanced 1D ResNet contains **5,005,861 trainable parameters**, with a checkpoint size of **19.27 MB**. CPU inference benchmarking on the 31,734-beat MIT-BIH test set took an average of **31.10 seconds**, corresponding to approximately **0.98 ms per beat** and a throughput of **1,020.5 beats per second**. These results indicate that the model has a relatively compact architecture and efficient inference performance on CPU, suggesting potential suitability for real-time ECG classification applications.

### 6.7 Prediction Distribution Analysis

Comparison of the true and predicted class distributions revealed substantial differences in the model's classification behaviour.

<figure style="text-align: center;">
  <img src="results\figures\prediction_distribution.png" alt="Image 1" style="width: 100%;">

  <figcaption>Final model's prediction distribution</figcaption>
</figure>

On MIT-BIH, the model overpredicted the N class (88.00% versus 81.90% of actual beats) and severely underpredicted S (0.23% versus 4.75%). It also overpredicted F despite this class representing only 0.08% of the test set. Notably, the model never predicted Q, which accounted for 6.54% of the test samples.

On INCART, the predicted N distribution (88.93%) was close to the actual proportion (87.59%). S was overpredicted (3.67% versus 1.13%), while V was underpredicted (6.63% versus 11.16%). Q was again never predicted.

These findings demonstrate that overall accuracy conceals substantial class-specific weaknesses. The model's prediction behaviour also differs between datasets, particularly for S and V, highlighting the challenges of minority-class recognition and cross-dataset generalisation.

### 6.8 Error Analysis

Detailed error analysis revealed substantial class-specific weaknesses and dataset-dependent misclassification patterns.

On MIT-BIH, the most frequent errors were Q beats classified as N (2,075 cases), S beats classified as N (984 cases), and N beats incorrectly classified as F (907 cases). The model achieved high N recall (94.27%) and reasonable V recall (80.80%), but performed poorly on S (1.73%), F (7.69%), and Q (0%).

On INCART, the dominant errors involved V beats classified as N (1,689 cases) or S (1,113 cases). N beats were also incorrectly classified as S in 828 cases. Although S recall improved from 1.73% on MIT-BIH to 21.62% on INCART, this was accompanied by a substantial number of false-positive S predictions. V recall decreased from 80.80% to 54.68%.

The model consistently struggled with F and Q classification. These results highlight the challenges of severe class imbalance, inter-dataset differences, and distinguishing morphologically similar heartbeat categories. In particular, the poor minority-class performance demonstrates why accuracy alone is insufficient for evaluating this classification task.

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
│   ├── final_training_history.csv
│   ├── computational_benchmark.csv
│   ├── prediction_distribution.csv
│   ├── classwise_error_analysis.csv
│   └── top_class_confusions.csv
├── figures/
│   └── evaluation plots and confusion matrices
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

### Final evaluation and benchmarking

- [x] Final model reconstructed from saved checkpoint.
- [x] Checkpoint weights loaded and architecture verified.
- [x] MIT-BIH held-out test evaluation completed.
- [x] MIT-BIH accuracy and macro-averaged metrics calculated.
- [x] MIT-BIH per-class classification report generated.
- [x] MIT-BIH confusion matrix generated and analysed.
- [x] MIT-BIH results verified against saved checkpoint metrics.
- [x] INCART external dataset loaded and prepared.
- [x] MIT-BIH RR normalization statistics reused for INCART.
- [x] INCART external evaluation completed without fine-tuning.
- [x] INCART per-class classification report generated.
- [x] INCART confusion matrix generated and analysed.
- [x] MIT-BIH and INCART aggregate and per-class results compared.
- [x] True-versus-predicted class distributions analysed.
- [x] Class-wise false positives, false negatives, and false-negative rates calculated.
- [x] Most frequent class-confusion pairs identified for both datasets.
- [x] CPU inference latency and throughput benchmarked.
- [x] Model parameter count and checkpoint size recorded.
- [x] Computational benchmark and error-analysis results saved.
- [x] Limitations and evaluation findings documented in the README.

## 9. Outstanding Considerations

- **Class imbalance:** The model performs substantially better on N and V than on S, F, and Q. Previous class-weighted loss, sampling, and alternative loss-function experiments did not meaningfully improve validation macro-F1.
- **Prediction bias and false positives:** On MIT-BIH, the model predicts N for 88.00% of beats despite an actual proportion of 81.90%, predicts S for only 0.23% of beats, and never predicts Q. It also produces 987 F predictions, of which only two are correct. On INCART, N predictions are closer to the true distribution, but V is underpredicted and S is overpredicted.
- **Dataset-dependent errors:** The dominant MIT-BIH errors include Q→N (2,075 beats) and S→N (984 beats). On INCART, the largest error groups are V→N (1,689 beats) and V→S (1,113 beats). This indicates that class-specific behaviour changes between datasets.
- **Validation performance:** The selected optimization experiment achieved a validation macro-F1 of 0.4708, while the final retraining run achieved 0.3998. Results from the optimization experiment and final retraining must remain distinct.
- **Subject-independent splitting:** The existing MIT-BIH split is unstratified. Class-wise results should be interpreted alongside their support counts.
- **Rare classes:** The MIT-BIH test set contains only 26 F beats, while INCART contains only 64 F beats and three Q beats. Performance estimates for these classes are therefore particularly uncertain.
- **External class distribution:** INCART has a different class distribution from MIT-BIH, with 87.59% N beats. This affects the interpretation of aggregate accuracy and macro-averaged metrics.
- **Cross-dataset generalisation:** INCART achieved higher aggregate accuracy and macro-F1 than the MIT-BIH test set, but performance varied across classes. The model's ability to generalize should not be inferred from accuracy alone.
- **RR features:** The final model uses three RR-derived features normalized using MIT-BIH training statistics. The same statistics are retained for external evaluation.
- **Reproducibility:** Preserve the selected configuration, random seed, training history, preprocessing statistics, and model checkpoint.
- **Evaluation integrity:** Neither the held-out MIT-BIH test set nor INCART is used for hyperparameter selection or model development.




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
