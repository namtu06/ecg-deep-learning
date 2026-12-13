# ECG Arrhythmia Classification — Project Status

## 1. Project objectives

Develop and systematically evaluate a 1D Convolutional Neural Network (CNN) for five-class ECG heartbeat classification using the MIT-BIH Arrhythmia Database and AAMI heartbeat categories.

The project has two primary objectives:

1. **High classification performance:** Develop a CNN capable of accurately distinguishing the five AAMI heartbeat classes, with particular attention to minority-class performance.
2. **Cross-dataset generalisation:** Investigate how well the trained model generalises to independent ECG datasets with different patients, recording conditions, and potentially different acquisition systems.

Additional objectives:

- Develop a reliable, reproducible deep-learning training and evaluation pipeline.
- Investigate CNN architecture choices, hyperparameters, and training strategies.
- Evaluate the effects of normalization and preprocessing on classification and generalisation.
- Benchmark classification performance and computational efficiency.
- Conduct controlled experiments to understand the factors affecting model performance.

The project prioritises systematic CNN development and evaluation rather than comparison against traditional machine-learning classifiers.

## 2. Dataset

### Primary dataset

- MIT-BIH Arrhythmia Database.
- 48 half-hour recordings from 47 subjects.
- Two ECG channels per recording.
- Sampling frequency: 360 Hz.
- Expert beat annotations provided in `.atr` files.
- Recording 201 and recording 202 belong to the same subject and must remain in the same data split.
- MLII is the selected ECG lead wherever available.
- Recordings 102 and 104 are excluded because they do not contain MLII.

Official dataset: [https://physionet.org/content/mitdb/1.0.0/](https://physionet.org/content/mitdb/1.0.0/)

### External dataset

The **St Petersburg INCART 12-lead Arrhythmia Database** will be used as an independent external dataset to investigate cross-dataset generalisation.

- 75 annotated ECG recordings from 32 patients.
- Approximately 30 minutes per recording.
- 12 standard ECG leads.
- Sampling frequency: 257 Hz.
- More than 175,000 beat annotations.
- Expert beat annotations provided in `.atr` files.
- Processed signals and labels are saved under `data/incart/processed/` as `ecg_external.npz` (limited to 50 MB), with aligned annotations in `metadata_external.csv`.

Official dataset: [https://physionet.org/content/incartdb/1.0.0/](https://physionet.org/content/incartdb/1.0.0/)

### External dataset considerations

Dataset selection and preparation should consider:

- Availability of expert beat annotations.
- Compatibility with the AAMI heartbeat classification task.
- ECG lead compatibility.
- Sampling frequency and signal characteristics.
- Differences in recording devices and acquisition conditions.

External evaluation should use a consistent label-mapping protocol. Any necessary resampling, preprocessing, or normalization must be documented.

The external test dataset must remain separate from model development and hyperparameter selection.

## 3. Methodology

### 3.1 Data preparation

- Use fixed-length, heartbeat-centred ECG segments aligned around annotated R-peaks.
- Use one consistent ECG lead (MLII) wherever available.
- Map annotation symbols to the five AAMI heartbeat classes: N, S, V, F, and Q.
- Independently verify the annotation-symbol mapping against a reputable reference.
- Create training, validation, and test splits at the subject level.
- Keep recordings from the same subject in the same split.
- Preserve recording and subject metadata for traceability and error analysis.
- Fit dataset-level preprocessing statistics using training data only.
- Investigate normalization and filtering without introducing information leakage.

Current extraction configuration:

- Sampling frequency: 360 Hz.
- Window length: 252 samples (0.7 seconds).
- 90 samples before the annotated R-peak.
- 162 samples after the annotated R-peak.
- Boundary windows extending beyond recording limits are discarded.
- Raw ECG is currently used without additional filtering.

### 3.2 Deep-learning architecture

- Primary model family: 1D CNN operating on raw ECG waveforms.
- Framework: PyTorch.
- Initial architecture: custom 1D ResNet.
- Input shape: `(batch_size, 1, 252)`.
- Output: five logits corresponding to N, S, V, F, and Q.
- Loss function: `CrossEntropyLoss`.
- Initial optimizer: Adam.
- Use custom PyTorch `Dataset` and `DataLoader` implementations.

Current baseline architecture:

- Three residual blocks.
- Channel progression: 32, 64, and 96.
- Convolutional layers with Batch Normalization and ReLU.
- Downsampling in subsequent residual stages.
- Global average pooling.
- Final fully connected layer producing five class logits.

The initial architecture will serve as the baseline for subsequent controlled experiments.

### 3.3 Classification and temporal information

The primary input is the fixed-length ECG waveform surrounding each annotated heartbeat.

An additional experiment will investigate whether beat-to-beat timing information improves classification.

Potential additional features:

- Previous RR interval.
- Current RR interval.
- Relative RR interval compared with neighbouring beats.

This is particularly relevant to distinguishing premature supraventricular beats (Class S) from normal beats (Class N).

The morphology-only CNN will serve as the reference model for evaluating the contribution of temporal features.

### 3.4 Optimization experiments

The project will investigate:

**Architecture**

- Convolutional depth.
- Number of filters.
- Kernel sizes.
- Residual block configurations.

**Normalization**

- Batch Normalization.
- Group Normalization.
- Layer Normalization.

**Training strategies**

- Learning rate and scheduling.
- Batch size.
- Weight decay.
- Dropout.
- Early stopping.
- Class-weighted loss and other approaches to class imbalance.

**Input and preprocessing**

- Signal normalization.
- Filtering strategies.
- RR-interval features.
- Compatibility and preprocessing differences between datasets.

Experiments should change a limited number of variables at a time. Record configurations, random seeds, metrics, and runtimes to ensure reproducibility.

### 3.5 Cross-dataset generalisation

Cross-dataset evaluation is a primary project objective.

The evaluation will investigate:

- Performance on unseen patients within MIT-BIH.
- Performance on an independent external ECG dataset.
- Changes in per-class performance across datasets.
- Effects of differences in sampling frequency, ECG leads, amplitude scaling, and recording conditions.
- Whether normalization strategies improve robustness to domain shifts.

The external test dataset must not be used for hyperparameter tuning or model selection.

Any domain adaptation or dataset-specific calibration must be treated as a separate experiment with an appropriate validation protocol.

## 4. Evaluation

### Classification performance

- Accuracy.
- Macro precision, recall, and F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrix.

Macro F1 and per-class recall are particularly important because of the substantial class imbalance.

### Generalisation

- Patient-independent MIT-BIH test performance.
- External dataset performance.
- Per-class performance degradation between datasets.
- Robustness to differences in recording conditions.

### Training behaviour

- Training and validation loss curves.
- Convergence behaviour.
- Overfitting analysis.

### Computational benchmarking

- Training time.
- Inference latency.
- Number of trainable parameters.
- Model checkpoint size.

Use validation results for model selection and optimisation. Keep the held-out MIT-BIH test set and external test dataset untouched until final evaluation.

## 5. Notebook structure

1. `01_data_exploration_preprocessing.ipynb`

   - Explore recordings, channels, annotations, and class distributions.
   - Verify AAMI annotation mapping.
   - Extract heartbeat-centred ECG windows.
   - Investigate preprocessing and normalization.
   - Create subject-independent train/validation/test splits.
   - Save processed data and split assignments.

2. `02_cnn_baseline.ipynb`

   - Implement PyTorch Dataset and DataLoaders.
   - Build the initial 1D ResNet.
   - Establish training and validation workflows.
   - Train the morphology-only baseline.
   - Record baseline classification and computational metrics.
   - Save model checkpoints.

3. `03_cnn_optimisation.ipynb`

   - Run controlled hyperparameter experiments.
   - Investigate selected architecture configurations.
   - Compare normalization methods.
   - Evaluate training strategies and class-imbalance approaches.
   - Investigate additional RR-interval features.
   - Record configurations, seeds, metrics, and runtimes.
   - Select the best model using validation data.

4. `04_model_benchmarking.ipynb`

   - Evaluate the selected model on the held-out MIT-BIH test set.
   - Compare baseline and optimized CNN performance.
   - Perform external cross-dataset evaluation.
   - Report classification and computational metrics.
   - Analyse class-wise errors and misclassified segments.
   - Investigate generalisation limitations and performance degradation.
   - Document final results and trade-offs.

## 6. Repository structure

```text
ecg-arrhythmia-classification/
├── notebooks/
│   ├── 01_data_exploration_preprocessing.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_cnn_optimisation.ipynb
│   └── 04_model_benchmarking.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── cnn.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── data/
├── models/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── experiments/
├── README.md
├── PROJECT_STATUS.md
├── requirements.txt
└── .gitignore
```

Keep raw datasets out of Git. Provide download instructions instead.

## 7. Completed work

### Data preparation

- [x] MIT-BIH dataset downloaded.
- [x] Dataset exploration.
- [x] ECG channel selection using lead names.
- [x] Records without MLII excluded.
- [x] AAMI annotation mapping applied.
- [x] Heartbeat-centred segment extraction.
- [x] Fixed 252-sample windows.
- [x] Boundary filtering.
- [x] Extraction validation.
- [x] Patient-group metadata created.
- [x] Recordings 201 and 202 grouped together.
- [x] Subject-independent train/validation/test split created.
- [x] Patient independence verified.

### Deep learning

- [x] PyTorch Dataset implemented.
- [x] PyTorch DataLoaders implemented.
- [x] Integer class encoding.
- [x] Input tensor dimensions verified.
- [x] Initial 1D ResNet implemented.
- [x] Forward pass verified.
- [ ] Baseline CNN trained and evaluated.
- [ ] Baseline checkpoint saved.

### Remaining work

- [ ] Independently verify AAMI annotation mapping.
- [ ] Finalize and document normalization strategy.
- [ ] Save processed datasets and split metadata.
- [ ] Train and evaluate baseline CNN.
- [ ] Hyperparameter experiments.
- [ ] Architecture experiments.
- [ ] Normalization experiments.
- [ ] Training-strategy experiments.
- [ ] Evaluate RR-interval features.
- [ ] Select optimized CNN using validation data.
- [ ] Select and prepare an external ECG dataset.
- [ ] Held-out MIT-BIH test evaluation.
- [ ] External cross-dataset evaluation.
- [ ] Computational benchmarking.
- [ ] Error analysis and documentation.

## 8. Outstanding considerations
- Regarding the baseline network training:
   1. Baseline training: S and F recognition are poor.
   2. Class-weighted loss: No meaningful improvement.
   3. Class-aware sampling: No meaningful improvement.
   4. Validation loss: Deteriorates during training.
- The existing subject-independent split is unstratified. Preserve patient independence when interpreting class-wise performance.
- Severe class imbalance requires particular attention to minority-class performance.
- The current model uses Batch Normalization; alternative normalization methods will be investigated experimentally.
- RR intervals may provide useful timing context that is absent from fixed-length waveform windows.
- External dataset compatibility, annotation harmonization, and signal preprocessing must be addressed before cross-dataset evaluation.
- Avoid changing several experimental variables simultaneously.
- Prioritize reproducible experiments and meaningful comparisons over unnecessary architectural complexity.