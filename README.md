# ECG Arrhythmia Classification — Project Status

## 1. Project objective

Develop and systematically evaluate a 1D Convolutional Neural Network (CNN) for five-class ECG heartbeat classification using the MIT-BIH Arrhythmia Database and AAMI heartbeat categories.

The project focuses on:
- Developing a reliable deep-learning training and evaluation pipeline.
- Investigating how CNN architecture choices, hyperparameters, and training strategies affect classification performance.
- Benchmarking classification performance, generalisation, and computational efficiency.
- Conducting controlled, reproducible experiments rather than simply training a model and reporting its accuracy.

## 2. Dataset

- MIT-BIH Arrhythmia Database.
- 48 half-hour recordings from 47 subjects.
- Two ECG channels per recording.
- Sampling frequency: 360 Hz.
- Expert beat annotations are provided in `.atr` files.
- Recording 201 and recording 202 belong to the same subject and must remain in the same data split.

Official dataset: https://physionet.org/content/mitdb/1.0.0/

## 3. Agreed methodology

### Data preparation
- Use fixed-length, heartbeat-centred ECG segments aligned around annotated R-peaks.
- Start with one consistent ECG lead; inspect recording headers and lead names before choosing it.
- Map annotation symbols to the five AAMI heartbeat classes: N, S, V, F, and Q.
- Verify the annotation-symbol mapping against a reputable reference; do not rely on an unverified simplified mapping.
- Create training, validation, and test splits at the subject level, before allocating heartbeat segments to each split.
- Keep all recordings from the same subject in one split.
- Fit any dataset-level preprocessing statistics using training data only.
- Retain recording/subject metadata for traceability and error analysis.

### Deep learning
- One primary model family: a 1D CNN operating on raw ECG waveform segments.
- Framework: PyTorch.
- Use a custom PyTorch `Dataset` and `DataLoader` for batching.
- Initial input shape: `(batch_size, 1, sequence_length)` for one ECG lead.
- Initial loss: `CrossEntropyLoss`.
- Initial optimizer: Adam.
- Start with a simple baseline CNN, then conduct controlled optimisation experiments.
- Use Google Colab only for the CNN stage if GPU acceleration is useful; keep exploration and preprocessing local.

### Optimisation and benchmarking
The project prioritises systematic evaluation and optimisation of the CNN rather than comparison against a Random Forest baseline.

Planned experiment areas:
- Hyperparameters: learning rate, batch size, weight decay, and dropout.
- Architecture: convolutional depth, number of filters, and kernel sizes.
- Training strategy: learning-rate scheduling, early stopping, and class-weighted loss where justified.
- Controlled experiments: change a limited number of variables at a time and record configurations and outcomes.

Do not conduct an unnecessarily large architecture search. Keep one primary 1D CNN architecture family.

### Evaluation
Classification metrics:
- Accuracy.
- Macro precision, recall, and F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrix.

Training behaviour:
- Training and validation loss curves.
- Convergence and overfitting behaviour.

Computational benchmarking:
- Training time.
- Inference latency.
- Number of trainable parameters.
- Model checkpoint size.

Use validation results for model selection and optimisation. Keep the held-out test set untouched until final evaluation; do not repeatedly tune against test metrics.

## 4. Notebook structure

1. `01_data_exploration_preprocessing.ipynb`
   - Explore recordings, channels, annotations, and class distributions.
   - Verify AAMI annotation mapping.
   - Extract heartbeat-centred windows.
   - Apply justified preprocessing and normalization.
   - Create subject-independent train/validation/test splits.
   - Save processed data and split assignments.

2. `02_cnn_baseline.ipynb`
   - Implement the custom PyTorch `Dataset` and `DataLoader`.
   - Build the initial 1D CNN.
   - Establish training and validation workflows.
   - Train the baseline model.
   - Record baseline metrics and computational measurements.
   - Save model checkpoints.

3. `03_cnn_optimisation.ipynb`
   - Run controlled hyperparameter experiments.
   - Investigate selected architecture configurations.
   - Evaluate training optimisation strategies.
   - Record experiment configurations, seeds, metrics, and runtimes.
   - Select a model configuration using validation data.

4. `04_model_benchmarking.ipynb`
   - Evaluate the selected model on the held-out test set.
   - Compare baseline and optimised CNN results.
   - Report classification and computational metrics.
   - Analyse class-wise errors and misclassified segments.
   - Discuss generalisation, limitations, and trade-offs.

## 5. Repository structure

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

Keep the raw dataset out of Git; provide download instructions instead.

## 6. Completed work

- [x] Dataset downloaded
- [x] Dataset exploration
- [x] ECG channel selection
- [x] AAMI annotation mapping verified
- [x] Heartbeat extraction
- [x] Preprocessing and normalization
- [x] Subject-independent splitting
- [x] Processed datasets saved
- [ ] PyTorch Dataset and DataLoaders implemented
- [ ] Baseline 1D CNN implemented
- [ ] Baseline CNN trained and evaluated
- [ ] Hyperparameter experiments
- [ ] Architecture experiments
- [ ] Training-strategy experiments
- [ ] Final CNN selected using validation data
- [ ] Held-out test evaluation
- [ ] Computational benchmarking
- [ ] Error analysis and documentation


## 7. Problems and unresolved questions

- Decide on normalization and filtering based on signal inspection; avoid leakage from validation/test data.
- Establish a baseline CNN before deciding which optimisation experiments are worthwhile.


