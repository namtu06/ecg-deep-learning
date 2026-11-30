# ECG Arrhythmia Classification — Project Status

## 1. Project objective
Five-class heartbeat classification using the MIT-BIH
Arrhythmia Database and AAMI heartbeat categories.

## 2. Dataset
- MIT-BIH Arrhythmia Database
- 48 recordings, 47 subjects
- 360 Hz sampling frequency
- Expert annotations from .atr files

## 3. Agreed methodology
- Fixed-length heartbeat-centred ECG segments
- One ECG lead initially
- Five AAMI classes: N, S, V, F, Q
- Subject-independent train/validation/test split
- Random Forest using engineered features
- 1D CNN using raw ECG signals
- PyTorch for deep learning

## 4. Notebook structure
1. Data exploration and preprocessing
2. Random Forest classification
3. 1D CNN classification
4. Model comparison and error analysis

## 5. Completed work
- [ ] Dataset downloaded
- [ ] Dataset exploration
- [ ] Annotation mapping
- [ ] Heartbeat extraction
- [ ] Preprocessing
- [ ] Subject-independent splitting
- [ ] Random Forest
- [ ] 1D CNN
- [ ] Model comparison

## 6. Important decisions
Record decisions and the reasoning behind them.

## 7. Current progress
What I am currently implementing.

## 8. Problems and unresolved questions
Bugs, uncertainties, experiments, and decisions still needed.

## 9. Next steps
The exact next tasks, in order.

## Notes for LLMs
Treat the project status document as the source of truth for previous decisions and progress.
Preserve the agreed methodology unless there is a good technical reason to reconsider it.
Don't make me repeat decisions or work already completed.
Review the current implementation before suggesting changes.
Help me proceed from the exact point where I left off.
Be critical of my technical decisions rather than automatically agreeing with them.