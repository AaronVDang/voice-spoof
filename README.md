# Deepfake Audio Detection for Voice Spoofing Attacks — Checkpoint 2



This project implements a dual-branch **CNN-BiLSTM Fusion Model** and evaluates a perturbation-based **Prediction-Consistency Defense** for detecting synthetic and voice-converted speech using the ASVspoof 2019 Logical Access (LA) dataset.



Building on Checkpoint 1—which trained separate CNN and BiLSTM baseline models on a 1,000-file subset of ASVspoof 2019 LA—Checkpoint 2 combines both branches into a single fusion network trained with balanced class weights, adaptive learning-rate/early-stopping callbacks, Equal Error Rate (EER) threshold evaluation, error analysis, and consistency-defense experiments.



## Improvements from Checkpoint 1



- **Joint Dual-Branch CNN-BiLSTM Fusion Model:** Combines a 2D CNN branch (learning spatial time-frequency features from `150 x 150 x 3` log-mel spectrograms) and a BiLSTM branch (learning sequential temporal dynamics from `150 x 128` mel-spectrogram sequences) into a shared 128-dimensional concatenated representation (`64` + `64` embeddings) before dense and sigmoid classification layers.

- **Class Imbalance Mitigation via Balanced Class Weights:** Uses `compute_class_weight("balanced")` on the training split to weight the smaller `Bonafide/Real` class more heavily than the majority `Spoof/Fake` class during training, addressing the Checkpoint 1 baseline tendency to predict spoofed audio at the default `0.5` threshold.

- **Longer Training with Regularization & Callbacks:** Trains for up to `30` epochs (`batch_size=32`, `Adam(learning_rate=1e-4)`) with `Dropout` and `BatchNormalization`, `EarlyStopping` (`patience=5`, restoring best weights), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`, `min_lr=1e-7`), and `ModelCheckpoint` (`/content/best_fusion_model.keras`).

- **EER Threshold Calibration & Error Analysis:** Evaluates the fusion model at both the default `0.5` threshold and the EER threshold (`0.5825`), reporting accuracy, balanced accuracy, precision, recall, F1-score, ROC-AUC (`0.9119`), EER (`0.1472`), and confusion matrices, followed by false-accept/false-reject inspection and spectrogram visualization.

- **Prediction-Consistency Defense Experiments:** Tests prediction stability across `5` perturbed copies (Gaussian noise and time masking) under both weak (`noise_level=0.03`, `mask_width=5`) and stronger (`noise_level=0.08`, `mask_width=12`) perturbations across multiple stability thresholds, including a targeted consistency check that rejects unstable bonafide predictions.

- **Saved Model & CSV Result Exports:** Saves trained Keras models (`/content/best_fusion_model.keras` and `/content/final_cnn_bilstm_fusion_model.keras`) and exports summary tables to `/content/fusion_model_results.csv`, `/content/checkpoint2_final_comparison.csv`, and `/content/checkpoint2_final_comparison_with_thresholds.csv`.



## Recommended Environment



The notebook is designed to run in Google Colab.



## Files



- Checkpoint 2 notebook (e.g., `CS228_checkpoint2.ipynb`)

- `README.md`

- `requirements.txt`

- Generated outputs in `/content/` when run (`.keras` model files and `.csv` result files)



## Requirements



The notebook downloads the ASVspoof 2019 dataset during execution via the Kaggle API and does not require committing the dataset to the repository. Google Colab provides most standard scientific packages, and the project uses:



- `tensorflow`

- `librosa`

- `scikit-learn`

- `numpy`

- `pandas`

- `matplotlib`

- `kaggle`



## Project Setup Instructions



### 1. Open the Notebook



Open Google Colab:



https://colab.research.google.com/



Upload and/or open your Checkpoint 2 notebook.



### 2. Create Kaggle Credentials



The notebook downloads the ASVspoof 2019 dataset through Kaggle.



1. Sign into https://www.kaggle.com/

2. Go to account settings.

3. Locate the API section.

4. Create an API token or retrieve your Kaggle username and API key.



### 3. Add Kaggle Credentials to Colab



In Google Colab:



1. Open the Secrets tab using the key icon on the left side of the notebook.

2. Create a secret named:



```text

KAGGLE_USERNAME

```



3. Create another secret named:



```text

KAGGLE_KEY

```



4. Enable notebook access for both secrets so `userdata.get("KAGGLE_USERNAME")` and `userdata.get("KAGGLE_KEY")` can read them.



Do not place Kaggle credentials directly inside the notebook or commit them to the repository.



## Running the Notebook



Run the notebook cells in order from top to bottom.



### 1. Imports and Basic Setup



This section:



- Imports `os`, `random`, `zipfile`, `glob`, `numpy`, `librosa`, `matplotlib`, `tensorflow`, `scikit-learn`, and Colab `userdata`

- Sets `SEED = 42` for `PYTHONHASHSEED`, `random`, `numpy`, and `tensorflow`

- Loads Kaggle credentials from Colab Secrets and installs `kaggle`

- Downloads `awsaf49/asvpoof-2019-dataset` if not already present and extracts it to `/content/asvpoof-2019-dataset`



### 2. Preparing the Audio Features



This section defines two feature-extraction functions for `.flac` recordings resampled to `16 kHz` and capped at `3.0` seconds:



- `extract_cnn_features`: Computes a decibel log-mel spectrogram (`n_mels=150`), pads or truncates along the time axis to width `150`, stacks three identical channels, and scales values to `[0, 1]`, producing shape:



```text

150 x 150 x 3

```



- `extract_lstm_features`: Computes a decibel log-mel spectrogram (`n_mels=128`), transposes time to the first axis, pads or truncates to `150` time steps, and scales values to `[0, 1]`, producing shape:



```text

150 x 128

```



### 3. Loading the Audio and Creating the Data Split



This section:



- Reads `ASVspoof2019.LA.cm.train.trn.txt` to map file IDs to binary labels (`0 = Spoof/Fake`, `1 = Bonafide/Real`)

- Selects the first `1,000` sorted `.flac` files from `ASVspoof2019_LA_train/flac/`

- Extracts both CNN and BiLSTM features for each valid file using shared indices

- Splits the data into `80%` training (`800` samples) and `20%` validation (`200` samples) using `train_test_split` with `stratify=labels` and `random_state=42`

- Prints training and validation class counts



### 4. Handling the Class Imbalance



This section:



- Computes balanced class weights from `labels_train` using `compute_class_weight(class_weight="balanced", ...)`

- Prints the class weights for `Spoof/Fake` (`0`) and `Bonafide/Real` (`1`)



### 5. CNN-BiLSTM Fusion Model



This section:



- Builds the CNN branch (`Conv2D` + `MaxPooling2D` blocks, `Flatten`, `Dense(64, activation="relu")`, `Dropout(0.5)`)

- Builds the BiLSTM branch (`Bidirectional(LSTM(64, return_sequences=True))` + `Dropout(0.3)` + `BatchNormalization`, `Bidirectional(LSTM(32, return_sequences=False))` + `Dropout(0.3)` + `BatchNormalization`, `Dense(64, activation="relu")`, `Dropout(0.5)`)

- Concatenates both `64`-unit representations (`Concatenate`) and passes them through `Dense(64, activation="relu")`, `Dropout(0.5)`, and a `Dense(1, activation="sigmoid")` output layer

- Compiles the model with `Adam(learning_rate=1e-4)` and `loss="binary_crossentropy"`, and prints `fusion_model.summary()`



### 6. Training the Fusion Model



This section:



- Configures `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` (`/content/best_fusion_model.keras`)

- Trains `fusion_model` on `[cnn_train, lstm_train]` and `labels_train` with `[cnn_validation, lstm_validation]` and `class_weight=class_weights` for up to `30` epochs (`batch_size=32`)



### 7. Training History and Fusion Predictions



This section:



- Plots training vs. validation loss and accuracy across epochs

- Generates `fusion_scores` on the validation set (`[cnn_validation, lstm_validation]`) and prints the first five scores



### 8. Evaluating the Fusion Model



This section:



- Computes `roc_curve`, `auc`, and the EER operating point (`fusion_eer`, `fusion_eer_threshold`)

- Evaluates binary predictions at both the default `0.5` threshold and `fusion_eer_threshold`, printing accuracy, balanced accuracy, confusion-matrix counts, classification reports, and confusion matrix plots

- Plots the fusion model ROC curve with the EER point marked



### 9. Comparing Checkpoint 2 with the Checkpoint 1 Baselines



This section:



- Builds a comparison table (`comparison_results`) contrasting Checkpoint 1's CNN and BiLSTM baselines against the Checkpoint 2 fusion model at the default `0.5` threshold and EER threshold

- Plots bar charts comparing ROC-AUC and EER across models



### 10. Fusion Model Error Analysis



This section:



- Identifies misclassified validation files at the EER threshold and counts false accepts (`labels_validation == 0` & `eer_predictions == 1`) and false rejects (`labels_validation == 1` & `eer_predictions == 0`)

- Prints details for up to 10 misclassified files and plots spectrograms for up to 4 misclassified examples



### 11. Saving the Fusion Model and Final Results



This section:



- Saves the trained model to `/content/final_cnn_bilstm_fusion_model.keras`

- Saves `final_results` to `/content/fusion_model_results.csv` and displays the rounded table

- Plots a score-distribution histogram for spoofed and bonafide validation recordings with a vertical line at `fusion_eer_threshold`



### 12. Prediction-Consistency Defense & Threshold Experiments



These cells implement and evaluate the consistency defense:



- **Prediction-Consistency Defense:** Defines `create_perturbed_features` (Gaussian noise and time masking) and generates `5` perturbed prediction score arrays (`noise_level=0.03`, `mask_width=5`)

- **Applying the Consistency Defense:** Combines original and perturbed scores, computes mean score and standard deviation (`score_variation`), evaluates a `0.10` stability threshold, displays the defended confusion matrix, and plots score variation histograms

- **Testing Different Stability Thresholds:** Sweeps stability thresholds (`0.01` to `0.10`) using the mean-score rule and records accuracy, balanced accuracy, false accepts, false rejects, and bonafide accepted counts

- **Targeted Consistency Defense:** Keeps original `fusion_scores >= fusion_eer_threshold` and applies the stability filter (`score_variation <= current_threshold`) as a check on bonafide predictions

- **Stronger Perturbation Test & Evaluation:** Repeats perturbation generation with stronger settings (`noise_level=0.08`, `mask_width=12`) and evaluates stability thresholds from `0.02` to `0.12`



### 13. Final Comparison Tables & Method Summary



These final sections:



- Evaluate the consistency defense at `final_defense_threshold = 0.08` on the stronger perturbations

- Build and save `/content/checkpoint2_final_comparison.csv` and `/content/checkpoint2_final_comparison_with_thresholds.csv`

- Provide a written summary of the Checkpoint 2 methodology and results



## Dataset Labels



The notebook converts ASVspoof protocol labels into binary targets:



```text

0 = Spoof/Fake

1 = Bonafide/Real

```



## Expected Dataset Summary



The experiment uses the first 1,000 sorted files from the ASVspoof 2019 Logical Access training directory:



| Class | Number of Samples |

|---|---:|

| Spoof/Fake | 902 |

| Bonafide/Real | 98 |

| Total | 1,000 |



With a stratified 80/20 split:



| Split | Number of Samples |

|---|---:|

| Training | 800 |

| Validation | 200 |



## Important Interpretation of Results



Because the dataset is imbalanced (`90.2%` spoofed vs. `9.8%` bonafide), raw accuracy alone can be misleading—especially when a model favors the majority spoof class. Evaluation therefore relies on balanced accuracy, confusion-matrix counts (false accepts and false rejects), ROC-AUC, and EER.



## Expected Output



Running the notebook produces:



- Training and validation loss/accuracy plots

- Validation prediction scores and score-distribution histograms

- Confusion matrices and ROC curves

- Bar charts comparing Checkpoint 2 against Checkpoint 1 baselines

- Error-analysis printouts and spectrogram plots for misclassified samples

- Consistency-defense threshold tables and variation plots

- Saved Keras models (`.keras`) and CSV summary files (`.csv`) in `/content/`



## Potential Error(s)



### Out-of-Memory Error



If Colab runs out of memory, reduce the number of audio files loaded by changing:



```python

selected_audio_files = all_audio_files[:1000]

```



For example:



```python

selected_audio_files = all_audio_files[:500]

```