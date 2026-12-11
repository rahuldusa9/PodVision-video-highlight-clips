# Podcast Intelligence & Automated Highlight Extraction Engine — Evaluation Report

> [!NOTE]
> All numbers below come directly from reproducible pipeline runs recorded in `docs/*.json` and MLflow (`sqlite:///mlruns/mlflow.db`) on CPU (`12` logical cores, `16.54 GB` RAM, `cuda: False`). No metrics are extrapolated or fabricated.

---

## 1. Dataset Audit & Anti-Leakage Architecture

Each dataset serves a **separate, schema-compatible role** and is never blindly concatenated ([`configs/datasets.yaml`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/configs/datasets.yaml), [`docs/dataset_audit.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/docs/dataset_audit.json)):

| Dataset | Role | License | Samples / Coverage Verified | Split Integrity Check |
| :--- | :--- | :--- | :--- | :--- |
| `yhpark/rhapsody` | Primary podcast highlight training & evaluation | HF gated terms | `train` (50 eps / 5,000 segs), `val` (20 eps / 2,000 segs), `test` (30 eps / 3,000 segs) from local shards | Episode IDs (`vid`) strictly disjoint; official `graph[0] = graph[1]` intro-bias fix applied. Channel overlap vs train observed (`val=13`, `test=16` shared `cid`s in official HF splits). |
| `ajyy/MELD_audio` | Auxiliary 7-emotion & 3-sentiment extractor | GPL-3.0 | `train=9,989`, `dev=1,109`, `test=2,610` (`13,708` utterances) | Official `train` / `dev` / `test` splits kept separate |
| `google/fleurs` | Multilingual ASR benchmark (`en`, `hi`, `te`) | CC-BY-4.0 | Test split: `en_us=647`, `hi_in=418`, `te_in=472` (`1,537` total) | Evaluated on `test` split strictly per language |
| `edinburghcstr/ami` | Speaker turn & diarization validation | CC-BY-4.0 | `EN2002a` (`150` utterances, 4 true speakers) | Streamed `meeting_id`s verified disjoint across splits |
| `hminjeong/TripleSumm-Mr.HiSum` | Open cross-domain highlight fallback metadata/GT | CC-BY-4.0 | `30,452` videos (`train=26,639`, `val=1,904`, `test=1,909`) | Official `split.json` keys verified disjoint |
| `anshulraj10/youtube-podcast-data` | Exploratory podcast emotion dynamics | MIT | `25,992` rows in `emotion_change_points.csv` | Used strictly for exploratory schema verification |
| `ai4bharat/IndicVoices` | Indian spontaneous ASR access check | CC-BY-4.0 | Authenticated streaming verified (`hindi` `valid` split) | Accessed via HF token without bypassing gate |

---

## 2. Auxiliary Sub-Pipelines (Stages 2A, 2B, 2C)

### 2.1 Stage 2A — Multilingual ASR & Code-Switching (`google/fleurs`, `faster-whisper small int8`, CPU)

Evaluated per language on 8 held-out FLEURS test utterances per language plus 5 concatenated synthetic code-switching pairs ([`docs/asr_fleurs_eval.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/docs/asr_fleurs_eval.json)):

| Language / Pair | Samples | WER | CER | LID Accuracy / CS Detected | RTF (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| English (`en_us`) | 8 | `0.0769` | `0.0262` | `1.00` LID | `0.31x` |
| Hindi (`hi_in`) | 8 | `0.5481` | `0.1942` | `1.00` LID | `0.96x` |
| Telugu (`te_in`) | 8 | `1.0435` | `0.8997` | `1.00` LID | `5.32x` |
| Synthetic Code-Switch (`hi+en`) | 5 | `0.9075` | `0.7506` | `0.00` CS detected | — |
| Synthetic Code-Switch (`te+en`) | 5 | `0.9942` | `0.9001` | `0.40` CS detected | — |

**Key Research Finding:** On CPU `faster-whisper small (int8)`, English ASR is fast and accurate (`WER = 0.0769`, `RTF = 0.31x`), whereas **Telugu exhibits high transcription error (`WER = 1.0435`, `CER = 0.8997`, `RTF = 5.32x`)** and concatenated code-switched audio (`hi+en`, `te+en`) degrades both WER and script-switching recall. Our pipeline therefore preserves original transcripts/audio rather than claiming universal Indic accuracy, and exposes `language_hint` + editable subtitles in the dashboard.

### 2.2 Stage 2B — Speaker Diarization (`edinburghcstr/ami`, `EN2002a`)

Evaluated SciPy DSP acoustic embeddings (`92-d` MFCC + delta + F0 + spectral contrast) + agglomerative clustering ([`docs/diarization_ami_eval.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/docs/diarization_ami_eval.json)):
- **Meeting `EN2002a` (`150` utterances, `4` true speakers):** Predicted `2` clusters, **ARI = `0.2672`**, **NMI = `0.2963`**, **Turn-Change F1 = `0.6298`**, CPU latency **`2.267s`**.
- **Limitation:** Silhouette auto-selection on short turn chunks tends to under-estimate speaker count (merging 4 meeting speakers into 2 clusters), though turn-transition boundary F1 (`0.6298`) remains useful for segmentation.

### 2.3 Stage 2C — Auxiliary Emotion Extractor (`ajyy/MELD_audio`)

Trained frozen feature extractors (`paraphrase-multilingual-MiniLM-L12-v2` 384-d embeddings -> L2-regularized Logistic Regression, tuned strictly on `dev` (`C=0.1`), tested on `2,610` utterances) ([`docs/meld_emotion_eval.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/docs/meld_emotion_eval.json)):
- **7-Class Emotion (`test`):** Accuracy = **`0.4697`**, Macro-F1 = **`0.3624`**, Weighted-F1 = **`0.5102`**
- **3-Class Sentiment (`test`):** Accuracy = **`0.6517`**, Macro-F1 = **`0.6260`**, Weighted-F1 = **`0.6547`**
- **Training time (CPU):** `233.26s` -> exported to [`artifacts/meld_emotion/emotion_model.joblib`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/artifacts/meld_emotion/emotion_model.joblib).

---

## 3. Multimodal Highlight Prediction Experiments (`yhpark/rhapsody`)

### 3.1 Feature Space (`518` Total Dimensions, Parity With Live Predictor)

Built leak-free feature matrices across `50` train (`5,000` segs, `5.64%` positive), `20` val (`2,000` segs, `5.20%` positive), and `30` test (`3,000` segs, `5.27%` positive) podcasts in `430.54s` ([`feature_schema.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/data/processed/rhapsody_multimodal/feature_schema.json)):
- **Text Modality (`463-d`):** `384-d` multilingual MiniLM embeddings + `64-d` train-fit TF-IDF SVD + `15-d` linguistic/Q&A/storytelling/positional/episode-centrality features.
- **Audio & Speaker Modality (`43-d`):** `32-d` train-fit HuBERT (`facebook/hubert-base-ls960`, 13-layer mean) SVD + `7-d` timing/prosody (`words_per_sec`, `voiced_ratio`, `pause_ratio`, `max_pause_sec`, `utterance_density`, episode-relative `speech_rate` & `pause_ratio` z-scores) + `4-d` speaker transitions (`is_speaker_change`, `pause_before_sec`, `local_turn_density`, `speaker_dominance_ratio`).
- **Emotion Modality (`12-d`):** `7` MELD emotions + `3` MELD sentiments + `emotional_intensity` + `emotion_entropy`.

### 3.2 Baseline & 5-Model Test Set Comparison

All models calibrated via Isotonic Regression on `val`, with F1 threshold tuned strictly on `val` ([`docs/highlight_experiments.json`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/docs/highlight_experiments.json)):

| Model | PR-AUC | ROC-AUC | F1 | P@5 | R@5 | NDCG@5 | NDCG@10 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_random` | `0.0552` | `0.5185` | `0.1016` | `0.0333` | `0.0748` | `0.2072` | `0.2733` | — |
| `baseline_positional_freq` | `0.0528` | `0.5017` | `0.1004` | `0.0600` | `0.0590` | `0.2396` | `0.2763` | — |
| `baseline_bm25` | `0.0549` | `0.5172` | `0.0996` | `0.0400` | `0.0357` | `0.1939` | `0.2664` | — |
| `logistic_regression` | `0.0543` | `0.5067` | `0.0679` | `0.0400` | `0.0196` | `0.2321` | `0.2866` | `0.31s` |
| `random_forest` | `0.0632` | `0.5493` | **`0.1287`** | **`0.0733`** | **`0.1028`** | `0.2772` | `0.3347` | `3.94s` |
| `xgboost` | `0.0622` | `0.5693` | `0.1023` | `0.0667` | `0.0603` | `0.2799` | `0.3353` | `4.99s` |
| `lightgbm` | `0.0507` | `0.4818` | `0.0892` | `0.0467` | `0.0258` | `0.1982` | `0.2753` | `0.95s` |
| **`multimodal_fusion_net` (Winner)** | **`0.0648`** | **`0.5732`** | `0.1183` | `0.0600` | `0.0207` | **`0.2833`** | **`0.3402`** | `6.39s` |

- `multimodal_fusion_net` achieved the top composite score (`PR-AUC = 0.0648`, `ROC-AUC = 0.5732`, `NDCG@5 = 0.2833` — a `+36.7%` relative gain over `baseline_random` `0.2072`).
- Learned PyTorch modality gate averages across test segments: **Text = `0.4889`**, **Audio/Speaker = `0.3016`**, **Emotion = `0.2095`**.

### 3.3 Modality Ablation Study (Random Forest Backbone)

| Feature Subset | PR-AUC | ROC-AUC | F1 | P@5 | NDCG@5 | Hit@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only` (`463-d`) | `0.0587` | `0.5440` | `0.0747` | `0.0600` | `0.2723` | `0.3000` |
| `audio_speaker_only` (`43-d`) | **`0.0661`** | **`0.5744`** | `0.1105` | **`0.1000`** | **`0.3012`** | **`0.6000`** |
| `text_plus_meld_emotion` (`475-d`) | `0.0592` | `0.5407` | `0.0682` | `0.0600` | `0.2651` | `0.3333` |
| `full_multimodal` (`518-d`) | `0.0632` | `0.5493` | **`0.1287`** | `0.0733` | `0.2772` | `0.4667` |

**Key Finding:** Acoustic + prosody + speaker features (`audio_speaker_only`, 43-d) gave the strongest single-modality ranking signal (`Hit@10 = 0.6000`, `NDCG@5 = 0.3012`), outperforming `text_only` (`NDCG@5 = 0.2723`, `Hit@10 = 0.3000`). Tree ensembles suffer slight feature dilution when combining `463-d` dense text embeddings into one flat table (`full_multimodal`), whereas `MultimodalGatedFusionNet` protects each modality behind separate projection towers (`ROC-AUC = 0.5732`, `PR-AUC = 0.0648`). Top Random Forest feature importances confirm strong acoustic + temporal drivers: `hubert_svd_16` (`0.009191`), `hubert_svd_13` (`0.007107`), `hubert_svd_8` (`0.006418`), `hubert_svd_27` (`0.006407`), `relative_position` (`0.006351`), and `pause_ratio_rel_episode` (`0.006279`).

### 3.4 Error Analysis & Per-Language Scope

- **Position Bucket Error Breakdown (`test`, `N=3,000` segments):**
  - `early` (`750` segs): true positive rate `0.0560`, FP rate `0.1840`, FN rate `0.0400`
  - `middle` (`1,500` segs): true positive rate `0.0533`, FP rate `0.1227`, FN rate `0.0420`
  - `late` (`750` segs): true positive rate `0.0480`, FP rate `0.0813`, FN rate `0.0413`
  - Confusion summary: `2,493` correct, `383` false positives, `124` false negatives. False-positive rate is highest in early podcast segments (`18.4%`) where intros/hooks mimic high-energy highlight openings even after `gt[0]=gt[1]` smoothing.
- **Per-Language Evaluation Scope:** All `30` held-out RHAPSODY test podcasts sampled (`3,000` segments) are English (`en`). Therefore, highlight prediction `PR-AUC`/`NDCG@K` claims apply strictly to English RHAPSODY test episodes; Hindi/Telugu support is evaluated on FLEURS ASR and sentence-level code-switch checks rather than extrapolated highlight scores.

---

## 4. End-to-End Verification & Known Limitations

- **Automated Test Suite:** `python -m pytest ml/tests/ backend/tests/ engine/tests/ -v` passed **19/19 tests** (`63.32s`).
- **Frontend Build:** `frontend/` built cleanly (`npm run build` -> `frontend/dist/`, 31 modules).
- **Remaining Limitations:**
  1. CPU run used `100` RHAPSODY podcasts (`10,000` segments); larger sweeps (`train_t4.yaml` + [`kaggle_t4_train.py`](file:///c:/Users/rahul/Desktop/desktopres/projects/podcasthighlighter/notebooks/kaggle_t4_train.py)) can scale to all `108` shards on GPU.
  2. Official RHAPSODY splits divide by episode ID (`vid`), leaving partial channel overlap (`cid`) between train and val/test (`val=13`, `test=16`).
  3. Telugu ASR quality with `faster-whisper small` on CPU is poor (`WER = 1.0435`) and slow (`RTF = 5.32x`), motivating larger Whisper/Conformer checkpoints on GPU for production Telugu podcasts.
