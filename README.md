# Fake News Detection with ISOT

**Task:** binary text classification (FAKE = 0, REAL = 1) using the ISOT Fake News dataset.

This repository contains the core fake-news classification comparison and bonus implementations for dynamic INT8 quantization, a FastAPI prediction service, and a live browser interface.

## Dataset

The dataset was supplied from the [ISOT Fake News Dataset on Kaggle](https://www.kaggle.com/datasets/csmalarkodi/isot-fake-news-dataset); the [ISOT Research Lab page](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) also describes the dataset and provides a download. Download the Kaggle archive and place it at `data/archive.zip` locally. The archive is excluded from GitHub. It contains `Fake.csv` (23,481 rows) and `True.csv` (21,417 rows), with `title`, `text`, `subject`, and `date` fields. Both raw files have zero rows with both title and text empty. Do not commit the raw archive or extracted CSVs to GitHub. Upload the included archive to `MyDrive/FakeNewsProject/` in Google Drive before running the shared notebook. The notebook reads the archive, documents class counts and missing values, combines title and text, removes empty and exact duplicate examples, and saves the shared split CSV files to Drive.

## Google Colab run order

The [Drive update guide](DRIVE_UPDATE_GUIDE.md) describes the earlier training workflow. The saved comparison and current metric files should be checked before rerunning any recheck cells.

1. Download the Kaggle archive as `data/archive.zip` locally. Upload `data/archive.zip` to `MyDrive/FakeNewsProject/` in Google Drive (create the folder if needed).
2. Open `notebooks/00_data_and_baseline.ipynb` in Google Colab and run all cells. This creates the stratified 70/15/15 split and evaluates the baseline.
3. Run each of the six model notebooks in `notebooks/`, one at a time, with a Colab GPU enabled when available. They read the same split from Drive and save metrics under `MyDrive/FakeNewsProject/results/` and model checkpoints under `MyDrive/FakeNewsProject/models/`.
4. Run every cell from top to bottom and save each notebook after execution so outputs are visible. Training each transformer can take substantial time; keep Drive and Colab connected.
5. The final DeBERTa run used `DebertaV2Tokenizer` with the saved `spm.model` and `fp16=False`. For a fresh training run, use that tokenizer and keep the same shared splits. The completed saved model does not need retraining.
6. Run `notebooks/08_recheck_test_metrics.ipynb` to re-evaluate the held-out split using each model's correct tokenizer and FAKE (`label=0`) as positive; this does not retrain.
7. Run `notebooks/07_final_model_comparison.ipynb` to rebuild the final comparison CSV and charts from the corrected JSON files.
8. For the quantization bonus, run `notebooks/09_electra_dynamic_quantization.ipynb`. It compares the saved ELECTRA model with a dynamic INT8 version on the same held-out test split and saves a separate bonus report under `results/`.

Notebook 00 and notebooks 01–06 include saved Colab outputs and training logs. The binary test metrics in notebooks 01–05 have been aligned to FAKE as the positive class using their saved confusion matrices. Notebook 06 uses the latest saved DeBERTa run. Notebook 07 includes a locally generated comparison from the recorded CSV. The additional DeBERTa Kaggle notebook is an alternative source copy.

## Compared models

The shared comparison used the same stratified 70/15/15 train/validation/test split. `FAKE` (`label=0`) is the positive class for precision, recall, and F1. Test metrics and efficiency values below are rounded to four decimal places where appropriate.

| Model | Parameters | Test accuracy | Precision (FAKE) | Recall (FAKE) | F1 (FAKE) | Best validation F1 | Training time (s) | Inference (ms/example) | Saved size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression (baseline) | 200,001 | 0.9916 | 0.9936 | 0.9881 | 0.9909 | 0.9886 | 191.7 | 0.54 | 4.97 |
| DistilBERT | 66,955,010 | 0.9993 | 0.9985 | 1.0000 | 0.9993 | 0.9993 | 473.0 | 2.14 | 268.55 |
| BERT base | 109,483,778 | 0.9993 | 0.9985 | 1.0000 | 0.9993 | 0.9994 | 880.1 | 3.76 | 438.68 |
| RoBERTa base | 124,647,170 | 0.9997 | 0.9993 | 1.0000 | 0.9996 | 1.0000 | 954.0 | 3.94 | 502.18 |
| ALBERT | 11,685,122 | 0.9990 | 0.9978 | 1.0000 | 0.9989 | 0.9996 | 1098.5 | 6.34 | 49.03 |
| ELECTRA small | 13,549,314 | 0.9997 | 0.9996 | 0.9996 | 0.9996 | 0.9996 | 381.0 | 2.36 | 54.94 |
| DeBERTa v3 small | 141,896,450 | 0.5611 | 0.5128 | 0.8336 | 0.6350 | 0.6480 | 1996.6 | 9.20 | 570.07 |

Transformer counts are the elements in the saved weight tensors. The baseline count includes learned IDF weights, logistic regression coefficients and intercept. Its recorded training time includes validation-based C selection and the final train-plus-validation refit.

### Comparison summary

RoBERTa and ELECTRA achieved the highest test accuracy (0.9997); their FAKE-class F1-scores were 0.9996. ELECTRA had the strongest practical balance among the transformer models in this run: it trained in 381.0 seconds, required 2.36 ms per example for inference, and occupied 54.94 MB. RoBERTa reached the same accuracy but took 954.0 seconds to train and occupied 502.18 MB. ALBERT was the smallest model at 49.03 MB, with an inference time of 6.34 ms per example and training time of 1098.5 seconds. The TF-IDF baseline was also strong, with 0.9916 accuracy and 0.9909 F1. DeBERTa was a clear underperformer in this experiment (0.5611 accuracy and 0.6350 FAKE-class F1); these measured results are reported without tuning the model after observing the test set.

### Limitations and model selection

The raw ISOT archive contains the literal `(Reuters)` in the first 250 characters of 21,247 of 21,417 real articles and 4 of 23,481 fake articles. This source cue may explain much of the very high test performance. Exact duplicates were removed before splitting, but a random split does not establish generalization to unseen publishers or future news. A source-held-out evaluation and removal of source markers would be useful follow-up experiments.

ELECTRA is the practical deployment choice because it ties RoBERTa at the displayed accuracy and F1 precision while using substantially less storage and inference time. RoBERTa's unrounded FAKE F1 is marginally higher. The API returns a model prediction and cannot independently verify a claim. Historical inference timings may reflect different hardware and batch conditions, so cross-model speed comparisons are indicative.

The collected comparison is retained in `results/final_model_comparison.csv`. The performance and efficiency charts are in `results/figures/`. They can be regenerated with `python docs/generate_comparison_charts.py`.

![Model test performance](results/figures/test_performance.svg)

![Model efficiency trade-offs](results/figures/efficiency_tradeoffs.svg)

## Bonus: Dynamic INT8 quantization

Dynamic INT8 quantization was applied to ELECTRA small and evaluated on all 5,865 held-out examples on CPU. Original accuracy was 0.9997 and INT8 accuracy was 0.9998; FAKE F1 was 0.9996 and 0.9998, respectively. A local benchmark with four CPU threads, batch size 16, and 512 examples measured 45.07 ms/example for FP32 and 28.87 ms/example for INT8. Timing includes tokenization and is the median of three passes after warm-up. Results depend on hardware. Serialized state dictionaries were 54.28 MB and 25.73 MB. These are weight state sizes, not complete standalone model packages. The [quantization metrics JSON](results/electra_dynamic_int8_metrics.json) is included here. The quantized state dictionary is excluded from GitHub and can be regenerated by notebook 09.

## Explainability example: LIME

For this held-out test example, the true label was REAL, but DistilBERT predicted FAKE. LIME explains the model's local prediction: words such as “wading,” “avoid,” “first,” and “mobilization” pushed the prediction toward FAKE, while “endure,” “operatives,” and “isolate” pushed it away. This is a local explanation of the model's behavior, not evidence that the article is factually false. The example is a false positive under the project's convention that FAKE (`label=0`) is the positive class.

![LIME local explanation for a DistilBERT test example](results/figures/lime_distilbert_example.png)

## Fair comparison and evaluation

- Seed: 42.
- Shared stratified split: 70% train, 15% validation, 15% test.
- Transformer training: maximum sequence length 256, learning rate 2e-5, batch sizes 8/16, two epochs, weight decay 0.01.
- Validation F1 selects the best epoch. The test split is reserved for final evaluation.
- Baseline regularization is selected on validation F1; final baseline is refit on train + validation before test evaluation.
- Model notebooks report accuracy, precision, recall, F1, confusion matrix, training time, inference time, and saved model size.
- For binary precision, recall, and F1, `FAKE` (`label=0`) is treated as the positive class; per-class results are also shown in the classification report.
- LIME explanations and misclassified examples are generated from the held-out test set for interpretation only.

## Bonus: API and live front end

`api/app.py` provides `GET /health`, `GET /models`, and `POST /predict`. `api/static/index.html` is a small browser app that sends a prediction after typing pauses, and displays FAKE/REAL probabilities. All six model choices were exercised locally; the default model is ELECTRA small. Follow [api/README.md](api/README.md) to download the saved model folders from Drive, install requirements, and run the service locally. The API requires the fine-tuned model files; they are not bundled into this repository. Its prediction is a classifier output, not a fact check.

## Repository layout

```text
Fake_News_Detection_ISOT/
  data/                 Supplied archive (upload it to Drive; do not commit it)
  api/                  FastAPI backend and live browser interface
  DRIVE_UPDATE_GUIDE.md Instructions for updating existing Drive notebooks safely
  docs/                 Documentation and chart-generation script
  models/               Fine-tuned checkpoints (generated in Colab)
  notebooks/            Baseline, six model, comparison, metrics-recheck, and quantization notebooks
  requirements.txt      Python dependencies
  results/              Comparison CSV and charts
    figures/            Test performance and efficiency charts (SVG)
  README.md
```

## Saved model checkpoints

The fine-tuned model checkpoints are available in the project's shared Google Drive `models` folder: [Download the saved models](https://drive.google.com/drive/folders/1Cr_72scwjlNWisD6Foiemf2j2N8_6KYO?usp=sharing).

## Team roles

Each member is responsible for explaining one transformer model, its notebook cells, key functions, training and test outputs. The additional study topics are distributed as follows.

| Team member | Model | Notebook | Additional responsibility |
|---|---|---|---|
| عبد العزيز | DistilBERT | `01_distilbert_base_uncased.ipynb` | `00_data_and_baseline.ipynb` — project overview, ISOT data cleaning, splitting, TF-IDF + Logistic Regression; explain DistilBERT and LIME. |
| عمر أحمد | BERT | `02_bert_base_uncased.ipynb` | `08_recheck_test_metrics.ipynb` — explain metric recalculation, FAKE as the positive class, and evaluation consistency. |
| عبد الرحمن | RoBERTa | `03_roberta_base.ipynb` | Analyze the model's confusion matrix and misclassified examples; explain differences from BERT. |
| عمر | ALBERT | `04_albert_base_v2.ipynb` | `07_final_model_comparison.ipynb` — explain the final comparison table and F1, inference time, and model size charts. |
| عمر خالد | ELECTRA | `05_electra_small_discriminator.ipynb` | `09_electra_dynamic_quantization.ipynb` — explain FP32 versus INT8 and compare accuracy, speed, and size. |
| عبد الله | DeBERTa | `06_deberta_v3_small.ipynb` | Analyze DeBERTa's test results and errors, compare its performance with the other models, and review the optional Kaggle notebook. |

Notebook names in the table are relative to `notebooks/`. Each member should be able to explain the tokenizer, training settings, key functions, evaluation metrics, confusion matrix, saved outputs, and the limitations of the model. The API and browser interface remain part of the repository and are outside this study allocation.

## Bonus status and limits

The repository includes the quantization notebook and API/front-end source. These bonuses are demonstrated only after running the quantization notebook and launching the API with the saved checkpoints. The API and interface are local demonstration tools; deploying them publicly is outside this setup. LoRA is not implemented because the dynamic quantization bonus covers the optional compression category.
