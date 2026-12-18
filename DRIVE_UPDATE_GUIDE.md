# Apply the fixes to the Google Drive copies

This source bundle does not contain Colab outputs, fine-tuned model weights, or the raw dataset archive. Keep the already-run Drive notebooks and their outputs. Do not replace them wholesale with these source notebooks.

## First: stabilize and retrain DeBERTa only

1. In Drive, open a copy of `06_deberta_v3_small_done.ipynb` and use **File → Save a copy in Drive** as a backup before editing.
2. In the setup/training cell, keep the tokenizer line as `tokenizer=AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)`; remove `force_download=True` if present.
3. In `TrainingArguments`, change `fp16=torch.cuda.is_available()` to `fp16=False`.
4. If an earlier setup cell contains `shutil.rmtree(...)` deleting the DeBERTa Hugging Face cache, remove that one line. It forces a fresh download every run.
5. Run the DeBERTa notebook from the top through the final save cell. This retrains DeBERTa only and updates its saved model/metrics. Do not rerun the other five training notebooks.

## Correct metrics for all six without retraining

1. Upload `notebooks/08_recheck_test_metrics.ipynb` to the Google Drive `FakeNewsProject/notebooks` folder and open it in Colab.
2. Confirm Colab is signed into the account whose Drive contains `FakeNewsProject`, and that all six model folders and `splits/test.csv` are present there.
3. Run the notebook top-to-bottom. It reloads saved models, recomputes test metrics with FAKE (`label=0`) as the positive class, updates each model's metric JSON, and prints up to five false positives and five false negatives per model. It does not train.
4. Open `07_final_model_comparison.ipynb` and run all its cells. Confirm the new table is correct, then confirm the regenerated CSV and charts appear in `results/`.

## Remaining bonus demonstrations

- Upload and run `notebooks/09_electra_dynamic_quantization.ipynb` for the quantization bonus. It writes a separate INT8 state-dict artifact and metrics JSON; it does not replace the original ELECTRA model.
- Use `api/app.py` and `api/static/index.html` for the FastAPI and live front-end bonuses. Follow `api/README.md`. The API needs the saved checkpoint folders downloaded from Drive into `models/`; no model weights are included in this source bundle.

## Other source corrections included

- All six official model notebook test metric cells explicitly use `pos_label=0`, and confusion matrices use fixed `[0, 1]` class order.
- Model error-analysis cells show false positives and false negatives separately, up to five examples of each when available. These are interpretation examples, not a requirement to produce exactly five.
- `00_data_and_baseline.ipynb` no longer contains a duplicate comparison section; final comparison belongs in notebook 07.
- Notebook 07 includes a written accuracy/size/speed trade-off discussion, and the README links its plots and LIME example.

After completing the Drive steps, save the notebooks so the corrected outputs are visible. The source edits alone do not change files in Google Drive.

Before the GitHub upload, copy the seven `*_metrics.json` files from Drive `results/` into the repository's `results/` folder alongside `final_model_comparison.csv` and the figures. The repository ignores the baseline `.joblib` and optional quantized `.pt` binary, but allows the small metrics JSON files to be committed.
