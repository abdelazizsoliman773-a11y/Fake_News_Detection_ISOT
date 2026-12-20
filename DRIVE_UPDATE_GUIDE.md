# Updating the Colab copies

The repository includes executed Colab notebooks 00–06 with saved outputs. The latest saved DeBERTa run is included as notebook 06. Test metric summaries in notebooks 01–05 use FAKE as the positive class, calculated from the saved confusion matrices.

## Preserve future executed notebooks

1. Open each completed notebook in Google Drive and confirm its saved outputs are visible.
2. Use **File → Download → Download .ipynb** in Colab.
3. Back up the existing file before replacing its matching numbered notebook in `notebooks/`.
4. Save the updated comparison notebook as `07_final_model_comparison.ipynb` after checking its seven-row table and parameter counts.

## Rebuild the comparison

Notebook 07 reads `results/final_model_comparison.csv` locally. When the seven metric JSON files and saved checkpoints are available in `MyDrive/FakeNewsProject`, it rebuilds the CSV from them. The baseline also requires `baseline_tfidf_logreg.joblib` in `results/`. The FAKE class is label 0 for precision, recall and F1.

Notebook 08 rechecks the saved checkpoints without training. Use the saved DeBERTa SentencePiece tokenizer. Review the actual predictions before updating metrics. Notebook 09 measures the separate ELECTRA INT8 experiment.

## Publish the update

Review `git status` and the changed files. Commit the notebooks, README and results CSV and figures. Keep raw datasets, checkpoint weights and binary artifacts outside GitHub as described in `.gitignore`.
