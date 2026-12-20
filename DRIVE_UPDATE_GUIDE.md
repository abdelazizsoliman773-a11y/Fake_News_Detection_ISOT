# Updating the Colab copies

The repository contains the source notebooks, the recorded comparison, and summaries of the saved checkpoint rechecks. Notebook 00 also retains its Colab outputs. The original training logs for notebooks 01–06 are in the executed Colab copies.

## Preserve the executed notebooks

1. Open each completed notebook in Google Drive and confirm its saved outputs are visible.
2. Use **File → Download → Download .ipynb** in Colab.
3. Copy each downloaded file into `notebooks/` using its matching number and name. The six model notebooks are 01 through 06. Keep a backup of the downloaded originals.
4. Save the updated comparison notebook as `07_final_model_comparison.ipynb` after running its comparison cell. Check that the table contains seven rows and the parameter counts.

## Rebuild the comparison

Notebook 07 reads `results/final_model_comparison.csv` locally. When the seven metric JSON files and saved checkpoints are available in `MyDrive/FakeNewsProject`, it rebuilds the CSV from them. The baseline also requires `baseline_tfidf_logreg.joblib` in `results/`. The FAKE class is label 0 for precision, recall and F1.

Notebook 08 rechecks the saved checkpoints without training. Use the saved DeBERTa SentencePiece tokenizer. Review the actual predictions before updating metrics. Notebook 09 measures the separate ELECTRA INT8 experiment.

## Publish the update

Review `git status` and the changed files. Commit the notebooks, README and results CSV and figures. Keep raw datasets, checkpoint weights and binary artifacts outside GitHub as described in `.gitignore`.
