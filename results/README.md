# Results

- `final_model_comparison.csv` records held-out metrics, parameter counts, training time, inference time and saved size for the baseline and six transformers.
- `figures/test_performance.svg` and `figures/efficiency_tradeoffs.svg` show the comparison. Regenerate them with `python docs/generate_comparison_charts.py`.
- `figures/lime_distilbert_example.png` shows a local explanation of a misclassified test example.
- `electra_dynamic_int8_metrics.json` records the separate CPU quantization comparison. Its state dictionary is stored in Drive and excluded from GitHub.

Transformer parameter counts come from saved weight tensors. The baseline count includes IDF weights, logistic regression coefficients and intercept. Baseline training time includes validation selection of C and the final refit. The per-model metric JSON files and saved checkpoints are in the shared Drive project.
