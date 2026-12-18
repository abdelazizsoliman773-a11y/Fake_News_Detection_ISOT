# Results

- `final_model_comparison.csv` contains the held-out test metrics and recorded efficiency values for the baseline and six transformer models.
- `figures/test_performance.svg` compares test accuracy and FAKE-class F1.
- `figures/efficiency_tradeoffs.svg` compares training time, inference latency, and saved model size.
- `electra_dynamic_int8_metrics.json` records the ELECTRA original-vs-INT8 CPU comparison.
- The quantized `electra_dynamic_int8_state_dict.pt` is retained in the shared Drive results folder and excluded from GitHub to keep model binaries out of the repository.
- The original per-model metric JSON files are produced in Google Drive by the notebooks. Keep those files with the project when preparing the GitHub repository if permitted by the course workflow.

The charts can be regenerated from the CSV with `python docs/generate_comparison_charts.py`.
