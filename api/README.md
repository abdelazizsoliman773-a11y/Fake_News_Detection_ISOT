# FastAPI and real-time demo

The API and browser page provide the FastAPI and real-time front-end bonus. The page sends a prediction request after the user pauses typing. It does not independently verify news claims.

## Prepare model files

The API loads local fine-tuned Hugging Face folders. Download the model folders from the project's shared Drive `FakeNewsProject/models/` folder and place them under this repository's `models/` folder, keeping their original names. The ELECTRA folder is required for the default startup model; download other folders only if you want them available in the model selector. DeBERTa's folder must include `spm.model`.

Expected layout:

```text
models/
  model_1_distilbert_base_uncased/
  model_2_bert_base_uncased/
  model_3_roberta_base/
  model_4_albert_base_v2/
  model_5_electra_small_discriminator/
  model_6_deberta_v3_small/
```

Alternatively, set `FAKENEWS_MODELS_DIR` to a directory containing those folders.

## Run locally

From the repository root:

```bash
python -m pip install -r requirements.txt
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the live text demo, <http://127.0.0.1:8000/docs> for interactive API documentation, and <http://127.0.0.1:8000/health> for service status. The default model is `electra-small`; other available model keys are listed by `/models`.

The service loads the default model once at startup and loads another selected model only when first requested. Running six transformer models concurrently can use substantial RAM. For a CPU-only laptop, use one request/model at a time and close the service when finished.

## Endpoints

- `GET /health`: service status and loaded model keys.
- `GET /models`: supported model keys and the default.
- `POST /predict`: JSON body such as `{"text":"Article text...","model":"electra-small"}`. The model field is optional.

The prediction response includes `label`, `confidence`, `fake_probability`, `real_probability`, and `model`.
