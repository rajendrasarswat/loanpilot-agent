.PHONY: install test lint eval eval-llm retrieval serve train docker

install:      ; pip install -e ".[dev]"
test:         ; pytest -q
lint:         ; ruff check src tests eval
eval:         ; python eval/run_eval.py --provider mock --n 300
eval-llm:     ; python eval/run_eval.py --provider $${LLM_PROVIDER:-openai} --n 100 --workers 4
retrieval:    ; python eval/retrieval_eval.py
serve:        ; uvicorn loanpilot.api:app --reload --port 8000
train:        ; loanpilot train
docker:       ; docker compose up --build
