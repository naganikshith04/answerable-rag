.PHONY: test eval serve web fake-eval

test:
	python -m pytest

fake-eval:
	python -m evals.run --fake

eval:
	python -m evals.build_dataset --seed 7
	python -m evals.run --split dev --models llama3.1:8b
	python -m evals.run --split test --models llama3.1:8b --freeze-from dev

serve:
	python -m uvicorn answerable_rag.api:create_app --factory --host 127.0.0.1 --port 8000

web:
	cd web && npm install && npm run dev
