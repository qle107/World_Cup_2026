# Convenience targets. On Windows without `make`, run the python commands directly
# (see README.md "Quickstart").

.PHONY: install run data train backtest simulate dashboard landing test clean

install:
	pip install -e .

run:
	python main.py

data:
	python scripts/run_pipeline.py --stage ingest

train:
	python scripts/run_pipeline.py --stage all

backtest:
	python scripts/backtest.py

simulate:
	python scripts/simulate_wc2026.py --sims 10000

dashboard:
	streamlit run app/dashboard.py

landing:  # refresh the landing data assets: fixture.json + title.json
	python scripts/build_landing_fixture.py

test:
	pytest

clean:
	rm -rf data/raw/* data/processed/* models/*.pkl outputs/*
