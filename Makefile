.PHONY: sync history experiment data data-test calibration test clean-data eda economics

sync:
	uv sync

history:
	uv run python -m generator.run history

experiment:
	uv run python -m generator.run experiment --design experiment.json

data: experiment

data-test:
	uv run python -m generator.run experiment --design tests/fixtures/dev_design.json --seed 7 --data-dir data_test --truth-dir data_test/ground_truth --seal-doc ""

calibration:
	uv run python -m calibration.olist

test:
	uv run pytest -q

clean-data:
	rm -rf data data_test

eda:
	uv run jupyter nbconvert --to notebook --execute --inplace analysis/00_eda.ipynb

economics:
	uv run jupyter nbconvert --to notebook --execute --inplace analysis/01_unit_economics.ipynb
