.PHONY: sync data data-test calibration test clean-data eda

sync:
	uv sync

data:
	uv run python -m generator.run

data-test:
	uv run python -m generator.run --users 20000 --seed 7 --data-dir data_test --truth-dir data_test/ground_truth

calibration:
	uv run python -m calibration.olist

test:
	uv run pytest -q

clean-data:
	rm -rf data data_test

eda:
	uv run jupyter nbconvert --to notebook --execute --inplace analysis/00_eda.ipynb
