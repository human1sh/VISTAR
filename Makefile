.PHONY: test audit prepare baseline train evaluate onnx water-audit visualize all clean

test:
	pytest -q

audit:
	python main.py audit

prepare:
	python main.py prepare

baseline:
	python main.py train-baseline

train:
	python main.py train

evaluate:
	python main.py evaluate

onnx:
	python main.py export-onnx

water-audit:
	python main.py water-audit

visualize:
	python main.py visualize

all:
	python main.py run-all

clean:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" \) -exec rm -rf {} +
