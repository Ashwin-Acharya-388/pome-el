PY ?= python
export PYTHONPATH := src

install:
	pip install --break-system-packages -r requirements.txt

test:
	$(PY) -m pytest -q

demo:            # full pipeline on SYNTHETIC data (pipeline demo only, not findings)
	$(PY) -m asi_shapes.cli run-all --synthetic --n-per-year 6000

serve:
	$(PY) -m asi_shapes.cli serve

web:             # web app at http://127.0.0.1:8000/ (needs trained classifier + advisor)
	$(PY) -m asi_shapes.cli serve

real:            # after placing real ASI files in data/raw/<year>/
	$(PY) -m asi_shapes.cli inspect
	$(PY) -m asi_shapes.cli run-all

site:            ## build the React replay website (needs Node) and its data, then serve it
	PYTHONPATH=src python -m asi_shapes.cli replay
	cd frontend && npm install --no-audit --no-fund && npm run build
	PYTHONPATH=src python -m asi_shapes.cli serve
