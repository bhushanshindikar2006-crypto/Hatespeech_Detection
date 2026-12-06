.PHONY: help install train test run docker-build docker-run clean

help:
	@echo "Available commands:"
	@echo "  install      Install dependencies"
	@echo "  train        Train the model"
	@echo "  test         Run tests"
	@echo "  run          Run Flask app"
	@echo "  docker-build Build Docker image"
	@echo "  docker-run   Run Docker container"
	@echo "  clean        Clean cache files"

install:
	pip install -r requirements.txt
	python -m nltk.downloader punkt stopwords wordnet
	python -m spacy download en_core_web_sm

train:
	python src/model/train.py

test:
	pytest tests/ -v --cov=src --cov-report=html

run:
	python app.py

docker-build:
	docker-compose build

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

clean:
	python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; [p.unlink(missing_ok=True) for ext in ('*.pyc','*.pyo','*.pyd','.coverage') for p in pathlib.Path('.').rglob(ext)]; [shutil.rmtree(p, ignore_errors=True) for d in ('htmlcov','build','dist','*.egg-info') for p in pathlib.Path('.').glob(d)]"

.PHONY: lint
lint:
	flake8 src/ tests/
	black --check src/ tests/

.PHONY: format
format:
	black src/ tests/