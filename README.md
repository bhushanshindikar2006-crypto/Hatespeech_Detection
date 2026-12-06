# 🛡️ HateSpeech Detection System

An end-to-end deep learning system for detecting hate speech and offensive language, analyzing document severity, and sanitizing text content using Bi-LSTM neural networks.

## ✨ Features

- **Multi-format Input**: Direct text, `.txt`, `.pdf`, `.docx` uploads, or validated public URL import
- **Advanced NLP**: HTML unescaping, emoji-to-word conversion, lemmatization, optional stopword removal
- **Bi-LSTM Classifier**: 3-class prediction (`Hate`, `Offensive`, `Neutral`) trained on the Davidson dataset
- **Severity-based Sanitization**: `soft`, `medium`, and `strict` replacement modes preserving punctuation
- **Visualizations & Export**: Sentence-level confidence bar charts, distribution pie charts, and JSON/CSV/TXT export
- **REST API & Web UI**: Flask frontend plus `/api/analyze` and `/api/batch` endpoints
- **Docker Support**: Compose stack with Gunicorn, Redis, and Nginx

## 🚀 Quick Start

### Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet')]"
```

### Configuration

Copy `.env.example` to `.env` and set a strong `SECRET_KEY`:

```bash
cp .env.example .env
```

### Train the Model

```bash
python -m src.model.train
```

### Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### CLI Prediction

```bash
python -m src.model.predict "Your sample sentence here" --severity medium
```

### REST API Endpoints

- `GET /health` — Service health status
- `GET /stats` — Cache, plot, and model file metrics
- `POST /api/analyze` — JSON `{ "text": "...", "severity": "medium" }`
- `POST /api/batch` — JSON `{ "texts": ["..."], "severity": "soft" }`
- `POST /export/<format>` — Export analysis results (`json`, `csv`, `txt`)

### Run Tests

```bash
python -m pytest tests/ -v
```

### Docker Deployment

```bash
docker-compose build
docker-compose up -d
```
