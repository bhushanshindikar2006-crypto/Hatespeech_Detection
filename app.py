"""
Enhanced Flask Web Application for HateSpeech Detection
with caching, rate limiting, security validation, and error handling.
"""

from datetime import datetime, timedelta
import hashlib
from html.parser import HTMLParser
import ipaddress
import json
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlparse
import uuid

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_from_directory, session, make_response
from werkzeug.utils import secure_filename

try:
    from flask_caching import Cache
except ImportError:
    Cache = None

try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
except ImportError:
    Limiter = None
    get_remote_address = None

from src.model.predict import HateSpeechPredictor
from src.visualization.plotter import Plotter
from src.utils.file_handler import FileHandler

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or os.urandom(24)
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', 50 * 1024 * 1024))
app.config['CACHE_TYPE'] = os.getenv('CACHE_TYPE', 'SimpleCache')
if os.getenv('CACHE_REDIS_URL'):
    app.config['CACHE_REDIS_URL'] = os.getenv('CACHE_REDIS_URL')
app.config['CACHE_DEFAULT_TIMEOUT'] = int(os.getenv('CACHE_DEFAULT_TIMEOUT', 300))
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=1)

ALLOWED_UPLOAD_EXTENSIONS = {'.txt', '.pdf', '.docx'}
VALID_SEVERITIES = {'soft', 'medium', 'strict'}
MAX_URL_BYTES = 2 * 1024 * 1024  # 2 MB cap for URL fetching

# Initialize extensions gracefully
if Cache is not None:
    cache = Cache(app)
else:
    class _NoOpCache:
        def cached(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    cache = _NoOpCache()

if Limiter is not None and get_remote_address is not None:
    limiter = Limiter(
        app=app,
        key_func=get_remote_address,
        storage_uri=os.getenv('RATELIMIT_STORAGE_URI', 'memory://'),
    )
else:
    class _NoOpLimiter:
        def limit(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    limiter = _NoOpLimiter()

PLOTS_DIR = Path('static/plots').resolve()
CACHE_DIR = Path('static/cache').resolve()
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_predictor = None
_plotter = None
_state_lock = threading.Lock()


def get_predictor() -> HateSpeechPredictor:
    """Lazy load predictor once per process."""
    global _predictor
    if _predictor is None:
        with _state_lock:
            if _predictor is None:
                _predictor = HateSpeechPredictor()
    return _predictor


def get_plotter() -> Plotter:
    """Lazy load plotter once per process."""
    global _plotter
    if _plotter is None:
        with _state_lock:
            if _plotter is None:
                _plotter = Plotter()
    return _plotter


# ===== CACHE UTILITIES =====
def get_cache_key(text: str, severity: str, remove_stopwords: bool = False, lemmatize: bool = True) -> str:
    """Generate deterministic cache key from analysis parameters."""
    payload = json.dumps(
        {
            'text': text,
            'severity': severity,
            'remove_stopwords': bool(remove_stopwords),
            'lemmatize': bool(lemmatize),
        },
        sort_keys=True,
    ).encode('utf-8')
    return hashlib.md5(payload).hexdigest()


def save_to_cache(key: str, data: dict) -> None:
    """Save analysis results to JSON cache safely."""
    cache_path = CACHE_DIR / f"{key}.json"
    tmp_path = CACHE_DIR / f"{key}.{uuid.uuid4().hex}.tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    os.replace(tmp_path, cache_path)


def load_from_cache(key: str):
    """Load analysis results from JSON cache."""
    cache_path = CACHE_DIR / f"{key}.json"
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _ensure_visualizations(results: dict) -> dict:
    """Generate pie and bar charts if sentence results exist and images are missing."""
    if not results.get('sentence_results'):
        return results

    pie_rel = results.get('pie_chart')
    bar_rel = results.get('bar_chart')
    pie_exists = pie_rel and (PLOTS_DIR / Path(pie_rel).name).exists()
    bar_exists = bar_rel and (PLOTS_DIR / Path(bar_rel).name).exists()

    if pie_exists and bar_exists:
        return results

    plotter = get_plotter()
    plot_id = uuid.uuid4().hex
    pie_name = f'pie_{plot_id}.png'
    bar_name = f'bar_{plot_id}.png'

    plotter.plot_pie_chart(results['sentence_results'], str(PLOTS_DIR / pie_name))
    plotter.plot_confidence_bars(results['sentence_results'], str(PLOTS_DIR / bar_name))

    results['pie_chart'] = f'static/plots/{pie_name}'
    results['bar_chart'] = f'static/plots/{bar_name}'
    return results


# ===== ROUTES =====
@app.route('/')
def index():
    """Home page."""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
@limiter.limit("10 per minute")
def analyze():
    """Analyze text, uploaded file, or URL input."""
    try:
        start_time = time.time()

        text = request.form.get('text', '')
        severity_mode = request.form.get('severity', 'medium').lower()
        if severity_mode not in VALID_SEVERITIES:
            severity_mode = 'medium'

        remove_stopwords = request.form.get('remove_stopwords') == 'on'
        lemmatize = request.form.get('lemmatize') == 'on'
        show_confidence = request.form.get('show_confidence') == 'on'
        generate_viz = request.form.get('generate_viz') == 'on'

        if 'file' in request.files and request.files['file'].filename:
            uploaded = request.files['file']
            filename = secure_filename(uploaded.filename)
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTENSIONS:
                return jsonify({'error': f'Unsupported file type: {ext}. Allowed: txt, pdf, docx'}), 400

            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{uuid.uuid4()}_{filename}")
            uploaded.save(temp_path)
            try:
                file_text = FileHandler.read_file(temp_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

            if not file_text or not file_text.strip():
                return jsonify({'error': 'Uploaded file contains no readable text'}), 400
            text = file_text

        url = request.form.get('url', '').strip()
        if url and not text.strip():
            try:
                text = fetch_url_content(url)
            except ValueError as ve:
                return jsonify({'error': str(ve)}), 400

        if not text or not text.strip():
            return jsonify({'error': 'No text provided'}), 400

        cache_key = get_cache_key(text, severity_mode, remove_stopwords, lemmatize)
        cached_results = load_from_cache(cache_key)

        if cached_results:
            results = dict(cached_results)
        else:
            predictor = get_predictor()
            results = predictor.analyze(
                text,
                severity_mode=severity_mode,
                remove_stopwords=remove_stopwords,
                lemmatize=lemmatize,
            )
            results['analysis_time'] = datetime.now().isoformat()
            results['processing_time'] = time.time() - start_time

        results['options'] = {
            'remove_stopwords': remove_stopwords,
            'lemmatize': lemmatize,
            'show_confidence': show_confidence,
            'generate_viz': generate_viz,
            'severity_mode': severity_mode,
        }

        if generate_viz and results.get('sentence_results'):
            results = _ensure_visualizations(results)
        else:
            results.pop('pie_chart', None)
            results.pop('bar_chart', None)

        save_to_cache(cache_key, results)

        session['last_analysis'] = datetime.now().isoformat()
        session['analysis_count'] = session.get('analysis_count', 0) + 1

        return render_template('result.html', results=results)

    except Exception:
        app.logger.exception("Analysis error")
        return jsonify({'error': 'Internal server error during analysis'}), 500


@app.route('/api/analyze', methods=['POST'])
@limiter.limit("30 per minute")
def api_analyze():
    """REST API endpoint for single-text analysis."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Valid JSON object required'}), 400

        text = data.get('text', '')
        if not isinstance(text, str) or not text.strip():
            return jsonify({'error': 'Non-empty text string required'}), 400

        severity_mode = str(data.get('severity', 'medium')).lower()
        if severity_mode not in VALID_SEVERITIES:
            return jsonify({'error': 'Invalid severity mode. Use soft, medium, or strict'}), 400

        predictor = get_predictor()
        results = predictor.analyze(text, severity_mode=severity_mode)

        if 'sentence_results' in results:
            for sent in results['sentence_results']:
                if 'probabilities' in sent:
                    sent['probabilities'] = {
                        k: v for k, v in sorted(
                            sent['probabilities'].items(),
                            key=lambda x: x[1],
                            reverse=True,
                        )[:2]
                    }

        return jsonify({
            'success': True,
            'data': results,
            'metadata': {
                'api_version': '1.0',
                'timestamp': datetime.now().isoformat(),
            },
        })

    except Exception:
        app.logger.exception("API analyze error")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/batch', methods=['POST'])
@limiter.limit("10 per minute")
def api_batch_analyze():
    """Batch analysis API."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Valid JSON object required'}), 400

        texts = data.get('texts')
        if not isinstance(texts, list) or not texts:
            return jsonify({'error': 'Non-empty list of texts required'}), 400

        severity_mode = str(data.get('severity', 'medium')).lower()
        if severity_mode not in VALID_SEVERITIES:
            return jsonify({'error': 'Invalid severity mode. Use soft, medium, or strict'}), 400

        predictor = get_predictor()
        results = []

        for text in texts[:100]:
            text_str = str(text)
            result = predictor.analyze(text_str, severity_mode=severity_mode)
            results.append({
                'text': text_str[:100],
                'classification': result['overall_class'],
                'confidence': result['overall_confidence'],
                'severity': result['severity'],
            })

        return jsonify({
            'success': True,
            'count': len(results),
            'results': results,
        })

    except Exception:
        app.logger.exception("API batch error")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/download/<path:filename>')
def download_file(filename: str):
    """Download generated plot files safely (restricted to static/plots)."""
    safe_name = Path(filename).name
    if safe_name != filename or not (PLOTS_DIR / safe_name).is_file():
        return jsonify({'error': 'File not found'}), 404
    return send_from_directory(str(PLOTS_DIR), safe_name, as_attachment=True)


@app.route('/export/<format>', methods=['POST'])
def export_results(format: str):
    """Export analysis results in JSON, CSV, or TXT format."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Valid JSON object required'}), 400

        results = data.get('results', {})
        if not isinstance(results, dict):
            return jsonify({'error': 'Results must be a JSON object'}), 400

        if format == 'json':
            response = make_response(json.dumps(results, indent=2))
            response.headers['Content-Type'] = 'application/json'
            response.headers['Content-Disposition'] = 'attachment; filename=analysis.json'
            return response

        if format == 'csv':
            import csv
            from io import StringIO

            si = StringIO()
            cw = csv.writer(si)
            cw.writerow(['Sentence', 'Classification', 'Confidence'])
            for sent in results.get('sentence_results', []):
                cw.writerow([sent.get('text', ''), sent.get('class', ''), sent.get('confidence', 0)])

            response = make_response(si.getvalue())
            response.headers['Content-Type'] = 'text/csv; charset=utf-8'
            response.headers['Content-Disposition'] = 'attachment; filename=analysis.csv'
            return response

        if format == 'txt':
            text = (
                "Hate Speech Analysis Results\n"
                f"{'=' * 40}\n\n"
                f"Overall Classification: {results.get('overall_class', 'N/A')}\n"
                f"Confidence: {float(results.get('overall_confidence', 0)) * 100:.1f}%\n"
                f"Severity: {results.get('severity', 'N/A')}\n\n"
                f"Cleaned Text:\n{results.get('cleaned_text', 'N/A')}\n\n"
                f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            response = make_response(text)
            response.headers['Content-Type'] = 'text/plain; charset=utf-8'
            response.headers['Content-Disposition'] = 'attachment; filename=analysis.txt'
            return response

        return jsonify({'error': 'Unsupported format'}), 400

    except Exception:
        app.logger.exception("Export error")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/stats')
@cache.cached(timeout=60)
def get_stats():
    """Get system statistics."""
    try:
        cache_files = len(os.listdir(CACHE_DIR))
        plot_files = len(os.listdir(PLOTS_DIR))

        model_path = os.getenv('MODEL_SAVE_PATH', 'models/hatespeech_model.h5')
        model_exists = os.path.exists(model_path)
        model_size = os.path.getsize(model_path) / (1024 * 1024) if model_exists else 0

        return jsonify({
            'success': True,
            'stats': {
                'cached_analyses': cache_files,
                'generated_plots': plot_files,
                'model_loaded': model_exists,
                'model_size_mb': round(model_size, 2),
                'uptime': '24/7',
                'api_version': '1.0',
            },
        })

    except Exception:
        app.logger.exception("Stats error")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0',
    })


@app.errorhandler(404)
def not_found_error(error):
    return jsonify({'error': 'Resource not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


@app.errorhandler(429)
def ratelimit_error(error):
    return jsonify({'error': 'Rate limit exceeded'}), 429


# ===== UTILITY FUNCTIONS =====
class _VisibleTextParser(HTMLParser):
    """Fallback HTML text extractor when BeautifulSoup is unavailable."""

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {'script', 'style', 'noscript'}:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag.lower() in {'script', 'style', 'noscript'} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self.chunks.append(stripped)


def _validate_public_url(url: str) -> str:
    """Validate URL scheme and verify resolved IPs are public (SSRF protection)."""
    parsed = urlparse(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
        raise ValueError('URL must use http or https with a valid hostname')

    hostname = parsed.hostname
    if hostname.lower() in {'localhost', 'localhost.localdomain'}:
        raise ValueError('Access to local addresses is not permitted')

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == 'https' else 80))
    except socket.gaierror as exc:
        raise ValueError(f'Could not resolve URL hostname: {hostname}') from exc

    for _, _, _, _, sockaddr in addr_info:
        ip_obj = ipaddress.ip_address(sockaddr[0])
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError('Access to private or internal network addresses is not permitted')

    return url


def _extract_html_text(html_body: str) -> str:
    """Extract readable text from HTML."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html_body, 'html.parser')
        for tag in soup(['script', 'style', 'noscript']):
            tag.decompose()
        lines = (line.strip() for line in soup.get_text().splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split('  '))
        return ' '.join(chunk for chunk in chunks if chunk)
    except ImportError:
        parser = _VisibleTextParser()
        parser.feed(html_body)
        return ' '.join(parser.chunks)


def fetch_url_content(url: str) -> str:
    """Fetch visible text content from a validated public HTTP(S) URL."""
    import requests

    _validate_public_url(url)
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; HateSpeechBot/1.0)'}

    with requests.get(
        url, headers=headers, timeout=10, stream=True, allow_redirects=False
    ) as response:
        if 300 <= response.status_code < 400:
            raise ValueError('Redirects are blocked for URL fetching')
        response.raise_for_status()

        content_chunks = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_URL_BYTES:
                raise ValueError('Remote document exceeds maximum allowed size (2 MB)')
            content_chunks.append(chunk)

        encoding = response.encoding or 'utf-8'
        html_body = b''.join(content_chunks).decode(encoding, errors='replace')

    return _extract_html_text(html_body)


# ===== BACKGROUND TASKS =====
def cleanup_cache() -> None:
    """Background task to clean up old cache files and plots."""
    while True:
        try:
            now = time.time()
            for filename in os.listdir(CACHE_DIR):
                filepath = CACHE_DIR / filename
                if filepath.is_file() and filepath.stat().st_mtime < now - 3600:
                    filepath.unlink(missing_ok=True)

            for filename in os.listdir(PLOTS_DIR):
                filepath = PLOTS_DIR / filename
                if (
                    filepath.is_file()
                    and filename.startswith(('pie_', 'bar_'))
                    and filepath.stat().st_mtime < now - 3600
                ):
                    filepath.unlink(missing_ok=True)
        except Exception as e:
            app.logger.error(f"Cache cleanup error: {e}")

        time.sleep(3600)


cleanup_thread = threading.Thread(target=cleanup_cache, daemon=True)
cleanup_thread.start()


def main() -> None:
    """Run the Flask application."""
    debug = os.getenv('DEBUG', 'False').lower() in {'true', '1', 'yes'}
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    app.run(debug=debug, host=host, port=port, threaded=True)


if __name__ == '__main__':
    main()
