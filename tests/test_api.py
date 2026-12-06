"""
API endpoint and security tests.
"""

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import app as app_module
from app import app


class TestAPI(unittest.TestCase):
    """Test cases for Flask routes, API endpoints, and security controls."""

    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_page_and_static_assets(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn('js/script.js', body)
        self.assertNotIn('js/main.js', body)

        self.assertEqual(self.client.get('/static/css/style.css').status_code, 200)
        self.assertEqual(self.client.get('/static/js/script.js').status_code, 200)

    def test_health_and_stats(self):
        health = self.client.get('/health')
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()['status'], 'healthy')

        stats = self.client.get('/stats')
        self.assertEqual(stats.status_code, 200)
        self.assertTrue(stats.get_json()['success'])

    def test_api_analyze_and_validation(self):
        res = self.client.post(
            '/api/analyze',
            data=json.dumps({'text': 'I love sunny days!', 'severity': 'medium'}),
            content_type='application/json',
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertTrue(payload['success'])
        self.assertEqual(payload['data']['overall_class'], 'Neutral')

        bad = self.client.post(
            '/api/analyze',
            data=json.dumps({'text': '   '}),
            content_type='application/json',
        )
        self.assertEqual(bad.status_code, 400)

    def test_api_batch(self):
        res = self.client.post(
            '/api/batch',
            data=json.dumps({'texts': ['Hello friend!', 'You are an idiot'], 'severity': 'soft'}),
            content_type='application/json',
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload['count'], 2)

        bad = self.client.post(
            '/api/batch',
            data=json.dumps({'texts': 'not-a-list'}),
            content_type='application/json',
        )
        self.assertEqual(bad.status_code, 400)

    def test_analyze_form_and_xss_safe_template(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cache = Path(tmpdir) / 'cache'
            tmp_plots = Path(tmpdir) / 'plots'
            tmp_cache.mkdir()
            tmp_plots.mkdir()
            with patch.object(app_module, 'CACHE_DIR', tmp_cache), patch.object(app_module, 'PLOTS_DIR', tmp_plots):
                res = self.client.post(
                    '/analyze',
                    data={
                        'text': 'You idiot! `alert(1)` ${7*7}',
                        'severity': 'soft',
                        'lemmatize': 'on',
                        'show_confidence': 'on',
                        'generate_viz': 'on',
                    },
                )
                self.assertEqual(res.status_code, 200)
                html = res.get_data(as_text=True)
                self.assertIn('silly person!', html)
                self.assertIn('const ANALYSIS_RESULTS =', html)
                png_files = list(tmp_plots.glob('*.png'))
                self.assertEqual(len(png_files), 2)
                dl = self.client.get(f'/download/{png_files[0].name}')
                self.assertEqual(dl.status_code, 200)
                dl.close()

    def test_analyze_txt_and_docx_upload(self):
        import docx
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cache = Path(tmpdir) / 'cache'
            tmp_plots = Path(tmpdir) / 'plots'
            tmp_cache.mkdir()
            tmp_plots.mkdir()
            docx_buf = io.BytesIO()
            d = docx.Document()
            d.add_paragraph('I really enjoyed the sunny afternoon!')
            d.save(docx_buf)
            docx_buf.seek(0)

            with patch.object(app_module, 'CACHE_DIR', tmp_cache), patch.object(app_module, 'PLOTS_DIR', tmp_plots):
                txt_res = self.client.post(
                    '/analyze',
                    data={'file': (io.BytesIO(b'Have a wonderful day!'), 'sample.txt')},
                    content_type='multipart/form-data',
                )
                self.assertEqual(txt_res.status_code, 200)
                self.assertIn('Neutral', txt_res.get_data(as_text=True))

                docx_res = self.client.post(
                    '/analyze',
                    data={'file': (docx_buf, 'sample.docx')},
                    content_type='multipart/form-data',
                )
                self.assertEqual(docx_res.status_code, 200)
                self.assertIn('Neutral', docx_res.get_data(as_text=True))

    def test_security_download_path_traversal_blocked(self):
        self.assertEqual(self.client.get('/download/.env').status_code, 404)
        self.assertEqual(self.client.get('/download/../../app.py').status_code, 404)

    def test_security_ssrf_and_invalid_upload_blocked(self):
        ssrf_local = self.client.post(
            '/analyze',
            data={'url': 'http://127.0.0.1:5000/health'},
        )
        self.assertEqual(ssrf_local.status_code, 400)

        ssrf_scheme = self.client.post(
            '/analyze',
            data={'url': 'file:///etc/passwd'},
        )
        self.assertEqual(ssrf_scheme.status_code, 400)

        bad_ext = self.client.post(
            '/analyze',
            data={'file': (io.BytesIO(b'MZ'), 'payload.exe')},
            content_type='multipart/form-data',
        )
        self.assertEqual(bad_ext.status_code, 400)

    def test_export_formats(self):
        sample = {
            'results': {
                'overall_class': 'Neutral',
                'overall_confidence': 0.95,
                'severity': 'Low',
                'cleaned_text': 'hello',
                'sentence_results': [{'text': 'hello', 'class': 'Neutral', 'confidence': 0.95}],
            }
        }
        for fmt in ('json', 'csv', 'txt'):
            res = self.client.post(
                f'/export/{fmt}',
                data=json.dumps(sample),
                content_type='application/json',
            )
            self.assertEqual(res.status_code, 200)

        bad_fmt = self.client.post(
            '/export/xml',
            data=json.dumps(sample),
            content_type='application/json',
        )
        self.assertEqual(bad_fmt.status_code, 400)


if __name__ == '__main__':
    unittest.main()
