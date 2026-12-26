import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from src import app, site_api


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.model = next(iter(app.MODELS))
        self.client = TestClient(site_api.create_site(app.MODELS, app.CROPS, app.diagnose_web))

    def test_library_covers_all_models_and_sources(self):
        catalog = self.client.get('/api/library').json()
        items = catalog['items']
        self.assertEqual({i['name'] for i in items}, set(app.CHINESE_LABELS.values()))
        self.assertEqual(len(items), 38)
        self.assertEqual({i['crop'] for i in items}, set(app.CROPS))
        self.assertEqual(catalog['models'][0], self.model)
        for item in items:
            self.assertTrue(item['symptoms'] and item['compare'])
            self.assertEqual(self.client.get(item['photo']).status_code, 200)
            if '（健康）' not in item['name']:
                self.assertTrue(item['source'].startswith('https://'))

    def test_blank_photo_has_no_candidates_or_heatmap(self):
        buf = io.BytesIO()
        Image.new('RGB', (512, 512)).save(buf, 'PNG')
        result = self.client.post('/api/diagnose', data=dict(model=self.model, crop=app.AUTO),
                                  files={'image': ('test.png', buf.getvalue(), 'image/png')})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['scores'], {})
        self.assertIsNone(result.json()['maps'])
        self.assertIn('暂不判断', result.json()['message'])

    def test_invalid_input_cannot_trigger_inference(self):
        for model, crop in [(self.model, app.AUTO), ('unknown', '桃'), (self.model, '未知')]:
            r = self.client.post('/api/diagnose', data=dict(model=model, crop=crop),
                                 files={'image': ('fake.png', b'not a picture', 'image/png')})
            self.assertEqual(r.status_code, 400)
