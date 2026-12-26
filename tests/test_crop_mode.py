import unittest
from unittest.mock import patch

import torch
from PIL import Image

from src import app


class CropModeTests(unittest.TestCase):
    def setUp(self):
        self.photo = Image.new("RGB", (224, 224))
        self.general = next(iter(app.MODELS))
        self.tomato = next(k for k, v in app.MODELS.items() if v["num_classes"] == 10)
        # Use fixed logits instead of depending on local checkpoint files.
        # None of the potato labels is among the first five overall.
        logits = torch.zeros(38)
        logits[:5] = 3
        logits[4] = 3.5  # Keep the winning score above the abstention floor.
        logits[21] = 1
        logits[28] = 1
        self.model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),
                                         torch.nn.Flatten(), torch.nn.Linear(3, 38))
        with torch.no_grad():
            self.model[-1].weight.zero_()
            self.model[-1].bias.copy_(logits)
        self.expected = torch.softmax(logits, dim=0)[21].item()

    def diagnose(self, *args):
        # This suite exercises ranking after the photo has passed screening.
        with patch.object(app, "screen_photo", return_value=None), \
             patch.object(app, "get_model", return_value=(self.model, "cpu", app.CLASS_NAMES_38)):
            return app.diagnose(self.photo, self.general, *args)

    def test_automatic_keeps_original_candidates(self):
        labels, _ = self.diagnose()
        self.assertEqual(len(labels), 5)
        self.assertIn("蓝莓（健康）", labels)

    def test_crop_is_selected_before_top_five_without_inflating_scores(self):
        labels, _ = self.diagnose("马铃薯")
        self.assertEqual(set(labels), {"马铃薯早疫病", "马铃薯晚疫病", "马铃薯（健康）"})
        self.assertEqual(next(iter(labels)), "马铃薯晚疫病")
        self.assertAlmostEqual(labels["马铃薯晚疫病"], self.expected)

    def test_tomato_filter_caps_at_five(self):
        labels, _ = self.diagnose("番茄")
        self.assertEqual(len(labels), 5)
        self.assertTrue(all(label.startswith("番茄") for label in labels))

    def test_single_class_crops_do_not_give_automatic_diagnoses(self):
        for crop in ("蓝莓", "大豆", "覆盆子", "南瓜", "柑橘"):
            with self.subTest(crop=crop):
                labels, message = self.diagnose(crop)
                self.assertIsNone(labels)
                self.assertIn(crop, message)

    def test_incompatible_tomato_model_does_not_return_tomato_results(self):
        labels, message = app.diagnose(self.photo, self.tomato, "苹果")
        self.assertIsNone(labels)
        self.assertIn("番茄", message)

    def test_clearing_photo_clears_results(self):
        labels, _ = app.diagnose(None, self.general)
        self.assertIsNone(labels)
