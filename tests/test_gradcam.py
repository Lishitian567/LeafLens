import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src import app


class TwoRegions(torch.nn.Module):
    """Apple evidence on the left, tomato evidence on the right."""
    def forward_features(self, x):
        return x.new_tensor([[[[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]]])

    def classify_features(self, features):
        left, right = features.mean((2, 3)).unbind(1)
        scores = features.new_full((1, 38), -10.)
        scores[:, 0] = 6 * left
        scores[:, 28] = 4 * right
        return scores

    def forward(self, x):
        return self.classify_features(self.forward_features(x))


class GradCamTests(unittest.TestCase):
    def setUp(self):
        self.name = next(iter(app.MODELS))
        self.photo = Image.new("RGB", (510, 255), (50, 120, 70))

    def run_web(self, crop, model=None):
        with patch.object(app, "screen_photo", return_value=None), \
             patch.object(app, "get_model", return_value=(model or TwoRegions(), "cpu", app.CLASS_NAMES_38)):
            return app.diagnose_web(self.photo, self.name, crop, 55)

    def test_gradients_follow_the_displayed_crop_not_the_unfiltered_winner(self):
        auto = self.run_web(app.AUTO)
        tomato = self.run_web("番茄")
        self.assertEqual(next(iter(auto[0])), "苹果疮痂病")
        self.assertEqual(next(iter(tomato[0])), "番茄细菌性斑点病")
        for result, hot_x, cold_x in ((auto, 180, 330), (tomato, 330, 180)):
            heat = result[3]
            self.assertEqual(heat.size, self.photo.size)
            self.assertGreater(heat.getpixel((hot_x, 120))[0], 200)
            self.assertGreater(heat.getpixel((cold_x, 120))[2], 150)

    def test_overlay_preserves_the_unseen_border_and_zero_opacity(self):
        result = self.run_web(app.AUTO)
        original, heat, overlay, state = result[2:6]
        np.testing.assert_array_equal(app.blend_overlay(state, 0), original)
        np.testing.assert_array_equal(np.asarray(overlay)[:, :143], np.asarray(original)[:, :143])
        self.assertNotEqual(overlay.getpixel((180, 120)), original.getpixel((180, 120)))
        self.assertEqual(app.blend_overlay(state, 100).getpixel((180, 120)), heat.getpixel((180, 120)))

    def test_rejection_clears_images_and_slider_state(self):
        result = app.diagnose_web(self.photo, self.name, app.AUTO, 50)
        self.assertIsNone(result[0])
        self.assertEqual(result[2:6], (None,) * 4)
        self.assertIsNone(app.blend_overlay(None, 50))

    def test_no_fabricated_hotspot_for_uniform_evidence(self):
        class Flat(TwoRegions):
            def forward_features(self, x):
                return torch.ones((1, 2, 2, 2))
        result = self.run_web(app.AUTO, Flat())
        self.assertIn("苹果疮痂病", result[0])
        self.assertIsNone(result[3])
        self.assertIsNone(result[4])
