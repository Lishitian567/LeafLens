import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src import app
from src import photo_guard


class PhotoGuardTests(unittest.TestCase):
    def setUp(self):
        self.general = next(iter(app.MODELS))
        self.image = Image.effect_noise((224, 224), 60).convert("RGB")

    def test_blank_or_tiny_images_never_receive_a_disease(self):
        for photo in (Image.new("RGB", (224, 224), "green"), self.image.resize((20, 20))):
            with self.subTest(size=photo.size):
                with patch.object(app, "get_model", side_effect=AssertionError("invalid image reached classifier")):
                    labels, reason = app.diagnose(photo, self.general)
                self.assertIsNone(labels)
                self.assertTrue(reason)

    def test_unrelated_picture_blocked_even_in_crop_mode(self):
        with patch.object(app, "screen_photo", return_value="无法识别该图片"), \
             patch.object(app, "get_model", side_effect=AssertionError("unrelated image reached classifier")):
            labels, message = app.diagnose(self.image, self.general, "番茄")
        self.assertIsNone(labels)
        self.assertIn("无法识别", message)

    def classify(self, scores, crop=app.AUTO):
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),
                                    torch.nn.Flatten(), torch.nn.Linear(3, 38))
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].bias.fill_(-20)
            model[-1].bias[:len(scores)] = torch.tensor(scores).log()
        with patch.object(app, "screen_photo", return_value=None), \
             patch.object(app, "get_model", return_value=(model, "cpu", app.CLASS_NAMES_38)):
            return app.diagnose(self.image, self.general, crop)

    def test_no_name_when_all_scores_are_very_low(self):
        labels, message = self.classify([1] * 38)
        self.assertIsNone(labels)
        self.assertNotIn("苹果", message)

    def test_crop_choice_cannot_bypass_a_flat_distribution(self):
        labels, _ = self.classify([1] * 38, "番茄")
        self.assertIsNone(labels)

    def test_one_similar_example_does_not_override_distant_neighbors(self):
        bank = torch.tensor([[1., 0.]] + [[0., 1.]] * 5)
        with patch.object(photo_guard, "reference", return_value={"threshold": .5, "bank": bank}), \
             patch.object(photo_guard, "embed", return_value=torch.tensor([[1., 0.]])):
            self.assertIn("暂不识别", photo_guard.screen_photo(self.image))

    def test_no_name_when_selected_crop_has_negligible_support(self):
        labels, message = self.classify([0.99, 0.01], "番茄")
        self.assertIsNone(labels)
        self.assertIn("作物", message)

    def test_close_candidates_show_warning_and_keep_raw_scores(self):
        labels, message = self.classify([0.48, 0.46, 0.06])
        self.assertIn("置信度低", message)
        self.assertAlmostEqual(labels["苹果疮痂病"], 0.48, places=5)

    def test_clear_winner_does_not_show_warning(self):
        labels, message = self.classify([0.93, 0.07])
        self.assertNotIn("置信度低", message)
        self.assertEqual(next(iter(labels)), "苹果疮痂病")
