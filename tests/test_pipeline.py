import unittest
import numpy as np
from iris_pipeline import (assess_quality, blur, fixture, localize, normalize,
                           process_frame, select_frame, toy_segment)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.image, self.valid, self.pupil, self.outer = fixture()

    def test_focus_decreases_under_blur(self):
        self.assertGreater(assess_quality(self.image).focus,
                           assess_quality(blur(self.image)).focus)

    def test_clipped_frame_rejected(self):
        r = process_frame(0, np.ones_like(self.image), self.valid)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason, "clipping")

    def test_geometry_matches_fixture(self):
        p, o = localize(toy_segment(self.image, self.valid))
        for found, truth in ((p, self.pupil), (o, self.outer)):
            self.assertLess(np.hypot(found.x-truth.x, found.y-truth.y), 1.)
            self.assertLess(abs(found.r-truth.r), 1.)

    def test_usable_mask_excludes_occlusion(self):
        invalid = self.valid.copy()
        invalid[:, :56] = False
        r = process_frame(0, self.image, invalid)
        self.assertFalse(r.accepted)
        self.assertEqual(r.reason, "occlusion")
        self.assertLess(r.usable_fraction, .65)

    def test_polar_shape_and_mask(self):
        valid = self.valid.copy()
        valid[:, :56] = False
        seg = toy_segment(self.image, valid)
        p, o = localize(seg)
        a, mask = normalize(self.image, seg, p, o)
        self.assertEqual(a.shape, (16, 64))
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())
        self.assertTrue((a[~mask] == 0).all())

    def test_invalid_array(self):
        with self.assertRaises(ValueError):
            assess_quality(np.array([[np.nan]]))
        with self.assertRaises(ValueError):
            assess_quality(np.full((8, 8), np.nan))

    def test_invalid_mask(self):
        with self.assertRaises(ValueError):
            toy_segment(self.image, np.zeros_like(self.image))

    def test_best_frame_and_empty(self):
        low = process_frame(0, blur(self.image), self.valid)
        good = process_frame(1, self.image, self.valid)
        self.assertTrue(good.accepted)
        self.assertEqual(select_frame([low, good]).index, 1)
        self.assertIsNone(select_frame([]))
        self.assertEqual(good.pad_status, "NOT_EVALUATED")


if __name__ == "__main__":
    unittest.main()
