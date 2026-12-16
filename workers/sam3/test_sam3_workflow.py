import json
import unittest

import sam3_workflow as sam3


def params(**overrides):
    return {"prompt": "", "threshold": 0.5, "max_objects": 4, **overrides}


class PromptTests(unittest.TestCase):
    def test_reads_boxes_and_points_from_the_entry(self):
        entry = {"boxes": [{"x": 1, "y": 2, "w": 30, "h": 40}], "points": [{"x": 5, "y": 6, "positive": True}, {"x": 7, "y": 8, "positive": False}]}
        prompts = sam3.prompts(params(prompt="cat"), entry, (100, 100))
        self.assertEqual(sam3.Prompts("cat", [(1, 2, 30, 40)], [(5, 6)], [(7, 8)]), prompts)

    def test_needs_some_prompt(self):
        with self.assertRaisesRegex(ValueError, "text, a box or a point"):
            sam3.prompts(params(prompt="  "), {}, (100, 100))

    def test_rejects_bad_or_outside_shapes(self):
        for entry in ({"boxes": [{"x": 90, "y": 0, "w": 20, "h": 10}]}, {"boxes": [{"x": 0, "y": 0, "w": 0, "h": 10}]},
                      {"boxes": [{"x": 0.5, "y": 0, "w": 10, "h": 10}]}, {"boxes": "x"},
                      {"points": [{"x": 100, "y": 0, "positive": True}]}, {"points": [{"x": 1, "y": 1, "positive": "yes"}]},
                      {"points": [{"x": 1, "y": 1, "positive": True}] * (sam3.MAX_POINTS + 1)}):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                sam3.prompts(params(), entry, (100, 100))


class ImageTests(unittest.TestCase):
    def test_text_graph(self):
        workflow = sam3.build_image(params(prompt="curtain, flag:3", threshold=0.4), sam3.Prompts("curtain, flag:3", [], [], []),
                                    "lab/7/in.png", 7)
        self.assertEqual({"ckpt_name": sam3.MODEL}, workflow["1"]["inputs"])
        self.assertEqual({"text": "curtain, flag:3", "clip": ["1", 1]}, workflow["3"]["inputs"])
        detect = workflow["4"]["inputs"]
        self.assertEqual("SAM3_Detect", workflow["4"]["class_type"])
        self.assertEqual({"model": ["1", 0], "image": ["2", 0], "conditioning": ["3", 0], "threshold": 0.4,
                          "refine_iterations": 2, "individual_masks": False}, detect)
        self.assertEqual({"images": ["5", 0], "filename_prefix": "lab/7/mask"}, workflow["6"]["inputs"])

    def test_boxes_and_points(self):
        workflow = sam3.build_image(params(), sam3.Prompts("", [(1, 2, 30, 40)], [(5, 6)], [(7, 8)]), "lab/7/in.png", 7)
        detect = workflow["4"]["inputs"]
        self.assertNotIn("3", workflow)
        self.assertNotIn("conditioning", detect)
        self.assertEqual({"__value__": [{"x": 1, "y": 2, "width": 30, "height": 40}]}, detect["bboxes"])
        self.assertEqual([{"x": 5, "y": 6}], json.loads(detect["positive_coords"]))
        self.assertEqual([{"x": 7, "y": 8}], json.loads(detect["negative_coords"]))


class VideoTests(unittest.TestCase):
    def test_text_tracks_every_frame(self):
        workflow = sam3.build_video(params(prompt="flag", max_objects=8), sam3.Prompts("flag", [], [], []), "lab/7/small.mp4", 0.5, 7)
        self.assertEqual({"file": "lab/7/small.mp4"}, workflow["2"]["inputs"])
        track = workflow["9"]["inputs"]
        self.assertEqual({"images": ["7", 0], "model": ["1", 0], "conditioning": ["3", 0], "detection_threshold": 0.5,
                          "max_objects": 8, "detect_interval": 1}, track)
        self.assertNotIn("4", workflow)
        self.assertEqual({"mask": ["10", 0]}, workflow["5"]["inputs"])

    def test_boxes_and_points_start_the_tracks_on_the_first_frame_at_the_tracking_size(self):
        workflow = sam3.build_video(params(prompt="flag"), sam3.Prompts("flag", [(10, 20, 30, 40)], [(50, 60)], []),
                                    "lab/7/small.mp4", 0.5, 7)
        self.assertEqual({"image": ["7", 0], "batch_index": 0, "length": 1}, workflow["8"]["inputs"])
        detect = workflow["4"]["inputs"]
        self.assertEqual(["8", 0], detect["image"])
        self.assertNotIn("conditioning", detect)  # text finds objects while tracking
        self.assertTrue(detect["individual_masks"])
        self.assertEqual({"__value__": [{"x": 5, "y": 10, "width": 15, "height": 20}]}, detect["bboxes"])
        self.assertEqual([{"x": 25, "y": 30}], json.loads(detect["positive_coords"]))
        self.assertEqual(["4", 0], workflow["9"]["inputs"]["initial_mask"])
        self.assertEqual(["3", 0], workflow["9"]["inputs"]["conditioning"])


if __name__ == "__main__":
    unittest.main()
