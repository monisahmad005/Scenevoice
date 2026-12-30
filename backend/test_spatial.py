"""Unit tests for SceneVoice backend spatial logic and mock FastAPI endpoints."""

# Overview: Dependency-free unittest suite covering spatial geometry, tracking, caching,
# OCR cleanup, prompt grounding, heuristic depth, and mock FastAPI endpoint contracts.
# Runs with Python stdlib alone (no torch, cv2, or model weights needed).

import json
import os
import unittest

import spatial


class TestSpatialLogic(unittest.TestCase):
    """Verify pure-Python spatial, tracking, caching, and grounding invariants."""

    def test_class_thresholds_favor_hazards_over_clutter(self):
        # Negative CONF_DELTA boosts safety recall; positive delta suppresses indoor clutter.
        self.assertLess(spatial.class_threshold("car", 0.35), 0.35)
        self.assertLess(spatial.class_threshold("person", 0.35), 0.35)
        self.assertGreater(spatial.class_threshold("remote", 0.35), 0.40)
        self.assertGreater(spatial.class_threshold("book", 0.35), 0.40)

    def test_distance_and_clock_direction(self):
        # Pinhole distance must decrease for taller boxes, and cx maps onto 10..2 o'clock.
        close_person = spatial.estimate_position("person", [400, 50, 220, 510], 1024, 576)
        far_person = spatial.estimate_position("person", [10, 200, 40, 80], 1024, 576)
        self.assertLess(close_person["distance_m"], far_person["distance_m"])
        self.assertEqual(close_person["clock"], "12 o'clock")
        self.assertEqual(far_person["horizontal"], "left")
        self.assertEqual(far_person["clock"], "10 o'clock")

    def test_tracker_confirms_after_two_frames_and_detects_approach(self):
        # Verifies temporal consensus suppresses 1-frame noise except for close, confident hazards.
        tracker = spatial.SceneTracker(iou_threshold=0.25, confirm_frames=2)
        obj1 = {
            "label": "chair",
            "confidence": 0.7,
            "box": [200, 200, 120, 140],
            "position": {"horizontal": "left", "distance": "nearby", "distance_m": 4.2},
        }
        enriched1, events1 = tracker.update([obj1], now=0.0)
        self.assertFalse(enriched1[0]["confirmed"])
        self.assertEqual(events1, [])

        enriched2, events2 = tracker.update([obj1], now=1.0)
        self.assertTrue(enriched2[0]["confirmed"])
        self.assertEqual(events2[0]["type"], "new")

        # Immediate close hazard bypasses 2-frame wait
        car = {
            "label": "car",
            "confidence": 0.85,
            "box": [400, 180, 260, 240],
            "position": {"horizontal": "center", "distance": "close", "distance_m": 2.4},
        }
        en_car, ev_car = tracker.update([car], now=2.0)
        self.assertTrue(en_car[0]["confirmed"])
        self.assertEqual(ev_car[0]["type"], "new")

        # Approaching car triggers event
        car_closer = {
            "label": "car",
            "confidence": 0.88,
            "box": [370, 150, 320, 310],
            "position": {"horizontal": "center", "distance": "close", "distance_m": 1.3},
        }
        en_car2, ev_car2 = tracker.update([car_closer], now=3.0)
        self.assertTrue(en_car2[0]["approaching"])
        self.assertTrue(any(e["type"] == "approaching" for e in ev_car2))

    def test_tracker_zone_change_activity_and_departure(self):
        # Exercises the full track lifecycle: centroid re-association, zone cross, fall posture, expiry.
        tracker = spatial.SceneTracker(iou_threshold=0.25, confirm_frames=1, max_age_s=2.0)
        p_left = {
            "label": "person",
            "confidence": 0.9,
            "box": [60, 100, 120, 320],
            "position": {"horizontal": "left", "distance": "nearby", "distance_m": 3.0},
        }
        en1, ev1 = tracker.update([p_left], now=0.0)
        self.assertEqual(ev1[0]["type"], "new")
        tid = en1[0]["track_id"]

        # Person moves quickly to center (low IoU, matched via centroid fallback!)
        p_center = {
            "label": "person",
            "confidence": 0.9,
            "box": [220, 100, 120, 320],
            "position": {"horizontal": "center", "distance": "nearby", "distance_m": 3.0},
        }
        en2, ev2 = tracker.update([p_center], now=2.0)
        self.assertEqual(en2[0]["track_id"], tid)
        self.assertTrue(any(e["type"] == "zone_change" and e["from"] == "left" and e["to"] == "center" for e in ev2))

        # Person bends down / falls (horizontal aspect ratio >= 1.35)
        p_fallen = {
            "label": "person",
            "confidence": 0.88,
            "box": [220, 260, 260, 150],
            "position": {"horizontal": "center", "distance": "nearby", "distance_m": 3.0},
        }
        en3, ev3 = tracker.update([p_fallen], now=3.8)
        self.assertEqual(en3[0]["activity"], "lying_down")
        self.assertTrue(any(e["type"] == "activity" and e["activity"] == "lying_down" for e in ev3))

        # Person leaves view past max_age_s -> departed event
        _, ev4 = tracker.update([], now=6.5)
        self.assertTrue(any(e["type"] == "departed" and e["label"] == "person" for e in ev4))

    def test_frame_cache_hamming_and_ttl(self):
        # 1-bit flip hits within max_hamming=2; 8-bit flip misses; expired entry (>ttl_s) misses.
        cache = spatial.FrameCache(ttl_s=5.0, max_hamming=2)
        cache.put(0b11110000, "objects|live=0|q=", {"ok": True}, now=10.0)
        self.assertIsNotNone(cache.get(0b11110001, "objects|live=0|q=", now=12.0))
        self.assertIsNone(cache.get(0b00001111, "objects|live=0|q=", now=12.0))
        self.assertIsNone(cache.get(0b11110000, "objects|live=0|q=", now=20.0))

    def test_clean_ocr_lines_dedups_and_strips_noise(self):
        # Drops punctuation-only lines and substring duplicates ("EXIT" inside "EMERGENCY EXIT").
        raw = [
            {"value": "---", "confidence": 0.9, "box": [0, 0, 10, 10]},
            {"value": "EMERGENCY EXIT", "confidence": 0.95, "box": [10, 10, 100, 20]},
            {"value": "EXIT", "confidence": 0.85, "box": [50, 10, 40, 20]},
            {"value": "Push to open", "confidence": 0.9, "box": [10, 40, 80, 20]},
        ]
        cleaned = spatial.clean_ocr_lines(raw)
        self.assertEqual([c["value"] for c in cleaned], ["EMERGENCY EXIT", "Push to open"])

    def test_template_description_ranks_hazard_before_counts(self):
        # A single close car must be spoken before three far chairs.
        objects = [
            {"label": "chair", "confidence": 0.9, "box": [0, 0, 40, 40], "position": {"horizontal": "right", "distance": "far", "distance_m": 6.0}},
            {"label": "chair", "confidence": 0.9, "box": [50, 0, 40, 40], "position": {"horizontal": "right", "distance": "far", "distance_m": 6.5}},
            {"label": "chair", "confidence": 0.9, "box": [100, 0, 40, 40], "position": {"horizontal": "right", "distance": "far", "distance_m": 7.0}},
            {"label": "car", "confidence": 0.88, "box": [200, 200, 300, 200], "position": {"horizontal": "left", "distance": "close", "distance_m": 1.6}},
        ]
        desc = spatial.template_description(objects)
        self.assertTrue(desc.lower().startswith("a car"))

    def test_build_vlm_prompt_grounds_objects_and_text(self):
        # Ensures verified detections, OCR text, and user question are all injected into the prompt.
        objects = [{"label": "bottle", "confidence": 0.9, "position": {"horizontal": "left", "distance_m": 1.2}}]
        text = [{"value": "ASPIRIN 500mg"}]
        prompt = spatial.build_vlm_prompt(objects, text, question="What medicine is this?")
        self.assertIn("bottle (left, 1.2m)", prompt)
        self.assertIn("ASPIRIN 500mg", prompt)
        self.assertIn("What medicine is this?", prompt)

    def test_depth_grid_shape_and_bounds(self):
        # Confirms pure-Python fallback grid returns [grid_h][grid_w] values normalized to [0.0, 1.0].
        objects = [{"label": "cup", "box": [100, 100, 120, 120], "position": {"distance_m": 1.0}}]
        grid = spatial.estimate_depth_grid(None, objects, 1024, 576, 24, 14)
        self.assertEqual(len(grid), 14)
        self.assertEqual(len(grid[0]), 24)
        self.assertTrue(all(0.0 <= v <= 1.0 for row in grid for v in row))


class TestMockEndpoints(unittest.TestCase):
    """Verify FastAPI route integration and NDJSON event ordering in USE_MOCK mode."""

    def test_mock_stream_and_stats_export(self):
        # Reload config/main after setting USE_MOCK=true so main skips importing torch/cv2.
        os.environ["USE_MOCK"] = "true"
        import importlib
        import config
        import mock
        importlib.reload(config)
        import main
        importlib.reload(main)

        self.assertEqual(main.health()["mode"], "mock")
        res = main.analyze(main.AnalyzeRequest(image="data:image/jpeg;base64,AA==", live=False))
        self.assertIn("depth_grid", res)
        self.assertIn("distance_m", res["objects"][0]["position"])
        self.assertIn("clock", res["objects"][0]["position"])

        # Confirm streaming yields meta -> objects -> text -> final
        events = list(mock.stream_scene(live=False))
        self.assertEqual([e["event"] for e in events], ["meta", "objects", "text", "final"])
        self.assertTrue(main.tracker_reset()["ok"])


if __name__ == "__main__":
    unittest.main()
