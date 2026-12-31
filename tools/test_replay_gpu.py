"""Local GPU readings are optional and charged once per burst."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from replay_gpu import sample, sensors, summarize, total


class GpuTest(unittest.TestCase):
    def test_labels_determine_temperature_order(self):
        with tempfile.TemporaryDirectory() as d:
            hw = Path(d) / "hwmon/hwmon8"
            hw.mkdir(parents=True)
            (hw / "name").write_text("amdgpu\n")
            for i, label in enumerate(["junction", "mem", "edge"], 1):
                (hw / f"temp{i}_label").write_text(label + "\n")
                (hw / f"temp{i}_input").write_text(str(80000 - 5000*i))
            (hw / "power1_average").write_text("265500000")
            paths = sensors(Path(d))
            with patch("replay_gpu.sensors", return_value=paths):
                with sample(1) as values:
                    self.assertTrue(values)
            self.assertGreaterEqual(len(values), 2)
            self.assertEqual(values[0][1], dict(junction_c=75, mem_c=70, edge_c=65, watts=265.5))
            busy = Path(d) / "gpu_busy_percent"
            busy.write_text("96")
            self.assertEqual(sensors(Path(d))["busy_pct"], (busy, 1))
            (hw / "temp2_label").write_text("other")
            with self.assertRaisesRegex(ValueError, "mem"):
                sensors(Path(d))

    @patch("replay_gpu.sensors")
    def test_no_sensor_access_without_opt_in(self, lookup):
        with sample(None) as values:
            self.assertIsNone(values)
        lookup.assert_not_called()

    def test_clip_uneven_intervals_and_ignore_idle_peaks(self):
        readings = [(t, dict(watts=w, junction_c=j))
                    for t, w, j in [(0, 0, 91), (2, 300, 82), (5, 200, 80), (9, 0, 90)]]
        # 1.5 s at 300 W and 2.5 s at 200 W.
        result = summarize(readings, 2, 6, 100)
        self.assertEqual(result["mean"], dict(watts=237.5, junction_c=80.75))
        self.assertEqual(result["peak"], dict(junction_c=82))
        self.assertEqual(result["joules"], 950)
        self.assertEqual(result["joules_per_token"], 9.5)
        self.assertEqual(result["samples"], 2)
        self.assertIsNone(summarize(readings, 2, 6, 0)["joules_per_token"])

    def test_weight_by_burst_length_and_count_all_client_tokens(self):
        def burst(seconds, power, temp, counts):
            gpu = summarize([(1, dict(watts=power, mem_c=temp))], 0, seconds, sum(counts))
            return dict(elapsed_s=seconds, gpu=gpu, requests=[dict(generated=k) for k in counts])
        report = total([burst(1, 200, 76, [150]), burst(3, 280, 84, [120, 130])])
        self.assertEqual(report["seconds"], 4)
        self.assertEqual(report["mean"], dict(watts=260, mem_c=82))
        self.assertEqual(report["peak"]["mem_c"], 84)
        self.assertEqual(report["joules_per_token"], 2.6)

    def test_hot_samples_are_weighted_by_time_above_95_percent(self):
        def burst(seconds, readings):
            gpu = summarize([(t, dict(watts=w, busy_pct=p, edge_c=c))
                             for t, w, p, c in readings], 0, seconds, 1)
            return dict(elapsed_s=seconds, gpu=gpu, requests=[dict(generated=1)])
        quiet = burst(10, [(0, 100, 94, 50)])
        self.assertNotIn("busy_95", quiet["gpu"])
        mixed = burst(4, [(0, 200, 95, 55), (2, 100, 81, 60)])
        busy = burst(3, [(1, 280, 100, 59)])
        result = total([quiet, mixed, busy])
        self.assertEqual(result["busy_95"]["seconds"], 4)
        self.assertEqual(result["busy_95"]["mean"]["watts"], 260)
        self.assertEqual(result["busy_95"]["mean"]["edge_c"], 58)
        self.assertEqual(result["joules"], 2340)


if __name__ == "__main__":
    unittest.main()
