import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from model_visualization.core.capture import _aggregate, _channel_indices
from model_visualization.core.common import append_html_index, image_output_name, load_config, parse_size, write_image
from model_visualization.run_visualization import _logical_image_id, _set_cli_overrides, build_parser, main, run


class VisualizationOutput(unittest.TestCase):
    def test_source_requirement_follows_effective_mode_and_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.yaml"
            args = ["--config", str(config), "--run-dir", str(root / "output")]
            config.write_text("modules:\n  visualization.features: true\n", encoding="utf-8")
            self.assertEqual(main([*args, "--only", ""]), 0)
            metadata = json.loads((root / "output/run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "skipped")
            config.write_text("mode: list_layers\nmodules:\n  visualization.features: true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input.source"):
                main([*args, "--mode", "visualize"])

    def test_list_layers_writes_one_csv(self):
        config = {"mode": "list_layers", "modules": {}, "model": {"adapter": "ultralytics"}}
        with tempfile.TemporaryDirectory() as directory, \
             patch("model_visualization.run_visualization.UltralyticsAdapter") as adapter, \
             patch("model_visualization.run_visualization.write_csv") as write_csv:
            adapter.return_value.list_layers.return_value = []
            adapter.return_value.runtime_state = {}
            adapter.return_value.head_name = None
            self.assertEqual(run(config, Path(directory)), 0)
            adapter.return_value.list_layers.assert_called_once()
            write_csv.assert_called_once()

    def test_disabled_modules_do_not_load_weights_or_forward(self):
        config = {"mode": "visualize", "modules": {"visualization.features": False, "visualization.cam": False, "visualization.stage_trace": False}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("model_visualization.run_visualization.UltralyticsAdapter") as adapter:
                self.assertEqual(run(config, output), 0)
            adapter.assert_not_called()
            metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "skipped")
            self.assertEqual(metadata["images"], [])

    def test_explicit_empty_only_disables_all_modules(self):
        config = {"project": {"root": "/"}, "modules": {"visualization.features": True}}
        args = build_parser().parse_args(["--only", ""])
        _set_cli_overrides(config, args)
        self.assertFalse(any(config["modules"].values()))
        args = build_parser().parse_args(["--only", "", "--enable", "visualization.features"])
        with self.assertRaises(ValueError):
            _set_cli_overrides(config, args)

    def test_standalone_image_folder_has_a_stable_logical_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "resized"
            root.mkdir()
            image = root / "frame.jpg"
            image.touch()
            self.assertEqual(_logical_image_id(image, root), "frame.jpg")

    def test_input_size_must_be_positive(self):
        for value in (0, -1, [640, 0], "640x-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_size(value)

    def test_detection_limits_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "image.jpg"
            source.touch()
            for line in ("conf: .nan", "iou: 1.1", "max_det: 0"):
                config = root / "config.yaml"
                config.write_text(
                    f"project:\n  root: {root}\nmodules: {{}}\ninput:\n  source: {source}\ndetection:\n  {line}\n",
                    encoding="utf-8",
                )
                with self.subTest(line=line), self.assertRaisesRegex(ValueError, "detection"):
                    load_config(config)

    def test_unknown_feature_modes_are_rejected(self):
        array = np.zeros((2, 3, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            _channel_indices(array, {"mode": "typo"})
        with self.assertRaises(ValueError):
            _channel_indices(array, {"count": 0})
        with self.assertRaises(ValueError):
            _aggregate(array, "typo")

    def test_failed_image_encoding_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "image.png"
            target.write_bytes(b"original")

            def fail(path, image):
                Path(path).write_bytes(b"partial")
                return False

            with patch("model_visualization.core.common.cv2.imwrite", side_effect=fail):
                with self.assertRaises(OSError):
                    write_image(target, np.zeros((2, 2, 3), dtype=np.uint8))
            self.assertEqual(target.read_bytes(), b"original")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_html_index_escapes_names_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            append_html_index(root, [{"image": "<script>x</script>", "links": ['x\" onmouseover=\"bad']}])
            text = (root / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("<script>", text)
            self.assertNotIn('onmouseover="bad', text)
            self.assertIn("&lt;script&gt;", text)

    def test_image_output_name_is_short_and_stable(self):
        image_id = "val/images/a_very_long_original_image_name_with_nested_directories.jpg"
        output_id = image_output_name(image_id)
        self.assertRegex(output_id, r"^img_[0-9a-f]{12}$")
        self.assertEqual(output_id, image_output_name(image_id))
        self.assertNotIn("a_very_long", output_id)


if __name__ == "__main__":
    unittest.main()
