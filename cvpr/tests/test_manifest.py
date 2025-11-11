import tempfile
import unittest
from pathlib import Path

from src.manifest import EdgeArtifactManifest


class ManifestTests(unittest.TestCase):
    def test_requires_sequence_name(self) -> None:
        manifest = EdgeArtifactManifest()
        with self.assertRaises(ValueError):
            manifest.add_record(sequence="")

    def test_csv_writes_relative_paths(self) -> None:
        manifest = EdgeArtifactManifest()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            temporal = root / "seq" / "temporal_metrics.csv"
            overlays = root / "seq" / "overlays"
            gif = root / "seq" / "edge_gate.gif"
            overlays.mkdir(parents=True, exist_ok=True)
            temporal.parent.mkdir(parents=True, exist_ok=True)
            temporal.write_text("frame,FCD\n0,0.1\n", encoding="utf-8")
            gif.write_text("gifplaceholder", encoding="utf-8")

            manifest.add_record(
                sequence="seq",
                group="full",
                temporal_csv=temporal,
                edge_gate_dir=overlays,
                edge_gate_gif=gif,
            )
            csv_path = root / "manifest" / "manifest.csv"
            manifest.write_csv(csv_path)
            contents = csv_path.read_text(encoding="utf-8")
            self.assertIn("sequence,temporal_csv,edge_gate_dir,edge_gate_gif", contents.replace("group,", ""))
            self.assertIn("../seq/temporal_metrics.csv", contents)
            self.assertIn("../seq/overlays", contents)
            self.assertIn("../seq/edge_gate.gif", contents)

    def test_html_contains_links(self) -> None:
        manifest = EdgeArtifactManifest()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            overlays = root / "seq" / "overlays"
            overlays.mkdir(parents=True, exist_ok=True)
            manifest.add_record(sequence="seq", edge_gate_dir=overlays)
            html_path = root / "manifest.html"
            manifest.write_html(html_path)
            contents = html_path.read_text(encoding="utf-8")
            self.assertIn("<table>", contents)
            self.assertIn('href="seq/overlays"', contents)


if __name__ == "__main__":
    unittest.main()
