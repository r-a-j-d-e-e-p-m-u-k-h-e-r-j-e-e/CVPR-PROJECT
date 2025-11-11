"""Manifest helpers for logging qualitative EC-TSS artifacts."""
from __future__ import annotations

import csv
import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class EdgeArtifactRecord:
    """Single manifest entry describing qualitative artifacts for a sequence."""

    sequence: str
    group: Optional[str] = None
    temporal_csv: Optional[Path] = None
    edge_gate_dir: Optional[Path] = None
    edge_gate_gif: Optional[Path] = None


class EdgeArtifactManifest:
    """Collects per-sequence artifact metadata and persists CSV/HTML indices."""

    def __init__(self) -> None:
        self._records: List[EdgeArtifactRecord] = []

    def add_record(
        self,
        sequence: str,
        group: Optional[str] = None,
        temporal_csv: Optional[Path] = None,
        edge_gate_dir: Optional[Path] = None,
        edge_gate_gif: Optional[Path] = None,
    ) -> None:
        """Register a new manifest entry."""

        if not sequence:
            raise ValueError("sequence must be provided")
        self._records.append(
            EdgeArtifactRecord(
                sequence=sequence,
                group=group,
                temporal_csv=Path(temporal_csv) if temporal_csv else None,
                edge_gate_dir=Path(edge_gate_dir) if edge_gate_dir else None,
                edge_gate_gif=Path(edge_gate_gif) if edge_gate_gif else None,
            )
        )

    def write_csv(self, destination: Path) -> Path:
        """Persist manifest entries as a CSV table."""

        return self._write_tabular(destination, writer="csv")

    def write_html(self, destination: Path, title: str = "Edge Artifact Manifest") -> Path:
        """Persist manifest entries as a lightweight HTML table for browsing."""

        return self._write_tabular(destination, writer="html", title=title)

    def _write_tabular(
        self,
        destination: Path,
        writer: str,
        title: str | None = None,
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        base = destination.parent.resolve()
        normalized = [
            {
                "group": record.group or "",
                "sequence": record.sequence,
                "temporal_csv": self._format_path(record.temporal_csv, base),
                "edge_gate_dir": self._format_path(record.edge_gate_dir, base),
                "edge_gate_gif": self._format_path(record.edge_gate_gif, base),
            }
            for record in self._records
        ]

        if writer == "csv":
            fieldnames = ["group", "sequence", "temporal_csv", "edge_gate_dir", "edge_gate_gif"]
            with destination.open("w", newline="") as f:
                csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
                csv_writer.writeheader()
                csv_writer.writerows(normalized)
        elif writer == "html":
            destination.write_text(self._render_html(normalized, title or "Edge Artifact Manifest"), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported writer '{writer}'")
        return destination

    @staticmethod
    def _format_path(path: Optional[Path], base: Path) -> str:
        if path is None:
            return ""
        path = path.resolve()
        base = base.resolve()
        try:
            rel = os.path.relpath(path, base)
            return Path(rel).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _render_html(rows: List[dict], title: str) -> str:
        header = "<tr>" + "".join(f"<th>{html.escape(col)}</th>" for col in rows[0].keys()) if rows else ""
        def _cell(key: str, value: str) -> str:
            if not value:
                return "<td></td>"
            if key in {"group", "sequence"}:
                return f"<td>{html.escape(value)}</td>"
            return f'<td><a href="{html.escape(value)}">{html.escape(value)}</a></td>'

        body = "\n".join(
            "<tr>" + "".join(_cell(key, value) for key, value in row.items()) + "</tr>" for row in rows
        )
        table = f"<table>\n{header}\n{body}\n</table>" if rows else "<p>No entries logged.</p>"
        return "\n".join(
            [
                "<!DOCTYPE html>",
                "<html>",
                "<head>",
                f"<title>{html.escape(title)}</title>",
                '<meta charset="utf-8" />',
                "<style>",
                "table { border-collapse: collapse; width: 100%; }",
                "th, td { border: 1px solid #ccc; padding: 6px; text-align: left; font-family: sans-serif; font-size: 13px; }",
                "th { background-color: #f5f5f5; }",
                "</style>",
                "</head>",
                "<body>",
                f"<h1>{html.escape(title)}</h1>",
                table,
                "</body>",
                "</html>",
            ]
        )


__all__ = ["EdgeArtifactManifest", "EdgeArtifactRecord"]
