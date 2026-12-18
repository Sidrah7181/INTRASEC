"""Portable runtime and persistent storage paths."""
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class StoragePaths:
    root: Path
    raw: Path
    processed: Path
    models: Path
    results: Path
    graphs: Path
    reports: Path
    visualizations: Path
    runtime: Path

    @classmethod
    def from_environment(cls, root=None, runtime=None):
        # Colab notebook sets INTRASEC_STORAGE_ROOT to a mounted Drive path.
        root = Path(root or os.environ.get("INTRASEC_STORAGE_ROOT", "./intra_storage")).expanduser()
        runtime = Path(runtime or os.environ.get("INTRASEC_RUNTIME_ROOT", "/content/intrasec_runtime")).expanduser()
        return cls(root, root / "raw", root / "processed", root / "models",
                   root / "results", root / "graphs", root / "reports",
                   root / "visualizations", runtime)

    def ensure(self):
        for path in (self.root, self.raw, self.processed, self.models,
                     self.results, self.graphs, self.reports,
                     self.visualizations, self.runtime):
            path.mkdir(parents=True, exist_ok=True)
        return self
