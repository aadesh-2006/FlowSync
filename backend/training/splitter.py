"""Deterministic dataset partitioner preventing data leakage across train, val, and test splits."""

from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import yaml

from backend.training.config import DatasetConfig, ID_TO_CLASS

logger = logging.getLogger(__name__)


class DatasetSplitter:
    """Partitions images and labels into train/val/test splits using scene-level grouping."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

    @staticmethod
    def extract_scene_id(filename: str) -> str:
        """Extract scene or video identifier from filename to prevent frame-level leakage.

        e.g. 'scene01_0042.jpg' -> 'scene01'
             'camA_frame_12.jpg' -> 'camA'
             'default_01.jpg'    -> 'default'
        """
        stem = Path(filename).stem
        if "_" in stem:
            return stem.split("_")[0]
        return stem

    def partition_samples(
        self,
        samples: List[Path],
    ) -> Tuple[List[Path], List[Path], List[Path]]:
        """Partition sample image paths into train, val, and test groups.

        Groups by scene ID if scene_isolated=True to guarantee no adjacent frames leak across splits.
        """
        rng = random.Random(self.config.random_seed)

        if not self.config.scene_isolated:
            shuffled = list(samples)
            rng.shuffle(shuffled)
            n_tot = len(shuffled)
            n_train = int(n_tot * self.config.train_ratio)
            n_val = int(n_tot * self.config.val_ratio)
            return shuffled[:n_train], shuffled[n_train : n_train + n_val], shuffled[n_train + n_val :]

        # Group by scene
        scenes: Dict[str, List[Path]] = {}
        for s in samples:
            scene_id = self.extract_scene_id(s.name)
            scenes.setdefault(scene_id, []).append(s)

        scene_keys = sorted(scenes.keys())
        rng.shuffle(scene_keys)

        total_scenes = len(scene_keys)
        n_train_scenes = max(1, int(total_scenes * self.config.train_ratio))
        n_val_scenes = max(1, int(total_scenes * self.config.val_ratio))

        train_scenes = set(scene_keys[:n_train_scenes])
        val_scenes = set(scene_keys[n_train_scenes : n_train_scenes + n_val_scenes])
        test_scenes = set(scene_keys[n_train_scenes + n_val_scenes :])

        # If few scenes, ensure test has at least 1 scene if total >= 3
        if not test_scenes and total_scenes >= 3:
            test_scenes.add(scene_keys[-1])
            if scene_keys[-1] in val_scenes:
                val_scenes.remove(scene_keys[-1])

        train_samples: List[Path] = []
        val_samples: List[Path] = []
        test_samples: List[Path] = []

        for sc_id, paths in scenes.items():
            if sc_id in train_scenes:
                train_samples.extend(paths)
            elif sc_id in val_scenes:
                val_samples.extend(paths)
            else:
                test_samples.extend(paths)

        return sorted(train_samples), sorted(val_samples), sorted(test_samples)

    def write_dataset_yaml(self, output_dir: Path) -> Path:
        """Write standard YOLO dataset configuration YAML."""
        yaml_content = {
            "path": str(output_dir.resolve()).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": ID_TO_CLASS,
        }

        yaml_path = output_dir / "dataset.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_content, f, sort_keys=False)

        return yaml_path
