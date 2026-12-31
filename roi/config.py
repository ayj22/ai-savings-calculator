import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSUMPTIONS_PATH = ROOT / "assumptions.yaml"
RECORDED_CATEGORIES = ROOT / "roi" / "recorded_categories.json"      # categories of the bundled sample questions


def local_categories() -> Path:
    """Where categories for your own questions are remembered, so each question is sent to the model only once."""
    return Path(os.environ.get("ROI_CATEGORY_CACHE") or ROOT / "data" / "categories.json")
