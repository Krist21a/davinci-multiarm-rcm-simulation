"""Optional GPU gallbladder-bed simulation. Import lazily from the CLI."""

from pathlib import Path
from davinci_rcm.paths import Assets

DT = 1.0 / 30
SCENE_VERSION = "M14"
HERE = Path(__file__).resolve().parent


def resource(name):
    return Assets().path("models", Path("chole") / name)
