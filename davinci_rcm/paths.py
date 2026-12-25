"""Resolve assets from an explicit root, DAVINCI_RCM_ROOT or the editable checkout."""

import json
import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from types import MappingProxyType


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(freeze, value))
    return value


def _invalid_number(token):
    raise ValueError(f"Invalid JSON number: {token}")


@dataclass(frozen=True)
class Assets:
    root: Path

    def __init__(self, root=None):
        if root is None:
            root = os.environ.get("DAVINCI_RCM_ROOT") or Path(__file__).resolve().parents[1]
        object.__setattr__(self, "root", Path(root).expanduser().resolve(strict=True))

    def path(self, area: str, name: str | Path) -> Path:
        if area not in ("config", "scenes", "src", "models", "validation"):
            raise ValueError("Unknown resource area")
        relative = PureWindowsPath(name)
        if relative.anchor or ".." in relative.parts:
            raise ValueError("Expected a relative asset path")
        base = self.root / area
        path = base.joinpath(*relative.parts).resolve(strict=True)
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError("Asset outside requested directory")
        return path

    def config(self, name):
        text = self.path("config", name).read_text(encoding="utf-8")
        return freeze(json.loads(text, parse_constant=_invalid_number))

    def lua(self, name):
        return self.path("src", name).read_text(encoding="utf-8")

    def scene(self, name="davinci_si_articulated_verified.ttt"):
        if Path(name).suffix != ".ttt":
            raise ValueError("Expected a .ttt scene")
        return self.path("scenes", name)
