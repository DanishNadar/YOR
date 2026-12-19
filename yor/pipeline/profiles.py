from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

# Profiles trade runtime for fidelity; every key is read by a stage, none are decorative
profiles: dict[str, dict[str, Any]] = {
    "fast": {
        "video": {"intervalMs": 200.0}, "selection": {"mode": "adaptive", "minUtility": 0.25, "maxCount": 60},
        "sfm": {"maxImageSize": 1000, "maxFeatures": 4096}, "dense": {"workingWidth": 640, "voxelCount": 160, "neighbours": 1},
        "singleView": {"coarseSmoothing": 2, "unseenSmoothing": 10, "subdivisions": 0, "reliefStrength": 1.0, "reliefBand": 0.08, "reliefResolution": 512, "depthModel": "moge2-vits"}, "texture": {"size": 1024}, "triposr": {"resolution": 160}, "moge": {"resolutionLevel": 5, "maxSide": 640}, "mesh": {"targetFaces": 100000, "smoothIterations": 0},
    },
    "balanced": {
        "video": {"intervalMs": 50.0}, "selection": {"mode": "adaptive", "minUtility": 0.15, "maxCount": 150},
        "sfm": {"maxImageSize": 1600, "maxFeatures": 8192}, "dense": {"workingWidth": 960, "voxelCount": 256, "neighbours": 2},
        "singleView": {"coarseSmoothing": 2, "unseenSmoothing": 10, "subdivisions": 1, "reliefStrength": 1.0, "reliefBand": 0.08, "reliefResolution": 1024, "depthModel": "moge2-vits"}, "texture": {"size": 2048}, "triposr": {"resolution": 256}, "moge": {"resolutionLevel": 9, "maxSide": 1024}, "mesh": {"targetFaces": 300000, "smoothIterations": 2},
    },
    "high-fidelity": {
        "video": {"intervalMs": 50.0}, "selection": {"mode": "adaptive", "minUtility": 0.08, "maxCount": 400},
        "sfm": {"maxImageSize": 2400, "maxFeatures": 16384}, "dense": {"workingWidth": 1400, "voxelCount": 384, "neighbours": 3},
        "singleView": {"coarseSmoothing": 2, "unseenSmoothing": 10, "subdivisions": 2, "reliefStrength": 1.0, "reliefBand": 0.08, "reliefResolution": 1536, "depthModel": "moge2-vitl", "depthMaxSide": 1600, "shapePrior": "triposg", "shapePriorSteps": 50, "shapePriorOctreeDepth": 8, "shapePriorRetries": 2, "priorDetail": {"coarseSmoothing": 0, "subdivisions": 0, "reliefStrength": 0.0, "unseenSmoothing": 0}, "faceParsing": True}, "texture": {"size": 4096, "unseenFill": "harmonic", "photoFacing": [0.2, 0.55], "critic": {"enabled": True, "threshold": 0.7, "maxRounds": 8, "searchSize": 1024, "side": 512}}, "triposr": {"resolution": 256}, "moge": {"resolutionLevel": 9, "maxSide": 1600}, "mesh": {"targetFaces": 1000000, "smoothIterations": 1},
    },
    "research": {
        "video": {"intervalMs": 50.0}, "selection": {"mode": "adaptive", "minUtility": 0.0, "maxCount": None},
        "sfm": {"maxImageSize": 3200, "maxFeatures": 16384}, "dense": {"workingWidth": 1600, "voxelCount": 512, "neighbours": 3},
        "singleView": {"coarseSmoothing": 2, "unseenSmoothing": 10, "subdivisions": 2, "reliefStrength": 1.0, "reliefBand": 0.08, "reliefResolution": 1536, "depthModel": "moge2-vitl", "depthMaxSide": 1600, "shapePrior": "triposg", "shapePriorSteps": 50, "shapePriorOctreeDepth": 8, "shapePriorRetries": 2, "priorDetail": {"coarseSmoothing": 0, "subdivisions": 0, "reliefStrength": 0.0, "unseenSmoothing": 0}, "faceParsing": True}, "texture": {"size": 4096, "unseenFill": "harmonic", "photoFacing": [0.2, 0.55], "critic": {"enabled": True, "threshold": 0.7, "maxRounds": 8, "searchSize": 1024, "side": 512}}, "triposr": {"resolution": 320}, "moge": {"resolutionLevel": 9, "maxSide": 2048}, "mesh": {"targetFaces": None, "smoothIterations": 0},
        "keepIntermediates": True,
    },
}

objectives: dict[str, dict[str, Any]] = {
    "fabrication": {"mesh": {"watertight": True, "fillHoles": True, "printReport": True, "requireMetric": True}, "export": {"formats": ["stl", "3mf", "obj", "glb"]}},
    "visual": {"mesh": {"watertight": False, "fillHoles": False, "printReport": False}, "export": {"formats": ["glb", "obj", "ply"]}},
    "spatial": {"mesh": {"watertight": False, "fillHoles": False, "printReport": False}, "export": {"formats": ["ply", "glb"], "cameras": True}},
    "dynamic": {"dynamic": {"temporalLambda": 0.5}, "export": {"formats": ["ply", "glb"], "sequence": True}},
    "research": {"keepIntermediates": True, "export": {"formats": ["ply", "glb", "obj", "stl"], "cameras": True}},
}

defaults: dict[str, Any] = {
    "anomaly": {"detectors": ["heuristic", "mahalanobis", "isolationForest"], "rejection": "soft", "softLambda": 1.0, "regional": True, "enabled": True},
    "fiducials": {"enabled": True, "markerSizeMm": None},
    "memoryBudgetBytes": 4 * 1024**3,
    "seed": 0,
    "keepIntermediates": False,
    "completion": {"mode": "completed"},
}


def deepMerge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deepMerge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolveConfig(profile: str = "balanced", objective: str = "visual", overrides: dict | None = None, configFile: Path | None = None) -> dict[str, Any]:
    if profile not in profiles:
        raise ValueError(f"unknown profile {profile}; choose from {sorted(profiles)}")
    if objective not in objectives:
        raise ValueError(f"unknown objective {objective}; choose from {sorted(objectives)}")
    config = deepMerge(deepMerge(defaults, profiles[profile]), objectives[objective])
    if configFile is not None:
        config = deepMerge(config, yaml.safe_load(Path(configFile).read_text()) or {})
    config = deepMerge(config, overrides or {})
    config["profile"], config["objective"] = profile, objective
    return config
