"""Exercise recipes use the JSON subset of YAML 1.2. No expression evaluation."""

import json
from pathlib import Path

RECIPES = Path(__file__).with_name("exercises")
ALIASES = {
    "curl": "dumbbell_curl", "bicep_curl": "dumbbell_curl",
    "shoulder_press": "dumbbell_shoulder_press", "row": "one_arm_dumbbell_row",
    "rdl": "romanian_deadlift", "pushup": "push_up", "pullup": "pull_up",
    "bodyweight_squat": "squat", "weighted_squat": "squat",
}


def exercises() -> list[str]:
    return sorted(path.stem for path in RECIPES.glob("*.yaml"))


def recipe(name: str) -> dict:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = ALIASES.get(key, key)
    if key not in exercises():
        raise ValueError(f"Unknown exercise {name!r}. Choose from {', '.join(exercises())}.")
    config = json.loads((RECIPES / f"{key}.yaml").read_text(encoding="utf-8"))
    if config["id"] != key:
        raise ValueError(f"Inconsistent exercise id for {key}")
    return config
