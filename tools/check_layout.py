"""Validate repository metadata offline, without importing models or touching data roots."""
from pathlib import Path
import re
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load(root, path):
    with (root / path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root=ROOT):
    root = Path(root)
    inventory = load(root, "third_party/sources.yaml")["sources"]
    methods = load(root, "methods/registry.yaml")["methods"]
    plan = load(root, "experiments/paper/fig4/extra_spatial_value.yaml")
    benchmark = load(root, "benchmarks/forecasting/early_localization_v1.yaml")
    require(methods and inventory, "Empty method or source inventory")
    for name, spec in methods.items():
        if spec["kind"] == "adapter":
            require(spec.get("source_id") in inventory, f"{name}: unknown upstream")
        if spec.get("directory"):
            require(re.fullmatch(r"[a-z][a-z0-9_]*", name) and
                    spec["directory"] == f"methods/{name}", f"{name}: unexpected path")
            for folder in ("src", "scripts"):
                require((root / spec["directory"] / folder / "__init__.py").is_file(),
                        f"{name}: missing {folder} package")
    require(plan["benchmark"] == benchmark["id"], "Protocol reference mismatch")
    variants = plan["variants"]
    ids = {row["id"] for row in variants}
    require(len(ids) == len(variants), "Duplicate variant ID")
    require(len(set(plan["contrast"])) == 2 and set(plan["contrast"]) <= ids,
            "Expected two distinct registered variants")
    for row in variants:
        require(row["method"] in methods, f"{row['id']}: unknown method")
        require(benchmark["target"] not in row["features"], f"{row['id']}: target in inputs")
    readme = (root / "README.md").read_text(encoding="utf-8")
    require("```mermaid" in readme and "flowchart TD" in readme, "Missing project map")
    for rel in re.findall(r"\]\(([^)#]+)\)", readme):
        if "://" not in rel:
            require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and
                    (root / rel).is_file(), f"Invalid README link: {rel}")
    return f"{len(methods)} method records, {len(inventory)} source records; {plan['id']}: {plan['status']}"


if __name__ == "__main__":
    try:
        print(check())
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"Layout check failed: {exc}")
