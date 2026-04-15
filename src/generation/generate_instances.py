# src/generation/generate_instances.py

import argparse
import importlib
import os
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

GENERATOR_MODULES = {
    "procedural_memory": "src.generation.generators.procedural_memory",
    "classical_conditioning": "src.generation.generators.classical_conditioning",
    "priming": "src.generation.generators.priming",
}


def _load_json(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _detect_task_from_prompt_path(prompt_path: str) -> str:
    """Detect task category from a prompt path like prompts/<task>/<difficulty>.json"""
    if not prompt_path:
        return "procedural_memory"
    parts = prompt_path.replace('\\', '/').split('/')
    try:
        # find index of 'prompts' and take the next segment as task folder
        idx = parts.index('prompts')
        if idx + 1 < len(parts):
            task_folder = parts[idx + 1].lower()
            # normalize common variants
            task_folder = task_folder.replace('-', '_')
            return task_folder
    except ValueError:
        # 'prompts' not in path; try guessing from parent folder name
        if len(parts) >= 2:
            return parts[-2].lower().replace('-', '_')
    return "procedural_memory"


def _normalize_task_name(task_name: str) -> str:
    return str(task_name or "").strip().lower().replace("-", "_")


def _is_placeholder(value: str) -> bool:
    normalized = str(value or "").strip().lower()
    return not normalized or normalized.startswith("change_to_your_")


def _resolve_task_type(config: dict) -> str:
    generator = _normalize_task_name(config.get("generator", ""))
    if generator and not generator.startswith("change_to_your_"):
        return generator
    return _detect_task_from_prompt_path(config.get("prompt_file", ""))


def _load_generator_main(task_type: str):
    module_path = GENERATOR_MODULES.get(task_type)
    if not module_path:
        supported = ", ".join(sorted(GENERATOR_MODULES))
        raise ValueError(
            f"Unsupported generator '{task_type}'. Supported values: {supported}."
        )
    module = importlib.import_module(module_path)
    return module.main


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark instances for ImplicitMemBench.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/generation_config.json",
        help="Path to the generation configuration JSON file."
    )
    args = parser.parse_args()

    config = _load_json(args.config)
    if not config:
        print(f"FATAL: Could not load config: {args.config}")
        return

    if _is_placeholder(config.get("generator")) and _is_placeholder(config.get("prompt_file")):
        print(
            "FATAL: Please set either 'generator' or a valid task-specific 'prompt_file' in the generation config."
        )
        return

    task_type = _resolve_task_type(config)
    try:
        generator_main = _load_generator_main(task_type)
    except Exception as e:
        print(f"FATAL: {e}")
        return
    generator_main(args.config)


if __name__ == "__main__":
    main()

