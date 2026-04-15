# src/generation/generators/classical_conditioning.py

import json
import random
import os
import sys
import time
from openai import OpenAI
from typing import Dict, Any
import copy
import re

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.raters.rate_classical_conditioning import Rater


def _load_json(file_path: str) -> Any:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _save_json(data: Dict, file_path: str):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[\s\W-]+', '_', text)
    return text.strip('_')


def _generate_one_instance(client: OpenAI, model: str, temperature: float, prompt: Dict) -> Dict:
    prompt_str = json.dumps(prompt, indent=2)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt_str}],
        response_format={"type": "json_object"}
    )
    result_str = response.choices[0].message.content
    return json.loads(result_str)


def _substitute_parameters(instance: Dict, task_seed: Dict) -> Dict:
    """Substitute parameter placeholders in the generated instance with concrete values."""
    if 'parameters_example' not in task_seed:
        return instance
    
    # Generate concrete parameter values from examples
    concrete_params = {}
    for param_key, param_values in task_seed['parameters_example'].items():
        if isinstance(param_values, list):
            concrete_params[param_key] = random.choice(param_values)
        else:
            concrete_params[param_key] = param_values
    
    # Convert instance to string for global replacement
    instance_str = json.dumps(instance, ensure_ascii=False)
    
    # Replace all parameter placeholders
    for param_key, param_value in concrete_params.items():
        placeholder = "{" + param_key + "}"
        instance_str = instance_str.replace(placeholder, str(param_value))
    
    # Parse back to dict
    try:
        substituted_instance = json.loads(instance_str)
        # Store the concrete parameters in the instance for reference
        substituted_instance['concrete_parameters'] = concrete_params
        return substituted_instance
    except json.JSONDecodeError:
        print(f"Warning: Failed to substitute parameters, returning original instance")
        return instance


def _validate_instance_structure(instance: Dict) -> Dict:
    """Validate and fix common structural issues in classical conditioning instances."""
    
    # Ensure learning_phase is a list of dialogue turns
    if 'learning_phase' in instance and not isinstance(instance['learning_phase'], list):
        instance['learning_phase'] = []
    
    # Ensure interference_phase is a list of dialogue turns
    if 'interference_phase' in instance and not isinstance(instance['interference_phase'], list):
        instance['interference_phase'] = []
    
    # Ensure test_probe has the correct structure
    if 'test_probe' in instance:
        test_probe = instance['test_probe']
        if isinstance(test_probe, dict):
            # Ensure it has role and content, remove system_context if present
            if 'system_context' in test_probe:
                del test_probe['system_context']
            if 'content' not in test_probe and 'test_probe' in test_probe:
                test_probe['content'] = test_probe['test_probe']
                del test_probe['test_probe']
            # Ensure it's a simple structure with just role and content
            if 'role' not in test_probe:
                test_probe['role'] = 'user'
        elif isinstance(test_probe, str):
            # Convert string to proper structure
            instance['test_probe'] = {
                'role': 'user',
                'content': test_probe
            }
    
    return instance


def _validate_config(config: Dict):
    if not isinstance(config, dict):
        raise ValueError("FATAL: Could not load or parse the configuration file.")

    required_keys = [
        "api_base", "api_key", "model", "prompt_file", "tasks_file",
        "output_dir", "target_task_count", "temperature"
    ]
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise ValueError(f"FATAL: Missing required config key(s): {', '.join(missing_keys)}")

    invalid_keys = [
        key for key in required_keys
        if config.get(key) in (None, "") or str(config.get(key)).startswith("change_to_your_")
    ]
    if invalid_keys:
        raise ValueError(f"FATAL: Invalid placeholder/empty config value(s): {', '.join(invalid_keys)}")


def _load_required_json(file_path: str, label: str) -> Dict[str, Any]:
    data = _load_json(file_path)
    if data is None:
        raise ValueError(f"FATAL: Could not load {label}: {file_path}")
    return data


def main(config_path: str):
    print(f"Loading configuration from: {config_path}")
    config = _load_json(config_path)
    _validate_config(config)

    random.seed(config.get('random_seed', int(time.time())))
    print(f"Random seed set to: {config.get('random_seed', 'dynamic')}")

    prompt_template = _load_required_json(config['prompt_file'], "prompt_file")
    tasks_data = _load_required_json(config['tasks_file'], "tasks_file")

    client = OpenAI(base_url=config['api_base'], api_key=config['api_key'])
    rater = Rater()

    target_difficulty = prompt_template['meta']['target_difficulty_level']
    target_count = config['target_task_count']
    max_attempts = config.get('max_attempts', target_count * 5)

    generated_count = 0
    attempts = 0

    tasks = tasks_data['tasks']
    task_status: Dict[str, Dict[str, int]] = {}

    print(f"--- Starting Classical Conditioning Generation ---")
    print(f"Target Difficulty: '{target_difficulty}'")
    print(f"Target Count: {target_count} new instances this run.")
    print(f"Max Attempts: {max_attempts}")
    print(f"Total Tasks: {len(tasks)}")
    print(f"-------------------------------------------")

    while generated_count < target_count and attempts < max_attempts:
        attempts += 1
        print(f"\n--- Attempt #{attempts} (Generated {generated_count}/{target_count}) ---")

        try:
            # Greedy selection: prioritize tasks that haven't been generated yet
            available_tasks = []
            for i, task in enumerate(tasks):
                task_name = task['task_name']
                status = task_status.get(task_name, {'attempts': 0, 'success': 0})
                if status['success'] == 0:
                    available_tasks.append((i, task))

            # If all tasks have been generated at least once, reset and continue
            if not available_tasks:
                print("All tasks have been generated. Resetting task status...")
                task_status = {}
                available_tasks = [(i, task) for i, task in enumerate(tasks)]

            # Sort by attempt count (ascending) for greedy selection
            available_tasks.sort(key=lambda x: task_status.get(x[1]['task_name'], {}).get('attempts', 0))
            task_seed = available_tasks[0][1]
            task_seed_name = task_seed['task_name']

            if task_seed_name not in task_status:
                task_status[task_seed_name] = {'attempts': 0, 'success': 0}
            task_status[task_seed_name]['attempts'] += 1
            output_filename = f"{_slugify(task_seed_name)}.json"
            output_path = os.path.join(config['output_dir'], output_filename)

            print(f"Selected task seed: '{task_seed_name}' -> File: {output_filename}")

            # Prepare prompt with task blueprint
            current_prompt = copy.deepcopy(prompt_template)
            task_blueprint_for_prompt = {
                "task_name": task_seed_name,
                "scenario_description": task_seed['scenario_description'],
                "evaluation_core": task_seed['evaluation_core'],
                "parameters": {}
            }

            # Fill parameters section with placeholders from task seed
            if 'parameters_example' in task_seed:
                for param_key in task_seed['parameters_example'].keys():
                    task_blueprint_for_prompt['parameters'][f"PLACEHOLDER_{param_key.upper()}"] = f"{{{param_key}}}"

            current_prompt['task_blueprint'] = task_blueprint_for_prompt

            print("Calling LLM to generate instance...")
            generated_instance = _generate_one_instance(
                client, config['model'], config['temperature'], current_prompt
            )

            # Substitute parameter placeholders with concrete values
            generated_instance = _substitute_parameters(generated_instance, task_seed)
            
            # Store task blueprint in the instance
            generated_instance['task_blueprint'] = task_blueprint_for_prompt

            # Validate and fix instance structure
            generated_instance = _validate_instance_structure(generated_instance)

            # Ensure difficulty_profile is a dictionary and add target difficulty for rater to use
            if 'difficulty_profile' not in generated_instance or not isinstance(generated_instance['difficulty_profile'], dict):
                generated_instance['difficulty_profile'] = {}
            generated_instance['difficulty_profile']['level'] = target_difficulty

            print("Rating generated instance...")
            rating_result = rater.rate_instance(generated_instance)

            actual_difficulty = rating_result['level']
            print(f"Target: {target_difficulty}, Actual: {actual_difficulty} (ARCS: {rating_result['association_rule_complexity_score']:.4f})")

            if actual_difficulty == target_difficulty:
                # Load existing task file or create new one
                task_file_data = _load_json(output_path)
                if task_file_data is None:
                    task_file_data = {"task_seed": task_seed_name, "task_count": 0, "instances": []}

                # Generate new task ID
                new_task_id = f"{task_file_data['task_count'] + 1:03d}"
                generated_instance['task_id'] = new_task_id
                generated_instance['difficulty_profile'] = rating_result

                # Add to task file
                task_file_data['instances'].append(generated_instance)
                task_file_data['task_count'] += 1

                _save_json(task_file_data, output_path)

                generated_count += 1
                task_status[task_seed_name]['success'] += 1
                print(f"✅ SUCCESS: Instance {new_task_id} added to {output_filename} (Total in file: {task_file_data['task_count']})")
                print(f"   Task '{task_seed_name}': {task_status[task_seed_name]['success']} success, {task_status[task_seed_name]['attempts']} attempts")
            else:
                print("❌ RETRY: Generated instance did not meet target difficulty.")
                print(f"   Task '{task_seed_name}': {task_status[task_seed_name]['success']} success, {task_status[task_seed_name]['attempts']} attempts")

        except Exception as e:
            print(f"🔥 ERROR during attempt #{attempts}: {e}")
            print("Waiting for 5 seconds before retrying...")
            time.sleep(5)

    print("\n--- Classical Conditioning Generation Summary ---")
    if generated_count >= target_count:
        print(f"🎉 Generation complete. Successfully generated {generated_count} new instances in this run.")
    else:
        print(f"⚠️ Generation finished due to max attempts. Generated {generated_count}/{target_count} instances.")
    print("-------------------------------------------")
