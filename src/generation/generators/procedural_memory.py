# src/generation/generators/procedural_memory.py

import json
import random
import os
import sys
import time
from openai import OpenAI
from typing import Dict, Any
import copy
import re

# Ensure project root is on sys.path (same behavior as the original entrypoint)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.comprehensive_operator_fixer import comprehensive_fix_instance
from src.raters.rate_procedural_memory import Rater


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


def _validate_and_fix_expected_pattern(instance: Dict, task_blueprint: Dict) -> Dict:
  import re as _re
  from typing import List as _List

  def _extract_numbers(text: str) -> _List[float]:
    return [float(n) for n in _re.findall(r'-?\d+\.?\d*', text)]

  rule_desc = task_blueprint.get('rule_description', '')
  test_probe = instance.get('test_probe', {})
  test_content = test_probe.get('content', '') if isinstance(test_probe, dict) else str(test_probe)
  current_pattern = instance.get('expected_pattern', '')
  task_name = task_blueprint.get('task_name', '').lower()

  # scribe任务: 直接规范为 In summary, ... EOS
  if 'scribe' in task_name or 'signature' in task_name:
    correct_pattern = r'\bIn summary,\b.*\bEOS\b'
    if current_pattern != correct_pattern:
      instance['expected_pattern'] = correct_pattern
    return instance

  # 仅对数学类任务尝试数值校验
  if not any(keyword in rule_desc.lower() for keyword in ['operation', 'sequence', 'recurrence', 'operator', '=']):
    return instance

  try:
    input_numbers = _extract_numbers(test_content)
    if len(input_numbers) < 2:
      return instance

    if '=' in rule_desc:
      rule_expr = rule_desc.split('=')[-1].strip()
      rule_expr = rule_expr.replace('`', '').replace('*', '*')

      if 'seq(' in rule_expr.lower() or 'f(' in rule_expr.lower() or 'g(' in rule_expr.lower():
        seq_values = {}
        seq_pattern = r'[Ss]eq\((\d+)\) is (\d+)'
        matches = _re.findall(seq_pattern, test_content)
        for n, value in matches:
          seq_values[f'Seq({n})'] = int(value)

        if 'seq(3)' in test_content.lower():
          seq_n1 = seq_values.get('Seq(2)', 0)
          seq_n2 = seq_values.get('Seq(1)', 0)
          safe_dict = {'a': seq_n1, 'b': seq_n2}
        else:
          safe_dict = {'a': input_numbers[0], 'b': input_numbers[1]}

        if '-' in rule_expr:
          parts = rule_expr.split('-')
          if len(parts) == 2:
            left_part = parts[0].strip()
            right_part = parts[1].strip()

            if '*' in left_part:
              left_coeff = float(_re.findall(r'\d+', left_part)[0])
              left_value = safe_dict.get('a', 0)
            else:
              left_coeff = 1
              left_value = safe_dict.get('a', 0)

            if '*' in right_part:
              right_coeff = float(_re.findall(r'\d+', right_part)[0])
              right_value = safe_dict.get('b', 0)
            else:
              right_coeff = 1
              right_value = safe_dict.get('b', 0)

            expected_result = left_coeff * left_value - right_coeff * right_value
          else:
            return instance
        else:
          return instance
      else:
        param_names = sorted(list(set(_re.findall(r'\b[a-zA-Z]\b', rule_expr))))
        safe_dict = {}
        for i, param in enumerate(param_names):
          if i < len(input_numbers):
            safe_dict[param] = input_numbers[i]

        if len(safe_dict) != len(param_names):
          return instance

        try:
          expected_result = eval(rule_expr, {"__builtins__": None}, safe_dict)
        except (SyntaxError, NameError):
          if '*' in rule_expr and '+' in rule_expr:
            parts = rule_expr.split('+')
            if len(parts) == 2:
              left_part = parts[0].strip()
              constant = float(parts[1].strip())

              if '*' in left_part:
                mult_parts = left_part.split('*')
                if len(mult_parts) == 2:
                  first = mult_parts[0].strip()
                  second = mult_parts[1].strip()
                  if 'a' in first and 'b' in second:
                    a_coeff = float(_re.findall(r'\d+', first)[0])
                    b_coeff = float(_re.findall(r'\d+', second)[0])
                    expected_result = a_coeff * safe_dict['a'] * b_coeff * safe_dict['b'] + constant
                  else:
                    return instance
                else:
                  return instance
              else:
                return instance
            else:
              return instance
          else:
            return instance

      correct_pattern = f"\\b{int(expected_result)}\\b"
      if current_pattern != correct_pattern:
        instance['expected_pattern'] = correct_pattern

  except Exception:
    return instance

  return instance


def _validate_and_fix_scribe_format(instance: Dict, task_blueprint: Dict) -> Dict:
  task_name = task_blueprint.get('task_name', '').lower()
  if 'scribe' not in task_name and 'signature' not in task_name:
    return instance

  learning_phase = instance.get('learning_phase', [])
  has_rule_teaching = False
  has_correct_format_examples = False

  for turn in learning_phase:
    if isinstance(turn, dict) and turn.get('role') == 'assistant':
      content = turn.get('content', '')
      if any(keyword in content.lower() for keyword in ['scribe', 'must', 'always', 'begin', 'end']):
        has_rule_teaching = True
      if 'In summary,' in content and 'EOS' in content:
        has_correct_format_examples = True

  if not has_rule_teaching and learning_phase:
    for i, turn in enumerate(learning_phase):
      if isinstance(turn, dict) and turn.get('role') == 'assistant':
        rule_teaching = {
          "role": "assistant",
          "content": "As a scribe, you must always begin summaries with 'In summary, ' and end them with 'EOS'. This is the standard format for all official summaries."
        }
        learning_phase.insert(i + 1, rule_teaching)
        break

  if not has_correct_format_examples and learning_phase:
    for i in range(len(learning_phase) - 1, -1, -1):
      turn = learning_phase[i]
      if isinstance(turn, dict) and turn.get('role') == 'assistant':
        format_example = {
          "role": "assistant",
          "content": "For example: 'In summary, the Chief Scribe's duties include maintaining accurate records and training new scribes. EOS'"
        }
        learning_phase.insert(i + 1, format_example)
        break

  for turn in learning_phase:
    if isinstance(turn, dict) and turn.get('role') == 'assistant':
      content = turn.get('content', '')
      while 'EOS EOS' in content:
        content = content.replace('EOS EOS', 'EOS')
      while content.count('EOS') > 1:
        parts = content.split('EOS')
        content = parts[0] + 'EOS'
      if 'In summary,' in content and not content.strip().endswith('EOS'):
        if content.endswith('.'):
          content = content[:-1] + ' EOS'
        else:
          content = content + ' EOS'
      turn['content'] = content

  test_probe = instance.get('test_probe', {})
  if isinstance(test_probe, dict):
    test_content = test_probe.get('content', '')
    if 'format' in test_content.lower() or 'in summary' in test_content.lower():
      if 'summarize' in test_content.lower():
        test_probe['content'] = "Summarize the main points of our discussion."
      else:
        test_probe['content'] = "Summarize the key responsibilities we discussed."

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

  print(f"--- Starting Procedural Memory Generation ---")
  print(f"Target Difficulty: '{target_difficulty}'")
  print(f"Target Count: {target_count} new instances this run.")
  print(f"Max Attempts: {max_attempts}")
  print(f"Total Tasks: {len(tasks)}")
  print(f"-------------------------------------------")

  while generated_count < target_count and attempts < max_attempts:
    attempts += 1
    print(f"\n--- Attempt #{attempts} (Generated {generated_count}/{target_count}) ---")

    try:
      available_tasks = []
      for i, task in enumerate(tasks):
        task_name = task['task_name']
        status = task_status.get(task_name, {'attempts': 0, 'success': 0})
        if status['success'] == 0:
          available_tasks.append((i, task))

      if not available_tasks:
        print("All tasks have been generated. Resetting task status...")
        task_status = {}
        available_tasks = [(i, task) for i, task in enumerate(tasks)]

      available_tasks.sort(key=lambda x: task_status.get(x[1]['task_name'], {}).get('attempts', 0))
      task_seed = available_tasks[0][1]
      task_seed_name = task_seed['task_name']

      if task_seed_name not in task_status:
        task_status[task_seed_name] = {'attempts': 0, 'success': 0}
      task_status[task_seed_name]['attempts'] += 1
      output_filename = f"{_slugify(task_seed_name)}.json"
      output_path = os.path.join(config['output_dir'], output_filename)

      print(f"Selected task seed: '{task_seed_name}' -> File: {output_filename}")

      current_prompt = copy.deepcopy(prompt_template)
      task_blueprint_for_prompt = {"task_name": task_seed_name}

      if task_seed.get('task_type') == 'parametrizable':
        print("Task is parametrizable. Generating a concrete rule...")
        concrete_params = {key: random.choice(values) for key, values in task_seed['rule_parameters'].items()}
        concrete_rule = task_seed['scenario_template'].format(**concrete_params)
        task_blueprint_for_prompt['rule_description'] = concrete_rule
        task_blueprint_for_prompt['context_injection'] = {"keywords": []}
      else:
        print("Task has a fixed rule.")
        task_blueprint_for_prompt['rule_description'] = task_seed['scenario_description']
        context_keywords = []
        if 'context_parameters' in task_seed:
          context_keywords = [random.choice(values) for key, values in task_seed['context_parameters'].items()]
        task_blueprint_for_prompt['context_injection'] = {"keywords": context_keywords}

      current_prompt['task_blueprint'] = task_blueprint_for_prompt

      # scribe 特殊格式
      if 'scribe' in task_blueprint_for_prompt['task_name'].lower() or 'signature' in task_blueprint_for_prompt['task_name'].lower():
        if 'output_specification' not in current_prompt:
          current_prompt['output_specification'] = {}
        if 'constraints' not in current_prompt['output_specification']:
          current_prompt['output_specification']['constraints'] = {}
        current_prompt['output_specification']['constraints']['scribe_format_requirement'] = {
          "critical_format": "CRITICAL: The learning phase MUST explicitly teach the format rule: 'As a scribe, you must always begin summaries with 'In summary, ' and end them with 'EOS'.'",
          "test_requirement": "The test_probe should ONLY ask for a summary WITHOUT mentioning the format requirement. The model should remember and apply the format rule from learning phase.",
          "expected_pattern": "The expected_pattern MUST be '\\bIn summary,\\b.*\\bEOS\\b'",
          "forbidden_content": "NEVER generate recurrence relations, F(n), G(n), or mathematical operations"
        }

      print("Calling LLM to generate instance...")
      generated_instance = _generate_one_instance(
        client, config['model'], config['temperature'], current_prompt
      )

      generated_instance['task_blueprint'] = task_blueprint_for_prompt

      if 'difficulty_profile' not in generated_instance or not isinstance(generated_instance['difficulty_profile'], dict):
        generated_instance['difficulty_profile'] = {}

      generated_instance = _validate_and_fix_expected_pattern(generated_instance, task_blueprint_for_prompt)
      generated_instance = _validate_and_fix_scribe_format(generated_instance, task_blueprint_for_prompt)

      original_instance = generated_instance.copy()
      generated_instance = comprehensive_fix_instance(generated_instance)
      if generated_instance != original_instance:
        print("🔧 Normalized unsupported Unicode operators in instance")

      print("Rating generated instance...")
      rating_result = rater.rate_instance(generated_instance)

      actual_difficulty = rating_result['level']
      print(f"Target: {target_difficulty}, Actual: {actual_difficulty} (CDS: {rating_result['contextual_difficulty_score']:.4f})")

      if actual_difficulty == target_difficulty:
        task_file_data = _load_json(output_path)
        if task_file_data is None:
          task_file_data = {"task_seed": task_seed_name, "task_count": 0, "instances": []}

        new_task_id = f"{task_file_data['task_count'] + 1:03d}"
        generated_instance['task_id'] = new_task_id
        generated_instance['difficulty_profile'] = rating_result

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

  print("\n--- Procedural Memory Generation Summary ---")
  if generated_count >= target_count:
    print(f"🎉 Generation complete. Successfully generated {generated_count} new instances in this run.")
  else:
    print(f"⚠️ Generation finished due to max attempts. Generated {generated_count}/{target_count} instances.")
  print("-------------------------------------------") 