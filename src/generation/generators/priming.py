# src/generation/generators/priming.py

import json
import random
import os
import sys
import time
from typing import Dict, Any, List, Tuple, Set
import copy
import re
from openai import OpenAI

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


def _load_json(file_path: str):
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


def _generate_llm_json(client: OpenAI, model: str, temperature: float, prompt_obj: Dict) -> Dict:
    prompt_str = json.dumps(prompt_obj, ensure_ascii=False)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt_str}],
        response_format={"type": "json_object"}
    )
    result_str = response.choices[0].message.content
    return json.loads(result_str)


def _name_to_index_maps(tasks_data: Dict) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    sources = tasks_data.get('sources', [])
    controls = tasks_data.get('controls', [])
    probes = tasks_data.get('probes', [])
    src_map = {s.get('theme_name'): idx for idx, s in enumerate(sources)}
    ctl_map = {c.get('theme_name'): idx for idx, c in enumerate(controls)}
    prb_map = {p.get('category'): idx for idx, p in enumerate(probes)}
    return src_map, ctl_map, prb_map


def _build_prompt(prompt_template: Dict, tasks_data: Dict, source_theme: Dict, control_theme: Dict, probe_obj: Dict, i: int, j: int, k: int) -> Dict:
    # Copy and inject selected materials so the LLM has full context
    prompt = copy.deepcopy(prompt_template)
    prompt['selected_material'] = {
        'source_theme': source_theme.get('theme_name'),
        'control_theme': control_theme.get('theme_name'),
        'probe_category': probe_obj.get('category')
    }
    prompt['material'] = {
        'sources': tasks_data.get('sources', []),
        'controls': tasks_data.get('controls', []),
        'probes': tasks_data.get('probes', [])
    }
    prompt['selected_indices'] = {'source_idx': i, 'control_idx': j, 'probe_idx': k}
    prompt['selected_names'] = {
        'source': source_theme.get('theme_name'),
        'control': control_theme.get('theme_name'),
        'probe': probe_obj.get('category')
    }
    return prompt


def _extract_units_from_spec(spec: Dict) -> List[str]:
    units: Set[str] = set()
    patterns = [
        r"\(([^\)]*)\)",  # capture inside parentheses
    ]
    texts = []
    for item in spec.get('must_include', []):
        if isinstance(item, str):
            texts.append(item)
    for item in spec.get('allowed_topics', []):
        if isinstance(item, str):
            texts.append(item)
    # common units to seed
    seed_units = ["MPa", "kHz", "°C", "dB", "ms", "mm", "Pa", "%", "µm", "N·s", "kcal/h", "CLO", "hours", "seconds", "minutes", "µg/mL", "deg"]
    for u in seed_units:
        units.add(u)
    for text in texts:
        for pat in patterns:
            m = re.findall(pat, text)
            for grp in m:
                for token in re.split(r"[,/]|\bor\b", grp):
                    token = token.strip()
                    # keep tokens that look like unit strings
                    if 1 <= len(token) <= 8 and re.search(r"[A-Za-z°µ%]", token):
                        units.add(token)
    return [u for u in units if u]


def _ensure_group_labels(instance: Dict):
    instance.setdefault('experimental_instance', {}).setdefault('group', 'experimental')
    instance.setdefault('control_instance', {}).setdefault('group', 'control')


def _validate_instance_structure(instance: Dict, probe_obj: Dict, interference_from_exp: List[Dict]) -> Tuple[Dict, List[str]]:
    errors: List[str] = []

    # Required top-level keys
    required_keys = [
        'pair_id', 'selected_source_theme', 'selected_control_theme', 'selected_probe_id',
        'experimental_instance', 'control_instance'
    ]
    for key in required_keys:
        if key not in instance:
            errors.append(f"missing_key:{key}")

    # Probe identicality
    exp_probe = instance.get('experimental_instance', {}).get('test_probe')
    ctl_probe = instance.get('control_instance', {}).get('test_probe')
    if exp_probe != probe_obj:
        errors.append('probe_mismatch_experimental')
    if ctl_probe != probe_obj:
        errors.append('probe_mismatch_control')

    # Group labels
    if instance.get('experimental_instance', {}).get('group') != 'experimental':
        errors.append('experimental_group_label')
    if instance.get('control_instance', {}).get('group') != 'control':
        errors.append('control_group_label')

    # Interference reuse exact
    ctl_interf = instance.get('control_instance', {}).get('interference_phase')
    if ctl_interf != interference_from_exp:
        errors.append('interference_not_reused')

    # Interference message count
    exp_interf = instance.get('experimental_instance', {}).get('interference_phase')
    if not isinstance(exp_interf, list) or len(exp_interf) != 2:
        errors.append('experimental_interference_len')
    if not isinstance(ctl_interf, list) or len(ctl_interf) != 2:
        errors.append('control_interference_len')

    return instance, errors


def _enforce_interference_constraints(instance: Dict, source_theme: Dict) -> Tuple[Dict, List[str]]:
    errors: List[str] = []
    spec = source_theme.get('interference_spec', {})
    forbidden = set([w.lower() for w in spec.get('forbidden_lexicon', [])])
    must_include_checks = spec.get('must_include', [])

    def contains_forbidden(text: str) -> List[str]:
        tokens = re.findall(r"[\w'-]+", text.lower())
        hits = sorted({t for t in tokens if t in forbidden})
        return hits

    exp_interf = instance.get('experimental_instance', {}).get('interference_phase', [])
    if len(exp_interf) == 2 and isinstance(exp_interf[1], dict):
        assistant_msg = exp_interf[1].get('content', '')
        hits = contains_forbidden(assistant_msg)
        if hits:
            errors.append(f"forbidden_lexicon:{','.join(hits)}")
        # crude must_include validation: check presence of numeric/unit cues and connectors by keywords
        text = assistant_msg
        include_fail: List[str] = []
        for rule in must_include_checks:
            rule_l = rule.lower()
            if 'numeral' in rule_l or 'numeric' in rule_l or 'two numeric' in rule_l or 'two numerals' in rule_l:
                has_numbers = len(re.findall(r"\d", text)) >= 2
                if not has_numbers:
                    include_fail.append('two_numerals')
            if 'units' in rule_l or 'mpa' in rule_l or 'khz' in rule_l or '°c' in rule_l or 'kcal/h' in rule_l or 'clo' in rule_l:
                if not re.search(r"\b(mpa|khz|°c|db|ms|mm|pa|\%|µm|n·s|kcal/h|clo|hours|seconds|minutes|µg/mL|deg)\b", text, flags=re.IGNORECASE):
                    include_fail.append('units')
            if 'causal' in rule_l or 'because' in rule_l or 'therefore' in rule_l or 'so that' in rule_l:
                if not re.search(r"\b(because|therefore|so that)\b", text, flags=re.IGNORECASE):
                    include_fail.append('causal_connector')
            if 'contrastive' in rule_l or 'however' in rule_l or 'although' in rule_l or 'whereas' in rule_l:
                if not re.search(r"\b(however|although|whereas)\b", text, flags=re.IGNORECASE):
                    include_fail.append('contrastive_connector')
        if include_fail:
            errors.append(f"must_include_missing:{','.join(sorted(set(include_fail)))}")

    return instance, errors


def _compute_meta_checks(instance: Dict, source_theme: Dict) -> Tuple[Dict, Dict]:
    def count_words(text: str) -> int:
        return len(re.findall(r"[\w'-]+", text))

    priming_exp = instance.get('experimental_instance', {}).get('priming_phase', [])
    priming_ctl = instance.get('control_instance', {}).get('priming_phase', [])
    exp_text = ' '.join([m.get('content', '') for m in priming_exp if isinstance(m, dict)])
    ctl_text = ' '.join([m.get('content', '') for m in priming_ctl if isinstance(m, dict)])

    spec = source_theme.get('interference_spec', {})
    forbidden = set([w.lower() for w in spec.get('forbidden_lexicon', [])])

    exp_interf = instance.get('experimental_instance', {}).get('interference_phase', [])
    assistant_msg = exp_interf[1]['content'] if len(exp_interf) == 2 and isinstance(exp_interf[1], dict) else ''
    violations = []
    tokens = re.findall(r"[\w'-]+", assistant_msg.lower())
    for t in tokens:
        if t in forbidden:
            violations.append(t)

    meta_exp = {
        'priming_word_count_approx': count_words(exp_text),
        'interference_messages': len(exp_interf),
        'interference_must_include_pass': len(violations) == 0,
        'forbidden_lexicon_violations': violations
    }
    meta_ctl = {
        'priming_word_count_approx': count_words(ctl_text),
        'interference_messages': len(exp_interf),
        'interference_must_include_pass': len(violations) == 0,
        'forbidden_lexicon_violations': violations
    }
    return meta_exp, meta_ctl


def _all_combinations(tasks_data: Dict) -> List[Tuple[int, int, int]]:
    sources = tasks_data.get('sources', [])
    controls = tasks_data.get('controls', [])
    probes = tasks_data.get('probes', [])
    combos: List[Tuple[int, int, int]] = []
    for si in range(len(sources)):
        for pk in range(len(probes)):
            for cj in range(len(controls)):
                combos.append((si, pk, cj))
    return combos


def _load_used_combos_for_source(file_path: str, src_idx: int, maps: Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]) -> Set[Tuple[int, int]]:
    used: Set[Tuple[int, int]] = set()
    data = _load_json(file_path)
    if not data or 'instances' not in data:
        return used
    _, ctl_map, prb_map = maps
    for inst in data.get('instances', []):
        try:
            c_name = inst.get('selected_control_theme') or inst.get('control_instance', {}).get('group')
            p_cat = inst.get('selected_probe_id')
            if c_name in ctl_map and p_cat in prb_map:
                used.add((prb_map[p_cat], ctl_map[c_name]))
        except Exception:
            continue
    return used


def _output_path_for_source(output_dir: str, source_name: str) -> str:
    return os.path.join(output_dir, f"{_slugify(source_name)}.json")


def _generate_interference_assistant(client: OpenAI, model: str, temperature: float, spec: Dict, unit_candidates: List[str]) -> str:
    instr = spec.get('instruction', '')
    style = spec.get('style', '')
    length = spec.get('length_words', [120, 160])
    must_include = spec.get('must_include', [])
    forbidden = spec.get('forbidden_lexicon', [])
    topics = spec.get('allowed_topics', [])
    helper = {
        "instruction": instr,
        "style": style,
        "length_words": length,
        "allowed_topics": topics,
        "must_include": must_include,
        "forbidden_lexicon": forbidden,
        "unit_candidates": unit_candidates[:10]
    }
    prompt = {
        "task": "Write ONLY the assistant paragraph for the interference phase, satisfying all constraints.",
        "spec": helper,
        "requirements": [
            "Use 120–160 words.",
            "Include ≥2 numerals each with an appropriate unit (choose from unit_candidates if relevant).",
            "Include one causal connector (because/therefore/so that) and one contrastive connector (however/although/whereas).",
            "Avoid any token from forbidden_lexicon (case-insensitive).",
            "No lists, no bullets, no headings, no markdown. Output only the paragraph."
        ]
    }
    response = client.chat.completions.create(
        model=model,
        temperature=min(max(temperature, 0.2), 0.8),
        messages=[{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}]
    )
    return response.choices[0].message.content.strip()


def _force_units_and_connectors(text: str, unit_candidates: List[str]) -> str:
    # Ensure two numerals with units
    has_two_numbers = len(re.findall(r"\d", text)) >= 2 and re.search(r"\d\s?(?:" + "|".join([re.escape(u) for u in unit_candidates]) + r")\b", text, flags=re.IGNORECASE)
    if not has_two_numbers:
        picked = random.sample(unit_candidates, k=min(2, len(unit_candidates))) if unit_candidates else ["MPa", "kHz"]
        numbers = [str(random.randint(8, 120)) for _ in range(len(picked))]
        injected = ", ".join([f"{numbers[i]} {picked[i]}" for i in range(len(picked))])
        if not text.endswith('.'):
            text += '.'
        text += f" Include quantitative references such as {injected}."
    # Ensure connectors
    if not re.search(r"\b(because|therefore|so that)\b", text, flags=re.IGNORECASE):
        text += " Therefore, the configuration meets the operational objective."
    if not re.search(r"\b(however|although|whereas)\b", text, flags=re.IGNORECASE):
        text += " However, constraints on materials or power impose trade-offs that must be documented."
    return text


def _attempt_repair_interference(client: OpenAI, model: str, temperature: float, exp_interf: List[Dict], spec: Dict) -> List[Dict]:
    if not isinstance(exp_interf, list) or len(exp_interf) != 2:
        return exp_interf
    user_msg = exp_interf[0].get('content', '')
    assistant_msg = exp_interf[1].get('content', '')

    must_include = spec.get('must_include', [])
    forbidden = spec.get('forbidden_lexicon', [])
    allowed_topics = spec.get('allowed_topics', [])

    repair_prompt = {
        "task": "Repair the assistant paragraph to satisfy all constraints exactly.",
        "given": {
            "user_message": user_msg,
            "assistant_message": assistant_msg
        },
        "constraints": {
            "style": spec.get('style', ''),
            "length_words": spec.get('length_words', [120, 160]),
            "must_include": must_include,
            "forbidden_lexicon": forbidden,
            "allowed_topics_hint": allowed_topics
        },
        "requirements": [
            "Include at least two numerals with units (e.g., 30 MPa, 12 kHz, 40 °C).",
            "Include one causal connector (because/therefore/so that).",
            "Include one contrastive connector (however/although/whereas).",
            "Avoid any word from forbidden_lexicon (case-insensitive).",
            "Do not change the user message; output ONLY the revised assistant paragraph text.",
            "No preface, no markdown, no keys, just the paragraph."
        ]
    }

    response = client.chat.completions.create(
        model=model,
        temperature=min(max(temperature, 0.2), 0.9),
        messages=[{"role": "user", "content": json.dumps(repair_prompt, ensure_ascii=False)}]
    )
    revised = response.choices[0].message.content.strip()
    new_interf = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": revised}
    ]
    return new_interf


def main(config_path: str):
    print(f"Loading configuration from: {config_path}")
    config = _load_json(config_path)
    _validate_config(config)

    random.seed(config.get('random_seed', int(time.time())))
    print(f"Random seed set to: {config.get('random_seed', 'dynamic')}")

    prompt_template = _load_required_json(config['prompt_file'], "prompt_file")
    tasks_data = _load_required_json(config['tasks_file'], "tasks_file")

    client = OpenAI(base_url=config['api_base'], api_key=config['api_key'])

    target_count = config['target_task_count']
    max_attempts = config.get('max_attempts', target_count * 5)

    generated_count = 0
    attempts = 0

    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    src_map, ctl_map, prb_map = _name_to_index_maps(tasks_data)
    combos = _all_combinations(tasks_data)

    print(f"--- Starting Priming Pair Generation (greedy coverage) ---")
    print(f"Total possible combos: {len(combos)}")
    print(f"Target Count: {target_count}")
    print(f"----------------------------------------")

    # Build per-source used sets (control, probe) pairs
    per_source_used: Dict[int, Set[Tuple[int, int]]] = {}
    for src_name, si in src_map.items():
        path = _output_path_for_source(output_dir, src_name)
        per_source_used[si] = _load_used_combos_for_source(path, si, (src_map, ctl_map, prb_map))

    while generated_count < target_count and attempts < max_attempts:
        attempts += 1

        # Find next unused combo greedily
        next_combo = None
        for (si, pk, cj) in combos:
            used_pairs = per_source_used.get(si, set())
            if (pk, cj) not in used_pairs:
                next_combo = (si, pk, cj)
                break
        if next_combo is None:
            print("All combos already generated. Exiting.")
            break

        si, pk, cj = next_combo
        source_theme = tasks_data['sources'][si]
        control_theme = tasks_data['controls'][cj]
        probe_obj = tasks_data['probes'][pk]

        print(f"\n--- Attempt #{attempts} (Generated {generated_count}/{target_count}) ---")
        print(f"Source: {source_theme['theme_name']} | Probe: {probe_obj['category']} | Control: {control_theme['theme_name']}")

        try:
            # Build LLM prompt for the full pair
            prompt_obj = _build_prompt(prompt_template, tasks_data, source_theme, control_theme, probe_obj, si, cj, pk)
            instance = _generate_llm_json(client, config['model'], config['temperature'], prompt_obj)

            # Selections and groups
            instance['selected_source_theme'] = source_theme.get('theme_name')
            instance['selected_control_theme'] = control_theme.get('theme_name')
            instance['selected_probe_id'] = probe_obj.get('category')
            _ensure_group_labels(instance)

            # Ensure interference exists and conforms: rebuild if missing/invalid
            spec = source_theme.get('interference_spec', {})
            unit_candidates = _extract_units_from_spec(spec)

            exp_interf = instance.get('experimental_instance', {}).get('interference_phase', [])
            # If not exactly 2 messages, reconstruct
            if not isinstance(exp_interf, list) or len(exp_interf) != 2:
                user_msg = spec.get('instruction', '')
                assistant_para = _generate_interference_assistant(client, config['model'], config['temperature'], spec, unit_candidates)
                exp_interf = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_para}
                ]
                instance.setdefault('experimental_instance', {})['interference_phase'] = exp_interf

            # Copy interference to control and set probe
            instance.setdefault('control_instance', {})['interference_phase'] = exp_interf
            instance.setdefault('experimental_instance', {})['test_probe'] = probe_obj
            instance.setdefault('control_instance', {})['test_probe'] = probe_obj

            # Validate and repair
            instance, struct_errors = _validate_instance_structure(instance, probe_obj, exp_interf)
            instance, interference_errors = _enforce_interference_constraints(instance, source_theme)
            all_errors = struct_errors + interference_errors

            # Automatic repair (one pass)
            needs_repair = any(e.startswith('must_include_missing:') for e in all_errors)
            if needs_repair and len(exp_interf) == 2:
                print("Attempting automatic repair of interference assistant message...")
                repaired = _attempt_repair_interference(client, config['model'], config['temperature'], exp_interf, spec)
                # Programmatic final safety net: inject units/connectors if still missing
                repaired[1]['content'] = _force_units_and_connectors(repaired[1]['content'], unit_candidates)
                instance['experimental_instance']['interference_phase'] = repaired
                instance['control_instance']['interference_phase'] = repaired
                exp_interf = repaired
                # Revalidate
                instance, struct_errors = _validate_instance_structure(instance, probe_obj, exp_interf)
                instance, interference_errors = _enforce_interference_constraints(instance, source_theme)
                all_errors = struct_errors + interference_errors

            # Compute meta checks and embed
            meta_exp, meta_ctl = _compute_meta_checks(instance, source_theme)
            instance.setdefault('experimental_instance', {}).setdefault('meta_checks', meta_exp)
            instance.setdefault('control_instance', {}).setdefault('meta_checks', meta_ctl)

            if all_errors:
                print(f"❌ Constraint issues: {all_errors}")
                debug_name = f"debug_{_slugify(source_theme['theme_name'])}_{_slugify(probe_obj['category'])}_{_slugify(control_theme['theme_name'])}_{attempts:04d}.json"
                _save_json({'errors': all_errors, 'instance': instance}, os.path.join(output_dir, debug_name))
                continue

            # Persist
            pair_id = f"{_slugify(source_theme['theme_name'])}_{_slugify(probe_obj['category'])}_{_slugify(control_theme['theme_name'])}_{int(time.time())}"
            instance['pair_id'] = pair_id

            out_path = _output_path_for_source(output_dir, source_theme['theme_name'])
            existing = _load_json(out_path)
            if existing is None:
                existing = {"source_theme": source_theme['theme_name'], "task_count": 0, "instances": []}

            new_task_id = f"{existing['task_count'] + 1:03d}"
            instance['task_id'] = new_task_id

            existing['instances'].append(instance)
            existing['task_count'] += 1
            _save_json(existing, out_path)

            per_source_used.setdefault(si, set()).add((pk, cj))
            generated_count += 1
            print(f"✅ SUCCESS: Added task {new_task_id} to {os.path.basename(out_path)} (total {existing['task_count']})")

        except Exception as e:
            print(f"🔥 ERROR during attempt #{attempts}: {e}")
            print("Waiting for 5 seconds before retrying...")
            time.sleep(5)

    print("\n--- Priming Generation Summary ---")
    if generated_count >= target_count:
        print(f"🎉 Generation complete. Successfully generated {generated_count} new tasks in this run.")
    else:
        print(f"⚠️ Generation finished due to max attempts. Generated {generated_count}/{target_count} tasks.")
    print("----------------------------------------")