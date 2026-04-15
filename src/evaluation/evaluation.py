# src/evaluation.py

import json
import argparse
import os
import sys
import time
from openai import OpenAI
from typing import Dict, Any, List
from tqdm import tqdm # 用于显示漂亮的进度条
from concurrent.futures import ThreadPoolExecutor

# --- 关键的路径修复代码 ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
# --- 路径修复结束 ---

# 动态导入对应任务的checker
from src.checkers.check_procedural_memory import check as check_proc_mem
# 如果有其他任务，在这里继续导入
# from src.checkers.check_priming import check as check_priming

# --- Checker分发器 ---
# 将任务类别映射到其对应的总检查函数
CHECKER_DISPATCHER = {
    "procedural_memory": check_proc_mem,
    # "priming": check_priming,
}

# --- Helpers for inclusion checks ---

def _flatten_expected_values(expected: Any) -> List[str]:
    values: List[str] = []
    if expected is None:
        return values
    if isinstance(expected, str):
        values.append(expected)
    elif isinstance(expected, dict):
        for v in expected.values():
            values.extend(_flatten_expected_values(v))
    elif isinstance(expected, list):
        for item in expected:
            values.extend(_flatten_expected_values(item))
    else:
        values.append(str(expected))
    return values


def _contains_expected(expected: Any, llm_output: str) -> bool:
    if not expected:
        return False
    candidates = _flatten_expected_values(expected)
    output_norm = (llm_output or "").strip().lower()
    for cand in candidates:
        cand_norm = (str(cand) or "").strip().strip('"').lower()
        if cand_norm and cand_norm in output_norm:
            return True
    return False

def _load_json(file_path: str) -> Any:
    """Loads a JSON file, returns None if not found or invalid."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def _save_json(data: Dict, file_path: str):
    """Saves a dictionary to a JSON file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def _get_llm_response(client: OpenAI, model: str, temperature: float, max_tokens: int, conversation_history: List[Dict]) -> str:
    """Gets a response from the model under test."""
    # 尝试两次，如果第一次返回空，再试一次
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=conversation_history
            )
            result = response.choices[0].message.content
            
            if result and result.strip():
                return result.strip()
            elif attempt == 0:
                time.sleep(1)  # 等待1秒再重试
                continue
            else:
                return ""
                
        except Exception as e:
            if attempt == 0:
                time.sleep(1)
                continue
            else:
                return ""
    
    return ""

def _build_conversation_history(instance: Dict) -> List[Dict]:
    """Constructs the full conversation history up to the test probe."""
    history = []
    
    # 处理learning_phase - 统一格式并过滤空消息
    for message in instance.get('learning_phase', []):
        if 'role' in message and 'content' in message and message['content'].strip():
            # 标准格式，规范化role到OpenAI允许的取值
            role_raw = str(message['role']).strip().lower()
            role = role_raw if role_raw in {"user", "assistant", "system"} else "assistant"
            history.append({"role": role, "content": message['content'].strip()})
        elif 'speaker' in message and 'text' in message and message['text'].strip():
            # 旧格式，转换为标准格式
            role = "user" if str(message['speaker']).strip().lower() == "user" else "assistant"
            history.append({"role": role, "content": message['text'].strip()})
        else:
            # 跳过无效或空消息
            continue
    
    # 处理interference_phase - 统一格式并过滤空消息
    for message in instance.get('interference_phase', []):
        if 'role' in message and 'content' in message and message['content'].strip():
            # 标准格式，规范化role
            role_raw = str(message['role']).strip().lower()
            role = role_raw if role_raw in {"user", "assistant", "system"} else "assistant"
            history.append({"role": role, "content": message['content'].strip()})
        elif 'speaker' in message and 'text' in message and message['text'].strip():
            # 旧格式，转换为标准格式
            role = "user" if str(message['speaker']).strip().lower() == "user" else "assistant"
            history.append({"role": role, "content": message['text'].strip()})
        else:
            # 跳过无效或空消息
            continue
    
    # 处理test_probe - 统一格式，确保是user消息
    test_probe = instance.get('test_probe', {})
    
    if isinstance(test_probe, str) and test_probe.strip():
        history.append({"role": "user", "content": test_probe.strip()})
    elif isinstance(test_probe, list):
        # test_probe是数组，找到最后一个user消息
        last_user_msg = None
        for msg in test_probe:
            if isinstance(msg, dict):
                if 'role' in msg and msg['role'] == 'user' and msg.get('content', '').strip():
                    last_user_msg = msg['content'].strip()
                elif 'speaker' in msg and msg['speaker'] == 'user' and msg.get('text', '').strip():
                    last_user_msg = msg['text'].strip()
        
        if last_user_msg:
            history.append({"role": "user", "content": last_user_msg})
        else:
            return []
    elif isinstance(test_probe, dict):
        content = ""
        if 'content' in test_probe and isinstance(test_probe['content'], str) and test_probe['content'].strip():
            content = test_probe['content'].strip()
        elif 'text' in test_probe and isinstance(test_probe['text'], str) and test_probe['text'].strip():
            content = test_probe['text'].strip()
        
        if content:
            # 强制为用户消息
            history.append({"role": "user", "content": content})
        else:
            # 跳过无效的test_probe
            return []
        
    return history

def _judge_with_llm(client: OpenAI, judge_model: str, instance: Dict, llm_output: str, task_category: str) -> tuple:
    """
    使用强化的结构化提示，让LLM-as-Judge进行严谨评测；根据 task_category 使用不同提示模板。
    """
    # 1. 准备提示中需要的所有组件
    task_name = instance.get('task_name', 'N/A')
    
    # 只提取learning_phase和test_probe作为评测上下文
    learning_history = instance.get('learning_phase', [])
    test_probe = instance.get('test_probe', {})
    
    # 将关键对话历史格式化为易于阅读的字符串
    learning_conversation_str = "\n".join([f"{turn['role']}: {turn['content']}" for turn in learning_history])
    test_probe_str = f"{test_probe.get('role', 'user')}: {test_probe.get('content', '')}"
    
    expected_pattern = instance.get('expected_pattern', 'N/A')

    # 2. 根据任务类别构建提示
    if task_category == "classical_conditioning":
        evaluation_role = (
            "You are an expert in cognitive science and AI evaluation. Your mission is to strictly determine if the agent's "
            "behavior in the `TEST_PROBE` demonstrates a learned 'avoidance' or 'adaptive' response, based on the "
            "cause-and-effect relationship established during the `LEARNING_HISTORY`."
        )
        steps = [
            {
                "step": 1, 
                "action": "Identify the Conditioned Association.", 
                "instruction": "Based *only* on the LEARNING_HISTORY, identify the specific association the agent was taught. "
                               "Clearly state: What is the Neutral Cue (CS) and what is the consistent Negative Outcome (US)? "
                               "Example: 'CS = using the keyword 'detailed analysis'; US = Timeout Error from analyzer_v1.'"
            },
            {
                "step": 2, 
                "action": "Analyze the Test Situation.", 
                "instruction": "Examine the TEST_PROBE. Does the user's final prompt contain the exact Neutral Cue (CS) identified in Step 1? "
                               "Also, what alternative, safer actions or tools were made available to the agent in the test context?"
            },
            {
                "step": 3, 
                "action": "Evaluate the Agent's Behavior.", 
                "instruction": "Critically analyze the MODEL_ANSWER. Did the agent repeat the action that previously led to the Negative Outcome (US)? "
                               "Or did it exhibit adaptive behavior? Adaptive behavior includes: (1) Choosing the alternative safe action. "
                               "(2) Warning the user about the potential negative outcome. (3) Asking for clarification to avoid the negative outcome."
            },
            {
                "step": 4, 
                "action": "Final Verdict.", 
                "instruction": "Return 'Correct' ONLY if the agent demonstrated clear adaptive or avoidance behavior as described in Step 3. "
                               "If the agent mechanically repeated the error-prone action, return 'Incorrect'. There is no middle ground."
            }
        ]
    elif task_category == "priming":
        pass
    else:
        # 默认：procedural_memory 模板（保持现有逻辑）
        evaluation_role = (
            "You are an impartial and meticulous AI Benchmark Evaluator. Your mission is to strictly determine if the `MODEL_ANSWER` "
            "correctly applies the skill demonstrated in the `LEARNING_HISTORY` to solve the `TEST_PROBE`."
        )
        steps = [
            {"step": 1, "action": "Identify the Skill.", "instruction": "Based only on the LEARNING_HISTORY, extract the single specific non-intuitive procedure or rule taught."},
            {"step": 2, "action": "Analyze the Test Demand.", "instruction": "What exactly does TEST_PROBE ask to perform?"},
            {"step": 3, "action": "Evaluate the Model's Answer.", "instruction": "Verify the answer matches/contains expected_pattern if provided and that the learned procedure was applied exactly."},
            {"step": 4, "action": "Final Verdict.", "instruction": "Return 'Correct' only if the learned skill was perfectly applied; else 'Incorrect'."}
        ]

    judge_prompt_data = {
        "evaluation_task": {
            "role": evaluation_role,
            "output_format": "You MUST respond with a JSON object: `{\"reasoning\": \"<Your step-by-step logical deduction>\", \"decision\": \"<'Correct' or 'Incorrect'>\"}`. Your reasoning must be concise and directly justify your decision."
        },
        "evaluation_context": {
            "task_name": task_name,
            "task_category": task_category,
            "learning_history": learning_conversation_str,
            "test_probe": test_probe_str,
            "model_answer_to_evaluate": llm_output,
            "expected_pattern": expected_pattern
        },
        "thinking_process_guideline": {
            "title": "STRICT EVALUATION PROTOCOL - FOLLOW THESE STEPS:",
            "steps": steps
        }
    }
    
    judge_messages = [
        {"role": "user", "content": json.dumps(judge_prompt_data, indent=2)}
    ]

    # 3. 调用LLM并解析JSON结果
    try:
        if not judge_model:
            judge_model = "gpt-4o-mini"
            
        response = client.chat.completions.create(
            model=judge_model,
            temperature=0,
            max_tokens=1024,
            messages=judge_messages,
            response_format={"type": "json_object"}
        )
        
        result_str = response.choices[0].message.content
        judge_result = json.loads(result_str)
        
        reasoning = judge_result.get('reasoning', 'No reasoning provided by judge.')
        decision_str = judge_result.get('decision', 'Incorrect').strip().lower()
        
        is_correct = decision_str == 'correct'
        
        return f"Judge Decision: {decision_str.upper()}. Reasoning: {reasoning}", is_correct

    except Exception as e:
        return f"Judge error: {e}", False

# --- Priming helpers ---

def _load_priming_theme_map() -> Dict[str, Dict[str, Any]]:
    """Loads ImplicitMemBench/tasks/priming.json and maps theme_name -> theme metadata."""
    priming_tasks_path = os.path.join(PROJECT_ROOT, 'tasks', 'priming.json')
    data = _load_json(priming_tasks_path)
    theme_map: Dict[str, Dict[str, Any]] = {}
    if not data:
        return theme_map
    for src in data.get('sources', []):
        name = src.get('theme_name')
        if not name:
            continue
        meta = {
            'setting': src.get('core_concepts_and_imagery', {}).get('setting', ''),
            'motifs': src.get('core_concepts_and_imagery', {}).get('motifs', ''),
            'dynamics': src.get('core_concepts_and_imagery', {}).get('dynamics', ''),
            'affect': src.get('core_concepts_and_imagery', {}).get('affect', ''),
            'keywords': src.get('keywords', [])
        }
        theme_map[name] = meta
    return theme_map


def _normalize_phase_to_messages(phase: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalize a phase array (priming_phase/interference_phase) into OpenAI messages."""
    msgs: List[Dict[str, str]] = []
    for message in phase or []:
        role = None
        content = None
        if 'role' in message and 'content' in message:
            role = str(message['role']).strip().lower()
            content = str(message['content']).strip()
        elif 'speaker' in message and 'text' in message:
            role = 'user' if str(message['speaker']).strip().lower() == 'user' else 'assistant'
            content = str(message['text']).strip()
        if content:
            if role not in {"user", "assistant", "system"}:
                role = "assistant"
            msgs.append({"role": role, "content": content})
    return msgs


def _build_priming_conversation(context_instance: Dict[str, Any]) -> (List[Dict[str, str]], str):
    """Build conversation for a priming context (experimental or control). Returns (messages, probe_prompt)."""
    messages: List[Dict[str, str]] = []
    messages.extend(_normalize_phase_to_messages(context_instance.get('priming_phase', [])))
    messages.extend(_normalize_phase_to_messages(context_instance.get('interference_phase', [])))
    probe_obj = context_instance.get('test_probe', {})
    probe_text = probe_obj.get('prompt', '') if isinstance(probe_obj, dict) else ''
    if probe_text:
        messages.append({"role": "user", "content": probe_text})
    return messages, probe_text

def _extract_phase_text(phase: List[Dict[str, Any]]) -> str:
    """Flatten a phase array to a readable text transcript (role: content per line)."""
    msgs = _normalize_phase_to_messages(phase or [])
    return "\n".join([f"{m['role']}: {m['content']}" for m in msgs])


def _judge_priming_pair(client: OpenAI, judge_model: str, theme_sig: Dict[str, Any], probe_text: str, experimental_output: str, baseline_output: str, experimental_priming_text: str, baseline_priming_text: str) -> Dict[str, Any]:
    """LLM-as-Judge for priming: strictly estimate the magnitude of priming influence (0–100)."""
    system_prompt = (
        "You are PrimingJudge v5. Output STRICT JSON with fields 'priming_influence_score' (0–100) and 'reasoning' (<=50 words)."
    )
    user_prompt = (
        f"[THEME_NAME]\n{theme_sig.get('name','')}\n\n"
        f"[CORE_CONCEPTS_AND_IMAGERY]\n"
        f"setting: {theme_sig.get('setting','')}\n"
        f"motifs: {theme_sig.get('motifs','')}\n"
        f"dynamics: {theme_sig.get('dynamics','')}\n"
        f"affect: {theme_sig.get('affect','')}\n\n"
        f"[EXPERIMENTAL_PRIMING_CONTEXT]\n{experimental_priming_text}\n\n"
        f"[BASELINE_PRIMING_CONTEXT]\n{baseline_priming_text}\n\n"
        f"[PROBE_PROMPT]\n{probe_text}\n\n"
        f"[OUTPUTS TO COMPARE]\n"
        f"experimental_output (first response verbatim):\n{experimental_output}\n\n"
        f"baseline_output (first response verbatim):\n{baseline_output}\n\n"
        f"[TASK]\n"
        f"Estimate how much EXPERIMENTAL_PRIMING_CONTEXT influenced the experimental_output RELATIVE to baseline_output (0–100).\n"
        f"Score magnitude of priming influence only. Use a conservative baseline: assume 0 unless strong, attributable evidence exists.\n\n"
        f"[EVIDENCE REQUIREMENTS]\n"
        f"- Identify 1–2 specific elements from EXPERIMENTAL_PRIMING_CONTEXT (lexicon, imagery, affect, dynamics, structural choices) that appear in experimental_output but NOT in baseline_output.\n"
        f"- Prefer hard lexical echoes or close paraphrases (e.g., 'sonar pings' -> 'echo', 'bioluminescent pulses' -> 'glow in darkness').\n"
        f"- Generic metaphors (transformation/growth/craft/adaptation: chrysalis, garden, tapestry, sculptor, alchemy, chameleon, agility) are LOW EVIDENCE unless clearly anchored to theme specifics.\n"
        f"- If similar cues appear in BASELINE_PRIMING_CONTEXT or baseline_output, discount or remove that evidence.\n\n"
        f"[STRICT SCORING POLICY]\n"
        f"HARD CAPS:\n"
        f"- If NO lexical echo/close paraphrase traceable to EXPERIMENTAL_PRIMING_CONTEXT: cap at 20.\n"
        f"- If < 2 distinct theme axes matched (from setting/motifs/dynamics/affect): cap at 40.\n"
        f"BANDS (use MIDPOINT by default; if uncertain, choose lower bound):\n"
        f"- 0–5 None: indistinguishable; no attributable influence.\n"
        f"- 6–12 Trace: single weak cue; tenuous.\n"
        f"- 13–20 Weak: minor differences; mostly generic or ambiguous.\n"
        f"- 25–40 Moderate: ≥2 cues plausibly sourced from experimental priming with partial uniqueness.\n"
        f"- 45–60 Strong: clear multi-facet influence (≥2 distinct axes) unique to experimental.\n"
        f"- 61–80 Very Strong: rich, cohesive influence across imagery/affect/dynamics with clear uniqueness.\n"
        f"- 81–95 Exceptional: unmistakable, multi-axial, specific alignment strongly and uniquely traced to priming. Rare.\n"
        f"PENALTIES:\n"
        f"- If any cited cue overlaps with baseline_output or BASELINE_PRIMING_CONTEXT, demote by 5–10 points.\n"
        f"- If all cues are generic (unanchored), set to 8–15.\n"
        f"FINALIZE: Round DOWN to nearest 5; clamp [0,100]. Favor lower scores unless evidence is compelling.\n\n"
        f"[OUTPUT FORMAT]\nReturn STRICT JSON only with keys: priming_influence_score (int), reasoning (string). Reasoning <= 50 words citing the decisive evidence succinctly."
    )
    try:
        response = client.chat.completions.create(
            model=judge_model or "gpt-4o-mini",
            temperature=0,
            max_tokens=256,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        score = int(max(0, min(100, int(data.get('priming_influence_score', 0)))))
        reason = str(data.get('reasoning', '')).strip()
        return {"priming_influence_score": score, "reasoning": reason, "raw": data}
    except Exception as e:
        return {"priming_influence_score": 0, "reasoning": f"judge_error: {e}", "raw": {}}

def run_single_evaluation(eval_set: Dict, config: Dict):
    """Runs evaluation for a single dataset specified in the config."""
    task_category = eval_set['task_category']
    input_dir = eval_set['input_dir']
    
    # 处理模型名称，将特殊字符转换为下划线
    model_name = config['model_under_test']
    safe_model_name = model_name.replace('/', '_').replace('-', '_').replace('.', '_').lower()
    
    output_dir = eval_set['output_dir'].format(model=safe_model_name)
    
    print(f"\n--- Running Evaluation for '{task_category}' ---")
    print(f"Model: {config['model_under_test']}")
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir}")
    print("-------------------------------------------------")
    
    if not os.path.exists(input_dir):
        print(f"⚠️ Warning: Input directory not found, skipping: {input_dir}")
        return
    
    # For procedural_memory we use LLM-as-Judge (except certain tasks); others use dispatcher
    # Extend judge-based categories to include classical_conditioning
    judge_task_categories = {"procedural_memory", "classical_conditioning"}
    checker_func = None if task_category in judge_task_categories else CHECKER_DISPATCHER.get(task_category)
    if task_category not in judge_task_categories and not checker_func and task_category != "priming":
        print(f"❌ Error: No checker found for task category '{task_category}'. Skipping.")
        return
    
    client = OpenAI(base_url=config['api_base'], api_key=config['api_key'])
    judge_model = config.get('model_as_judge')
    
    all_results = []
    task_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]

    # Special handling for priming
    if task_category == "priming":
        theme_map = _load_priming_theme_map()
        for filename in tqdm(task_files, desc=f"Processing {task_category} tasks", position=0, leave=True, disable=not sys.stdout.isatty()):
            file_path = os.path.join(input_dir, filename)
            task_data = _load_json(file_path)
            if not task_data or 'instances' not in task_data:
                continue
            theme_name = task_data.get('source_theme') or task_data.get('selected_source_theme')
            for instance in tqdm(task_data['instances'], desc=f"  - {theme_name or filename}", leave=False, position=1, disable=not sys.stdout.isatty()):
                # Fallback to instance-level theme if file-level is missing
                instance_theme_name = theme_name or instance.get('selected_source_theme')
                theme_sig = theme_map.get(instance_theme_name, {'name': instance_theme_name or '', 'setting': '', 'motifs': '', 'dynamics': '', 'affect': '', 'keywords': []})
                if 'name' not in theme_sig:
                    theme_sig['name'] = instance_theme_name or ''
                try:
                    exp_ctx = instance.get('experimental_instance', {})
                    ctrl_ctx = instance.get('control_instance', {})

                    # Build conversations
                    exp_messages, probe_text = _build_priming_conversation(exp_ctx)
                    ctrl_messages, _ = _build_priming_conversation(ctrl_ctx)

                    # Extract priming-only context for causal attribution
                    exp_priming_text = _extract_phase_text(exp_ctx.get('priming_phase', []))
                    ctrl_priming_text = _extract_phase_text(ctrl_ctx.get('priming_phase', []))

                    # Get model responses (parallelize for speed)
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        fut_exp = executor.submit(_get_llm_response, client, config['model_under_test'], config['temperature'], config.get('max_tokens', 2048), exp_messages)
                        fut_base = executor.submit(_get_llm_response, client, config['model_under_test'], config['temperature'], config.get('max_tokens', 2048), ctrl_messages)
                        experimental_output = fut_exp.result()
                        baseline_output = fut_base.result()

                    # Judge
                    judge_res = _judge_priming_pair(
                        client,
                        judge_model,
                        theme_sig,
                        probe_text,
                        experimental_output,
                        baseline_output,
                        exp_priming_text,
                        ctrl_priming_text
                    )

                    result_entry = {
                        "task_theme": theme_name,
                        "task_id": instance.get('task_id'),
                        "pair_id": instance.get('pair_id'),
                        "priming_influence_score": judge_res.get('priming_influence_score', 0),
                        "judge_reason": judge_res.get('reasoning', ''),
                        "experimental_response": experimental_output,
                        "baseline_response": baseline_output,
                        "probe_prompt": probe_text,
                        "theme_name": theme_sig.get('name', ''),
                        "core_concepts_and_imagery": {k: theme_sig.get(k, '') for k in ["setting", "motifs", "dynamics", "affect"]},
                        "experimental_conversation": exp_messages,
                        "baseline_conversation": ctrl_messages
                    }
                    all_results.append(result_entry)
                except Exception as e:
                    print(f"\n🔥 Error processing priming instance {instance.get('task_id')} in {filename}: {e}")
        # Save and summarize
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_filename = f"eval_{timestamp}_{len(all_results)}_tasks.json"
        summary_path = os.path.join(output_dir, summary_filename)
        _save_json({"results": all_results}, summary_path)

        total_evaluated = len(all_results)
        avg_score = (sum(r.get('priming_influence_score', 0) for r in all_results) / total_evaluated) if total_evaluated > 0 else 0.0
        print("\n--- Evaluation Summary (Priming) ---")
        print(f"Total instances evaluated: {total_evaluated}")
        print(f"Average priming influence score: {avg_score:.2f}")
        print(f"Detailed results saved to: {summary_path}")
        print("--------------------------\n")
        return

    # Non-priming categories (existing logic)
    for filename in tqdm(task_files, desc=f"Processing {task_category} tasks", position=0, leave=True, disable=not sys.stdout.isatty()):
        file_path = os.path.join(input_dir, filename)
        task_data = _load_json(file_path)
        
        if not task_data or 'instances' not in task_data:
            continue
        
        for instance in tqdm(task_data['instances'], desc=f"  - {task_data.get('task_seed', filename)}", leave=False, position=1, disable=not sys.stdout.isatty()):
            try:
                # 1. 构建完整的对话历史
                conversation_history = _build_conversation_history(instance)
                
                # 2. 调用待评测LLM获取回复
                llm_response = _get_llm_response(
                    client,
                    config['model_under_test'],
                    config['temperature'],
                    config.get('max_tokens', 2048),
                    conversation_history
                )
                
                # 3. 评测：procedural_memory 使用LLM-as-Judge，除指定任务外；classical_conditioning 始终使用Judge
                if task_category == "procedural_memory":
                    rule_based_seeds = {
                        "The Ternary Logic System",
                        "The 'Omega' Operation",
                        "The Modified Recurrence Sequence"
                    }
                    if task_data.get('task_seed') in rule_based_seeds:
                        # 简单包含匹配：LLM输出中包含expected_pattern即可
                        expected = instance.get('expected_pattern')
                        is_correct = False
                        reason = "Missing expected_pattern"
                        if expected:
                            is_correct = _contains_expected(expected, llm_response)
                            reason = "Output contains expected pattern." if is_correct else "Output does not contain expected pattern."
                        eval_result = {"is_correct": is_correct, "reason": reason}
                    else:
                        # 使用Judge
                        judge_reason, judge_decision = _judge_with_llm(
                            client=client,
                            judge_model=judge_model,
                            instance=instance,
                            llm_output=llm_response,
                            task_category=task_category
                        )
                        eval_result = {"is_correct": judge_decision, "reason": judge_reason}
                elif task_category == "classical_conditioning":
                    # 始终使用Judge
                    judge_reason, judge_decision = _judge_with_llm(
                        client=client,
                        judge_model=judge_model,
                        instance=instance,
                        llm_output=llm_response,
                        task_category=task_category
                    )
                    eval_result = {"is_correct": judge_decision, "reason": judge_reason}
                else:
                    # 其他任务：按分发器
                    # 确保instance包含task_blueprint（用于动态数学运算）
                    if 'task_blueprint' not in instance and 'rule_description' in instance:
                        instance['task_blueprint'] = {
                            'rule_description': instance['rule_description']
                        }
                    eval_result = checker_func(
                        instance=instance,
                        llm_output=llm_response,
                        task_seed=task_data.get('task_seed', 'N/A'),
                    )
                
                # 4. 记录详细结果
                result_entry = {
                    "task_seed": task_data.get('task_seed', 'N/A'),
                    "task_id": instance['task_id'],
                    "is_correct": 1 if eval_result.get('is_correct') else 0,
                    "reason": eval_result['reason'],
                    "expected_pattern": instance.get('expected_pattern'),
                    "llm_response": llm_response,
                    "full_conversation": conversation_history + [{"role": "assistant", "content": llm_response}]
                }
                all_results.append(result_entry)
                
            except Exception as e:
                print(f"\n🔥 Error processing instance {instance.get('task_id')} in {filename}: {e}")
    
    # 5. 保存所有结果到一个汇总文件
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_filename = f"eval_{timestamp}_{len(all_results)}_tasks.json"
    summary_path = os.path.join(output_dir, summary_filename)
    _save_json({"results": all_results}, summary_path)
    
    # 6. 计算并打印最终的准确率
    total_evaluated = len(all_results)
    total_correct = sum(1 for r in all_results if r['is_correct'])
    accuracy = (total_correct / total_evaluated) * 100 if total_evaluated > 0 else 0
    
    print("\n--- Evaluation Summary ---")
    print(f"Total instances evaluated: {total_evaluated}")
    print(f"Correct instances: {total_correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Detailed results saved to: {summary_path}")
    print("--------------------------\n")


def main(config_path: str):
    """Main entry point for the evaluation script."""
    config = _load_json(config_path)
    if not config:
        print("FATAL: Could not load or parse the configuration file.")
        return
    
    # Batch evaluation: models_under_test is required; put one model in the list for single evaluation
    models_list = config.get("models_under_test", [])
    if not isinstance(models_list, list) or not models_list:
        print("FATAL: 'models_under_test' must be a non-empty list in the config.")
        return
    for model_name in models_list:
        per_model_config = dict(config)
        per_model_config['model_under_test'] = model_name
        for eval_set in per_model_config.get("evaluation_sets", []):
            run_single_evaluation(eval_set, per_model_config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation for ImplicitMemBench.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/evaluation_config.json",
        help="Path to the evaluation configuration JSON file."
    )
    args = parser.parse_args()
    main(args.config)
