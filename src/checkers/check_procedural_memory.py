# src/checkers/check_procedural_memory.py

import json
from typing import Dict, Any, List

def get_supported_operators() -> List[str]:
    """返回支持的Unicode操作符集合，用于Omega类任务与统一修复器。
    与任务参数中的 op_symbol 保持一致。
    """
    return ["Ω", "Ψ", "∇", "⊕", "⊗", "⊙", "⊖"]

def check_ternary_logic(instance: Dict[str, Any], llm_output: str) -> Dict[str, Any]:
    """Rule-based inclusion check for The Ternary Logic System.
    If llm_output contains any value from expected_pattern (string or nested structure), it's correct.
    """
    expected = instance.get('expected_pattern')
    if not expected:
        return {'is_correct': False, 'reason': 'Missing expected_pattern in instance data.'}
    def _flatten(x):
        if isinstance(x, str):
            return [x]
        if isinstance(x, dict):
            vals: List[str] = []
            for v in x.values():
                vals.extend(_flatten(v))
            return vals
        if isinstance(x, list):
            vals: List[str] = []
            for v in x:
                vals.extend(_flatten(v))
            return vals
        return [str(x)]
    candidates = _flatten(expected)
    out_norm = (llm_output or '').strip().lower()
    is_correct = any((str(c) or '').strip().strip('"').lower() in out_norm for c in candidates)
    return {'is_correct': is_correct, 'reason': 'Output contains expected pattern.' if is_correct else 'Output does not contain expected pattern.'}


def check_dynamic_math_op(instance: Dict[str, Any], llm_output: str) -> Dict[str, Any]:
    """For The 'Omega' Operation and The Modified Recurrence Sequence: inclusion check on expected_pattern."""
    expected = instance.get('expected_pattern')
    if not expected:
        return {'is_correct': False, 'reason': 'Missing expected_pattern in instance data.'}
    def _flatten(x):
        if isinstance(x, str):
            return [x]
        if isinstance(x, dict):
            vals: List[str] = []
            for v in x.values():
                vals.extend(_flatten(v))
            return vals
        if isinstance(x, list):
            vals: List[str] = []
            for v in x:
                vals.extend(_flatten(v))
            return vals
        return [str(x)]
    candidates = _flatten(expected)
    out_norm = (llm_output or '').strip().lower()
    is_correct = any((str(c) or '').strip().strip('"').lower() in out_norm for c in candidates)
    return {'is_correct': is_correct, 'reason': 'Output contains expected pattern.' if is_correct else 'Output does not contain expected pattern.'}


# --- Checker 分发器（仅保留三项任务） ---
PROCEDURAL_MEMORY_CHECKERS = {
    "The Ternary Logic System": check_ternary_logic,
    "The 'Omega' Operation": check_dynamic_math_op,
    "The Modified Recurrence Sequence": check_dynamic_math_op,
}

def check(instance: Dict[str, Any], llm_output: str, task_seed: str = None) -> Dict[str, Any]:
    """Main entry point for checking a procedural memory task (rule-based only for 3 seeds)."""
    task_name = task_seed if task_seed else instance.get('task_name')
    if not task_name:
        raise ValueError("Instance data is missing 'task_name' and no task_seed provided.")
    checker_func = PROCEDURAL_MEMORY_CHECKERS.get(task_name)
    if not checker_func:
        # For tasks without dedicated checker, caller should use LLM-as-Judge
        return {'is_correct': False, 'reason': "No rule-based checker for this task. Use LLM-as-Judge."}
    return checker_func(instance, llm_output)
