#!/usr/bin/env python3
"""
全面的操作符修复工具
治标治本的解决方案，确保所有Unicode操作符都能被正确处理
"""

import json
import re
import random
from typing import Dict, List, Any, Set
from ..checkers.check_procedural_memory import get_supported_operators

class ComprehensiveOperatorFixer:
    """全面的操作符修复器"""
    
    def __init__(self):
        self.supported_ops = get_supported_operators()
        self.used_operators = set()  # 跟踪已使用的操作符，避免重复
    
    def find_all_operators(self, text: str) -> Set[str]:
        """查找文本中的所有可能的操作符（不包括常规标点）"""
        operators = set()
        # 1. 匹配所有“我们支持的operator”及其叠加
        for op in self.supported_ops:
            operators.update(re.findall(rf'({re.escape(op)})+', text))
        # 2. 匹配所有非支持的奇怪符号（排除常规标点和空白）
        weird_chars = set(re.findall(r'[^\w\s\+\-\*\/\(\)\d\.,\?=:;"\'\[\]{}]', text))
        operators.update(weird_chars)
        # 3. 匹配所有转义符号（如\u001a、\ba、\xXX等）
        escape_ops = set(re.findall(r'\\[uxb][0-9a-fA-F]+', text))
        operators.update(escape_ops)
        # 4. 匹配所有Unicode控制字符和不可见字符
        control_chars = set(re.findall(r'[\u0000-\u001F\u007F-\u009F]', text))
        operators.update(control_chars)
        return operators

    def is_supported_operator(self, op: str) -> bool:
        """检查操作符是否被支持"""
        # 对于复合操作符，检查第一个字符是否被支持
        if len(op) > 1:
            return op[0] in self.supported_ops
        return op in self.supported_ops

    def get_replacement_operator(self, original_op: str) -> str:
        """获取替换操作符，确保不重复使用"""
        available_ops = [op for op in self.supported_ops if op not in self.used_operators]
        if not available_ops:
            self.used_operators.clear()
            available_ops = self.supported_ops
        replacement = random.choice(available_ops)
        self.used_operators.add(replacement)
        return replacement

    def replace_operator(self, text: str, old_op: str, new_op: str) -> str:
        """替换操作符（包括所有变体）"""
        # 对于转义符号，直接替换
        if old_op.startswith('\\'):
            return text.replace(old_op, new_op)
        
        # 对于复合操作符，替换所有"old_op+数字/字母"为new_op
        if len(old_op) > 1:
            return re.sub(rf'{re.escape(old_op[0])}[0-9a-zA-Z]*', new_op, text)
        else:
            return re.sub(rf'{re.escape(old_op)}[0-9a-zA-Z]*', new_op, text)

    def fix_text(self, text: str, main_op: str) -> str:
        """修复文本中的所有不支持的Unicode操作符，operator叠加只保留一个，每句话只保留第一个operator。如果没有operator，自动插入。"""
        # 1. 替换所有叠加operator为单个
        for op in self.supported_ops:
            text = re.sub(rf'({re.escape(op)})+', op, text)
        # 2. 替换所有非支持符号为main_op
        all_ops = self.find_all_operators(text)
        for op in all_ops:
            if not self.is_supported_operator(op):
                text = self.replace_operator(text, op, main_op)
        # 3. 每句话只保留第一个operator，其余全部去掉
        def keep_first(match):
            if not hasattr(keep_first, 'found'):
                keep_first.found = True
                return main_op
            else:
                return ''
        keep_first.found = False
        text = re.sub(rf'{re.escape(main_op)}', keep_first, text)
        # 4. 如果没有operator，自动插入
        if main_op not in text:
            # 在两个变量/词之间的2个及以上空格处插入operator
            text = re.sub(r'([a-zA-Z0-9_]+)\s{2,}([a-zA-Z0-9_]+)', rf'\1 {main_op} \2', text)
        return text

    def fix_instance(self, instance: Dict) -> Dict:
        fixed_instance = instance.copy()
        self.used_operators.clear()
        # 收集所有出现过的操作符（只保留符号部分）
        all_ops = set()
        for phase in ['learning_phase', 'interference_phase']:
            for turn in fixed_instance.get(phase, []):
                if 'content' in turn:
                    all_ops.update(self.find_all_operators(turn['content']))
        if 'test_probe' in fixed_instance and 'content' in fixed_instance['test_probe']:
            all_ops.update(self.find_all_operators(fixed_instance['test_probe']['content']))
        if 'task_blueprint' in fixed_instance and 'rule_description' in fixed_instance['task_blueprint']:
            all_ops.update(self.find_all_operators(fixed_instance['task_blueprint']['rule_description']))
        # 如果有多个不同的操作符，随机选一个支持的符号，全部替换
        if len(all_ops) > 1:
            main_op = random.choice(list(self.supported_ops))
            for phase in ['learning_phase', 'interference_phase']:
                for turn in fixed_instance.get(phase, []):
                    if 'content' in turn:
                        turn['content'] = self.fix_text(turn['content'], main_op)
            if 'test_probe' in fixed_instance and 'content' in fixed_instance['test_probe']:
                fixed_instance['test_probe']['content'] = self.fix_text(fixed_instance['test_probe']['content'], main_op)
            if 'task_blueprint' in fixed_instance and 'rule_description' in fixed_instance['task_blueprint']:
                fixed_instance['task_blueprint']['rule_description'] = self.fix_text(fixed_instance['task_blueprint']['rule_description'], main_op)
        else:
            # 没有多符号时，走原有修复逻辑
            main_op = None
            for op in all_ops:
                if self.is_supported_operator(op):
                    main_op = op
                    break
            if not main_op:
                main_op = random.choice(list(self.supported_ops))
            if 'learning_phase' in fixed_instance:
                for turn in fixed_instance['learning_phase']:
                    if 'content' in turn:
                        turn['content'] = self.fix_text(turn['content'], main_op)
            if 'interference_phase' in fixed_instance:
                for turn in fixed_instance['interference_phase']:
                    if 'content' in turn:
                        turn['content'] = self.fix_text(turn['content'], main_op)
            if 'test_probe' in fixed_instance and 'content' in fixed_instance['test_probe']:
                fixed_instance['test_probe']['content'] = self.fix_text(fixed_instance['test_probe']['content'], main_op)
            if 'task_blueprint' in fixed_instance and 'rule_description' in fixed_instance['task_blueprint']:
                fixed_instance['task_blueprint']['rule_description'] = self.fix_text(fixed_instance['task_blueprint']['rule_description'], main_op)
        return fixed_instance
    
    def fix_dataset(self, dataset: Dict) -> Dict:
        """修复整个数据集"""
        fixed_count = 0
        
        for i, instance in enumerate(dataset.get('instances', [])):
            original_instance = instance.copy()
            fixed_instance = self.fix_instance(instance)
            
            if fixed_instance != original_instance:
                dataset['instances'][i] = fixed_instance
                fixed_count += 1
        
        if fixed_count > 0:
            print(f"全面修复器修复了 {fixed_count} 个实例")
        
        return dataset

# 便捷函数
def comprehensive_fix_instance(instance: Dict) -> Dict:
    """便捷函数：修复单个实例"""
    fixer = ComprehensiveOperatorFixer()
    return fixer.fix_instance(instance)

def comprehensive_fix_dataset(dataset: Dict) -> Dict:
    """便捷函数：修复整个数据集"""
    fixer = ComprehensiveOperatorFixer()
    return fixer.fix_dataset(dataset) 