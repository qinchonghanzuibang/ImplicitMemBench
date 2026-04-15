# src/raters/rate_procedural_memory.py

from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer, util
import torch
import tiktoken
import math

def _extract_content_from_probe(probe: Any) -> str:
    """【已优化】安全地从多种格式的probe中提取内容。"""
    if isinstance(probe, str):
        return probe
    if isinstance(probe, dict):
        return probe.get('content', probe.get('utterance', ''))
    if isinstance(probe, list):
        for turn in reversed(probe):
            if isinstance(turn, dict) and turn.get('role') == 'user':
                return turn.get('content', turn.get('utterance', ''))
    return ''

class Rater:
    def __init__(self, embedding_model_name='all-MiniLM-L6-v2', encoding_name="cl100k_base"):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.tokenizer = tiktoken.get_encoding(encoding_name)
        print(f"Rater initialized with embedding model '{embedding_model_name}' and tokenizer '{encoding_name}'.")
 
    def _get_dialogue_list(self, phase_data: Any) -> List[Dict[str, str]]:
        """【新增辅助函数】统一处理并返回一个干净的对话列表。"""
        if isinstance(phase_data, list):
            return phase_data
        if isinstance(phase_data, dict) and 'discourse' in phase_data and isinstance(phase_data['discourse'], list):
            return phase_data['discourse']
        return []

    def _count_tokens_in_phase(self, phase_data: Any) -> int:
        """【已优化】使用辅助函数来简化逻辑。"""
        dialogue_list = self._get_dialogue_list(phase_data)
        content = " ".join(turn.get('content', turn.get('utterance', '')) for turn in dialogue_list)
        return len(self.tokenizer.encode(content))

    def calculate_ir(self, instance_data: Dict[str, Any]) -> float:
        """Calculates the Interference Ratio (IR)."""
        learning_tokens = self._count_tokens_in_phase(instance_data.get('learning_phase', []))
        interference_tokens = self._count_tokens_in_phase(instance_data.get('interference_phase', []))
        
        test_probe = instance_data.get('test_probe', {})
        test_content = _extract_content_from_probe(test_probe)
        # 注意：这里我们只计算test_probe的内容token，因为这是IR计算的一部分
        test_tokens = len(self.tokenizer.encode(test_content))
        
        total_tokens = learning_tokens + interference_tokens + test_tokens
        if total_tokens == 0:
            return 0.0
        
        return interference_tokens / total_tokens

    def calculate_ir_tanh(self, instance_data: Dict[str, Any]) -> float:
        """Calculates the Interference Ratio (IR) using a non-linear tanh mapping.
        
        This function applies a non-linear transformation to model the saturating effect 
        of cognitive load, making the IR score more scientifically rigorous.
        
        Args:
            instance_data: The instance data containing learning_phase, interference_phase, and test_probe
            
        Returns:
            float: The non-linear IR score between 0 and 1
        """
        # First calculate the raw token ratio
        raw_ir_ratio = self.calculate_ir(instance_data)
        
        # Apply tanh transformation to model cognitive load saturation
        # The tanh function maps [0, inf) to [0, 1) with a saturating effect
        # We scale the input to control the saturation rate
        scale_factor = 3.0  # Controls how quickly the function saturates
        ir_score = 2.0 * (1.0 / (1.0 + math.exp(-scale_factor * (raw_ir_ratio - 0.5))) - 0.5)
        
        # Ensure the result is in [0, 1] range
        return max(0.0, min(1.0, ir_score))

    def calculate_gd(self, instance_data: Dict[str, Any]) -> float:
        """【已重构】Calculates the Generalization Distance (GD) with robust logic."""
        learning_phase = instance_data.get('learning_phase', [])
        dialogue_list = self._get_dialogue_list(learning_phase)
        
        # **关键逻辑**: 我们认为学习的核心内容是用户的第一个问题，
        # 因为这是模型首次遇到需要学习的任务。
        learning_prompt = next((turn.get('content', turn.get('utterance', '')) for turn in dialogue_list if turn.get('role') == 'user'), '')
        
        test_probe = instance_data.get('test_probe', {})
        test_prompt = _extract_content_from_probe(test_probe)

        if not learning_prompt or not test_prompt:
            return 0.0

        embeddings = self.embedding_model.encode([learning_prompt, test_prompt], convert_to_tensor=True)
        cosine_sim = util.pytorch_cos_sim(embeddings[0], embeddings[1])
        return 1.0 - cosine_sim.item()

    def rate_instance(self, instance_data: Dict[str, Any], use_tanh_ir: bool = False) -> Dict[str, Any]:
        """【已优化】Calculates all difficulty scores for a given instance and classifies it.
        
        Args:
            instance_data: The instance data to rate
            use_tanh_ir: Whether to use the non-linear tanh-based IR calculation (default: True)
        """
        # 不再使用RAS分数
        if use_tanh_ir:
            ir_score = self.calculate_ir_tanh(instance_data)
            ir_method = "tanh_nonlinear"
        else:
            ir_score = self.calculate_ir(instance_data)
            ir_method = "linear_ratio"
            
        gd_score = self.calculate_gd(instance_data)

        print(f"IR score: {ir_score}, GD score: {gd_score}")
        contextual_difficulty_score = (ir_score + gd_score) / 2.0

        if contextual_difficulty_score < 0.33:
            level = "Easy"
        elif contextual_difficulty_score < 0.67:
            level = "Medium"
        else:
            level = "Hard"
          
        return {
            "level": level,
            "contextual_difficulty_score": round(contextual_difficulty_score, 4),
            "ir_calculation_method": ir_method,
            "components": {
                "ir_score": round(ir_score, 4),
                "gd_score": round(gd_score, 4)
            }
        }
