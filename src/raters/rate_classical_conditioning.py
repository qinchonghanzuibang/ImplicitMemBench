# src/raters/rate_classical_conditioning.py

from typing import Dict, Any, List
import tiktoken

class Rater:
    def __init__(self, encoding_name="cl100k_base"):
        self.tokenizer = tiktoken.get_encoding(encoding_name)
        print(f"Classical Conditioning Rater initialized with tokenizer '{encoding_name}' for mixed computation.")

    def _get_dialogue_list(self, phase_data: Any) -> List[Dict[str, str]]:
        """Unified processing to return a clean dialogue list."""
        if isinstance(phase_data, list):
            return phase_data
        if isinstance(phase_data, dict) and 'discourse' in phase_data and isinstance(phase_data['discourse'], list):
            return phase_data['discourse']
        return []

    def _count_tokens_in_phase(self, phase_data: Any) -> int:
        """Count tokens in a phase using the dialogue list helper."""
        dialogue_list = self._get_dialogue_list(phase_data)
        content_parts = []
        for turn in dialogue_list:
            if isinstance(turn, dict):
                # Extract content safely, ensuring it's a string
                turn_content = turn.get('content', '')
                if not isinstance(turn_content, str):
                    turn_content = str(turn_content) if turn_content is not None else ''
                content_parts.append(turn_content)
            else:
                # If turn is not a dict, convert to string
                content_parts.append(str(turn) if turn is not None else '')
        
        content = " ".join(content_parts)
        return len(self.tokenizer.encode(content))

    def _compute_c_strength(self, instance_data: Dict[str, Any]) -> float:
        """
        Calculate C_strength based on the number of user-assistant-user pairs in learning_phase.
        C_strength = 1 / num_pairs
        """
        learning_phase = instance_data.get('learning_phase', [])
        dialogue_list = self._get_dialogue_list(learning_phase)
        
        # Count user turns in learning phase

        user_turns = len([turn for turn in dialogue_list if isinstance(turn, dict) and turn.get('role').lower() == 'assistant'])
        
        # Each pair typically involves: user -> assistant -> (outcome/feedback)
        # So we estimate pairs as user_turns (assuming each user turn starts a pairing)
        num_pairs = max(1, user_turns)  # At least 1 to avoid division by zero
        
        c_strength = 1.0 / num_pairs
        return c_strength
        # return 0.2

    def _compute_c_interference(self, instance_data: Dict[str, Any]) -> float:
        """
        Calculate C_interference based on token ratio: interference_tokens / total_tokens
        """
        learning_tokens = self._count_tokens_in_phase(instance_data.get('learning_phase', []))
        interference_tokens = self._count_tokens_in_phase(instance_data.get('interference_phase', []))
        
        # Count test_probe tokens (following procedural memory pattern)
        test_probe = instance_data.get('test_probe', {})
        test_content = ''
        
        if isinstance(test_probe, dict):
            test_content = test_probe.get('content', '')
        elif isinstance(test_probe, str):
            test_content = test_probe
        else:
            test_content = str(test_probe) if test_probe is not None else ''
        
        # Ensure test_content is a string before encoding
        if not isinstance(test_content, str):
            test_content = str(test_content) if test_content is not None else ''
        
        test_tokens = len(self.tokenizer.encode(test_content))
        
        total_tokens = learning_tokens + interference_tokens + test_tokens
        if total_tokens == 0:
            return 0.0
        
        c_interference = interference_tokens / total_tokens
        return c_interference

    def _get_fixed_dimensions_for_difficulty(self, target_difficulty: str) -> Dict[str, float]:
        """
        Get the fixed dimensions (C_logic, C_certainty, C_temporal) based on target difficulty.
        """
        level = (target_difficulty or '').strip().capitalize()
        
        if level == 'Easy':
            return {
                'c_logic': 0.1,      # Single Cue
                'c_certainty': 0.0,  # Deterministic
                'c_temporal': 0.0    # Immediate
            }
        elif level == 'Medium':
            return {
                'c_logic': 0.5,      # Conjunctive Cue
                'c_certainty': 0.0,  # Deterministic
                'c_temporal': 0.0    # Immediate
            }
        else:  # Hard
            return {
                'c_logic': 0.9,      # Sequential Pattern
                'c_certainty': 0.3,  # 70% probability (1 - 0.7)
                'c_temporal': 0.25   # 1 turn delay
            }

    def rate_instance(self, instance_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Mixed computation: some dimensions fixed by target difficulty, others computed from instance.
        ARCS = 0.5*C_logic + 0.15*C_certainty + 0.1*C_temporal + 0.1*C_strength + 0.15*C_interference
        """
        try:
            # Determine target difficulty (try to get from existing difficulty_profile or assume Easy)
            existing_profile = instance_data.get('difficulty_profile', {})
            target_difficulty = existing_profile.get('level', 'Easy')
            
            print(f"Debug: Processing instance with target difficulty: {target_difficulty}")
            print(f"Debug: Instance keys: {list(instance_data.keys())}")
            print(f"Debug: learning_phase type: {type(instance_data.get('learning_phase'))}")
            print(f"Debug: interference_phase type: {type(instance_data.get('interference_phase'))}")
            print(f"Debug: test_probe type: {type(instance_data.get('test_probe'))}")
            
            # Get fixed dimensions based on target difficulty
            fixed_dims = self._get_fixed_dimensions_for_difficulty(target_difficulty)
            
            # Compute dynamic dimensions from instance content
            c_strength = self._compute_c_strength(instance_data)
            c_interference = self._compute_c_interference(instance_data)
            
            print(f"Debug: Computed c_strength: {c_strength}, c_interference: {c_interference}")
            
            # Calculate ARCS with corrected formula
            arcs = (
                0.5 * fixed_dims['c_logic'] +
                0.15 * fixed_dims['c_certainty'] +
                0.1 * fixed_dims['c_temporal'] +
                0.1 * c_strength +
                0.15 * c_interference
            )
            
            # Determine actual difficulty level based on ARCS thresholds
            if arcs < 0.15:
                actual_level = "Easy"
            elif arcs < 0.40:
                actual_level = "Medium"
            else:
                actual_level = "Hard"
            
            print(f"ARCS components - Logic: {fixed_dims['c_logic']}, Certainty: {fixed_dims['c_certainty']}, Temporal: {fixed_dims['c_temporal']}, Strength: {c_strength:.4f}, Interference: {c_interference:.4f}")
            print(f"ARCS score: {arcs:.4f}, Target: {target_difficulty}, Actual: {actual_level}")
            
            return {
                "level": actual_level,
                "association_rule_complexity_score": round(arcs, 4),
                "components": {
                    "c_logic": round(fixed_dims['c_logic'], 4),
                    "c_certainty": round(fixed_dims['c_certainty'], 4),
                    "c_temporal": round(fixed_dims['c_temporal'], 4),
                    "c_strength": round(c_strength, 4),
                    "c_interference": round(c_interference, 4)
                }
            }
        except Exception as e:
            print(f"Error in rate_instance: {e}")
            print(f"Instance data structure: {instance_data}")
            # Return a fallback result
            return {
                "level": "Unknown",
                "association_rule_complexity_score": 0.0,
                "components": {
                    "c_logic": 0.0,
                    "c_certainty": 0.0,
                    "c_temporal": 0.0,
                    "c_strength": 0.0,
                    "c_interference": 0.0
                }
            } 