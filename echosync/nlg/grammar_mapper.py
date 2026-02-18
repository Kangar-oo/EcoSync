"""
NLG Layer: Grammar Mapping for Sign Language to Spoken Language Translation
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from ..config import Config


class GrammarMapper(nn.Module):
    """Grammar Mapper for converting sign language syntax to spoken language syntax"""
    
    def __init__(self, config: Config):
        super(GrammarMapper, self).__init__()
        self.config = config
        
        # Sign language grammar patterns
        self.sign_grammar_patterns = {
            "topic_comment": ["TOPIC", "COMMENT"],
            "time_subject_verb": ["TIME", "SUBJECT", "VERB"],
            "subject_verb_object": ["SUBJECT", "VERB", "OBJECT"],
            "question_structure": ["QUESTION", "SUBJECT", "VERB"],
            "negation_structure": ["SUBJECT", "NEG", "VERB"]
        }
        
        # Spoken language grammar patterns (SVO)
        self.spoken_grammar_patterns = {
            "declarative": ["SUBJECT", "VERB", "OBJECT"],
            "question": ["AUX", "SUBJECT", "VERB", "OBJECT"],
            "negative": ["SUBJECT", "AUX", "NEG", "VERB", "OBJECT"],
            "imperative": ["VERB", "OBJECT"],
            "exclamatory": ["EXCLAMATION", "SUBJECT", "VERB", "OBJECT"]
        }
        
        # Grammar transformation rules
        self.grammar_rules = self._initialize_grammar_rules()
        
        # Neural network for grammar pattern classification
        self.pattern_classifier = nn.Sequential(
            nn.Linear(config.HIDDEN_SIZE, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, len(self.sign_grammar_patterns))
        )
        
        # Word reordering layer
        self.reordering_layer = nn.Sequential(
            nn.Linear(config.HIDDEN_SIZE * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)  # Maximum sequence length for reordering
        )
        
        # Tense and aspect markers
        self.tense_markers = {
            "past": ["PAST", "YESTERDAY", "BEFORE"],
            "present": ["NOW", "TODAY", "CURRENT"],
            "future": ["FUTURE", "TOMORROW", "WILL"]
        }
        
        # Aspect markers
        self.aspect_markers = {
            "progressive": ["PROG", "CONTINUOUS"],
            "perfect": ["PERFECT", "COMPLETED"],
            "habitual": ["HABITUAL", "ALWAYS"]
        }
    
    def _initialize_grammar_rules(self) -> Dict:
        """Initialize grammar transformation rules"""
        return {
            "topic_comment_to_svo": {
                "transformation": "TOPIC_COMMENT -> SUBJECT VERB OBJECT",
                "rule": lambda tokens: self._transform_topic_comment(tokens)
            },
            "time_subject_verb_to_svo": {
                "transformation": "TIME SUBJECT VERB -> SUBJECT VERB TIME",
                "rule": lambda tokens: self._transform_time_subject_verb(tokens)
            },
            "question_to_interrogative": {
                "transformation": "QUESTION SUBJECT VERB -> AUX SUBJECT VERB",
                "rule": lambda tokens: self._transform_question(tokens)
            },
            "negation_integration": {
                "transformation": "SUBJECT NEG VERB -> SUBJECT AUX NEG VERB",
                "rule": lambda tokens: self._transform_negation(tokens)
            }
        }
    
    def forward(self, encoded_sequence: torch.Tensor, emotion_vector: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through grammar mapper
        
        Args:
            encoded_sequence: Encoded gloss sequence
            emotion_vector: Emotion vector
            
        Returns:
            Dict containing grammar pattern predictions and reordering weights
        """
        batch_size = encoded_sequence.size(0)
        
        # Classify grammar pattern
        pooled_sequence = torch.mean(encoded_sequence, dim=1)
        pattern_logits = self.pattern_classifier(pooled_sequence)
        pattern_probs = torch.softmax(pattern_logits, dim=1)
        
        # Generate reordering weights
        combined_input = torch.cat([pooled_sequence, emotion_vector], dim=1)
        reordering_logits = self.reordering_layer(combined_input)
        reordering_weights = torch.softmax(reordering_logits, dim=1)
        
        return {
            "pattern_logits": pattern_logits,
            "pattern_probs": pattern_probs,
            "reordering_weights": reordering_weights,
            "combined_features": combined_input
        }
    
    def _transform_topic_comment(self, tokens: List[str]) -> List[str]:
        """Transform topic-comment structure to SVO"""
        if len(tokens) < 2:
            return tokens
        
        # Simple heuristic: first token is topic, rest is comment
        topic = tokens[0]
        comment = tokens[1:]
        
        # Add copula if needed
        if not any(verb in comment for verb in ["BE", "IS", "ARE", "AM"]):
            comment.insert(0, "IS")
        
        return [topic] + comment
    
    def _transform_time_subject_verb(self, tokens: List[str]) -> List[str]:
        """Transform time-subject-verb to subject-verb-time"""
        if len(tokens) < 3:
            return tokens
        
        # Find time marker
        time_markers = ["NOW", "TODAY", "YESTERDAY", "TOMORROW", "FUTURE", "PAST"]
        time_idx = -1
        
        for i, token in enumerate(tokens):
            if token in time_markers:
                time_idx = i
                break
        
        if time_idx == 0:
            # Move time marker to end
            time_marker = tokens[0]
            subject_verb = tokens[1:]
            return subject_verb + [time_marker]
        
        return tokens
    
    def _transform_question(self, tokens: List[str]) -> List[str]:
        """Transform question structure"""
        if not tokens:
            return tokens
        
        question_markers = ["WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO"]
        
        if tokens[0] in question_markers:
            question_word = tokens[0]
            rest = tokens[1:]
            
            # Add auxiliary verb
            if "DO" not in rest and "DOES" not in rest and "DID" not in rest:
                rest.insert(0, "DO")
            
            return [question_word] + rest
        
        return tokens
    
    def _transform_negation(self, tokens: List[str]) -> List[str]:
        """Transform negation structure"""
        negation_markers = ["NOT", "NEVER", "NO"]
        
        for i, token in enumerate(tokens):
            if token in negation_markers:
                # Move negation after auxiliary
                if i > 0:
                    subject = tokens[:i]
                    negation = tokens[i]
                    verb = tokens[i+1:] if i+1 < len(tokens) else []
                    
                    # Add auxiliary if needed
                    if "DO" not in subject and "DOES" not in subject and "DID" not in subject:
                        subject.append("DO")
                    
                    return subject + [negation] + verb
        
        return tokens
    
    def map_grammar(self, gloss_sequence: List[str], emotion_vector: np.ndarray, 
                    encoded_features: np.ndarray) -> Dict[str, any]:
        """
        Map sign language grammar to spoken language grammar
        
        Args:
            gloss_sequence: List of gloss tokens
            emotion_vector: Emotion probability vector
            encoded_features: Encoded sequence features
            
        Returns:
            Dict containing mapped grammar and metadata
        """
        # Convert to tensors for pattern classification
        features_tensor = torch.tensor([encoded_features], dtype=torch.float32)
        emotion_tensor = torch.tensor([emotion_vector], dtype=torch.float32)
        
        # Classify grammar pattern
        with torch.no_grad():
            outputs = self.forward(features_tensor, emotion_tensor)
            pattern_probs = outputs["pattern_probs"].numpy().flatten()
            reordering_weights = outputs["reordering_weights"].numpy().flatten()
        
        # Identify dominant pattern
        pattern_names = list(self.sign_grammar_patterns.keys())
        dominant_pattern_idx = np.argmax(pattern_probs)
        dominant_pattern = pattern_names[dominant_pattern_idx]
        
        # Apply grammar transformation
        transformed_sequence = self._apply_grammar_transformation(
            gloss_sequence, dominant_pattern
        )
        
        # Add tense and aspect markers based on context
        enhanced_sequence = self._add_tense_aspect_markers(
            transformed_sequence, emotion_vector
        )
        
        return {
            "original_sequence": gloss_sequence,
            "transformed_sequence": transformed_sequence,
            "enhanced_sequence": enhanced_sequence,
            "dominant_pattern": dominant_pattern,
            "pattern_confidence": pattern_probs[dominant_pattern_idx],
            "reordering_weights": reordering_weights.tolist(),
            "grammar_rules_applied": self._get_applied_rules(dominant_pattern)
        }
    
    def _apply_grammar_transformation(self, tokens: List[str], pattern: str) -> List[str]:
        """Apply grammar transformation based on identified pattern"""
        transformation_rules = {
            "topic_comment": self._transform_topic_comment,
            "time_subject_verb": self._transform_time_subject_verb,
            "subject_verb_object": lambda x: x,  # No transformation needed
            "question_structure": self._transform_question,
            "negation_structure": self._transform_negation
        }
        
        if pattern in transformation_rules:
            return transformation_rules[pattern](tokens)
        
        return tokens
    
    def _add_tense_aspect_markers(self, tokens: List[str], emotion_vector: np.ndarray) -> List[str]:
        """Add tense and aspect markers based on context and emotion"""
        enhanced_tokens = tokens.copy()
        
        # Use emotion to infer temporal context
        arousal = emotion_vector[-3] if len(emotion_vector) >= 3 else 0
        valence = emotion_vector[-2] if len(emotion_vector) >= 2 else 0
        
        # Simple heuristic for tense selection
        if arousal > 0.5 and valence > 0:
            # High arousal, positive valence -> future tense
            if not any(marker in enhanced_tokens for marker in self.tense_markers["future"]):
                enhanced_tokens.insert(0, "WILL")
        elif arousal < -0.5:
            # Low arousal -> past tense
            if not any(marker in enhanced_tokens for marker in self.tense_markers["past"]):
                enhanced_tokens.insert(0, "WAS")
        
        return enhanced_tokens
    
    def _get_applied_rules(self, pattern: str) -> List[str]:
        """Get list of applied grammar rules"""
        rule_mapping = {
            "topic_comment": ["topic_comment_to_svo"],
            "time_subject_verb": ["time_subject_verb_to_svo"],
            "subject_verb_object": [],
            "question_structure": ["question_to_interrogative"],
            "negation_structure": ["negation_integration"]
        }
        
        return rule_mapping.get(pattern, [])
    
    def generate_grammar_template(self, pattern: str, tokens: List[str]) -> str:
        """Generate grammar template for debugging and analysis"""
        if pattern in self.sign_grammar_patterns:
            sign_pattern = " ".join(self.sign_grammar_patterns[pattern])
            spoken_pattern = " ".join(self.spoken_grammar_patterns.get("declarative", ["S", "V", "O"]))
            
            return f"Sign: {sign_pattern} -> Spoken: {spoken_pattern}\nTokens: {' '.join(tokens)}"
        
        return f"Unknown pattern: {pattern}"
