"""
Vision Layer: Temporal Integration using LSTM/GRU
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from ..config import Config


class TemporalIntegration(nn.Module):
    """Temporal Integration using LSTM/GRU for sequence processing"""
    
    def __init__(self, config: Config):
        super(TemporalIntegration, self).__init__()
        self.config = config
        self.sequence_length = config.SEQUENCE_LENGTH
        self.hand_landmarks = config.HAND_LANDMARKS
        self.num_emotions = len(config.EMOTION_CATEGORIES)
        
        # Hand sequence processing
        self.hand_input_size = self.hand_landmarks * 3 * 2  # Both hands
        self.hand_hidden_size = 256
        self.hand_num_layers = 2
        
        # Use LSTM or GRU based on preference
        self.hand_lstm = nn.LSTM(
            input_size=self.hand_input_size,
            hidden_size=self.hand_hidden_size,
            num_layers=self.hand_num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=False
        )
        
        # Emotion sequence processing
        self.emotion_input_size = self.num_emotions + 3  # emotions + arousal + valence + intensity
        self.emotion_hidden_size = 128
        self.emotion_num_layers = 2
        
        self.emotion_lstm = nn.LSTM(
            input_size=self.emotion_input_size,
            hidden_size=self.emotion_hidden_size,
            num_layers=self.emotion_num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=False
        )
        
        # Fusion layer to combine hand and emotion features
        self.fusion_input_size = self.hand_hidden_size + self.emotion_hidden_size
        self.fusion_hidden_size = 512
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_input_size, self.fusion_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(self.fusion_hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Gesture classification head
        self.gesture_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 100)  # 100 different gestures/glosses
        )
        
        # Attention mechanism for sequence weighting
        self.attention = nn.MultiheadAttention(
            embed_dim=self.fusion_hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
    
    def forward(self, hand_sequence: torch.Tensor, emotion_sequence: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through temporal integration
        
        Args:
            hand_sequence: Hand landmarks sequence of shape (batch, seq_len, hand_input_size)
            emotion_sequence: Emotion vectors sequence of shape (batch, seq_len, emotion_input_size)
            
        Returns:
            Dict containing gesture predictions and integrated features
        """
        batch_size = hand_sequence.size(0)
        seq_len = hand_sequence.size(1)
        
        # Process hand sequence
        hand_outputs, (hand_hidden, hand_cell) = self.hand_lstm(hand_sequence)
        
        # Process emotion sequence
        emotion_outputs, (emotion_hidden, emotion_cell) = self.emotion_lstm(emotion_sequence)
        
        # Concatenate the final hidden states
        combined_features = torch.cat([
            hand_hidden[-1],  # Take last layer hidden state
            emotion_hidden[-1]
        ], dim=1)
        
        # Apply fusion
        fused_features = self.fusion_layer(combined_features)
        
        # Apply attention to sequence outputs
        attention_input = torch.cat([hand_outputs, emotion_outputs], dim=2)
        attention_input = nn.Linear(
            self.hand_hidden_size + self.emotion_hidden_size,
            self.fusion_hidden_size
        ).to(hand_sequence.device)(attention_input)
        
        attended_features, attention_weights = self.attention(
            attention_input, attention_input, attention_input
        )
        
        # Take the last attended features
        final_features = attended_features[:, -1, :]
        
        # Combine with fusion output
        final_combined = torch.cat([fused_features, final_features], dim=1)
        final_combined = nn.Linear(512 + self.fusion_hidden_size, 256).to(hand_sequence.device)(final_combined)
        final_combined = torch.relu(final_combined)
        
        # Gesture classification
        gesture_logits = self.gesture_classifier(final_combined)
        gesture_probs = torch.softmax(gesture_logits, dim=1)
        
        return {
            "gesture_logits": gesture_logits,
            "gesture_probs": gesture_probs,
            "hand_features": hand_outputs,
            "emotion_features": emotion_outputs,
            "fused_features": fused_features,
            "attention_weights": attention_weights,
            "final_features": final_combined
        }
    
    def prepare_hand_sequence(self, hand_landmarks_sequence: List[Dict]) -> torch.Tensor:
        """
        Prepare hand landmarks sequence for neural network input
        
        Args:
            hand_landmarks_sequence: List of landmark dictionaries
            
        Returns:
            Prepared tensor of shape (1, seq_len, hand_input_size)
        """
        sequence_data = []
        
        for landmarks_dict in hand_landmarks_sequence:
            # Flatten both hand landmarks
            left_hand = landmarks_dict.get("left_hand", np.zeros((21, 3)))
            right_hand = landmarks_dict.get("right_hand", np.zeros((21, 3)))
            
            # Flatten and concatenate
            left_flat = left_hand.flatten()
            right_flat = right_hand.flatten()
            combined = np.concatenate([left_flat, right_flat])
            
            sequence_data.append(combined)
        
        # Convert to tensor
        sequence_tensor = torch.tensor(sequence_data, dtype=torch.float32)
        
        # Add batch dimension
        sequence_tensor = sequence_tensor.unsqueeze(0)
        
        # Pad or truncate to sequence length
        if sequence_tensor.size(1) < self.sequence_length:
            padding = torch.zeros(
                1, self.sequence_length - sequence_tensor.size(1), self.hand_input_size
            )
            sequence_tensor = torch.cat([sequence_tensor, padding], dim=1)
        elif sequence_tensor.size(1) > self.sequence_length:
            sequence_tensor = sequence_tensor[:, :self.sequence_length, :]
        
        return sequence_tensor
    
    def prepare_emotion_sequence(self, emotion_sequence: List[Dict]) -> torch.Tensor:
        """
        Prepare emotion sequence for neural network input
        
        Args:
            emotion_sequence: List of emotion dictionaries
            
        Returns:
            Prepared tensor of shape (1, seq_len, emotion_input_size)
        """
        sequence_data = []
        
        for emotion_dict in emotion_sequence:
            # Combine emotion probabilities with arousal, valence, intensity
            emotion_probs = emotion_dict["emotion_probs"]
            arousal = emotion_dict["arousal"]
            valence = emotion_dict["valence"]
            intensity = emotion_dict["intensity"]
            
            combined = np.concatenate([
                emotion_probs,
                [arousal, valence, intensity]
            ])
            
            sequence_data.append(combined)
        
        # Convert to tensor
        sequence_tensor = torch.tensor(sequence_data, dtype=torch.float32)
        
        # Add batch dimension
        sequence_tensor = sequence_tensor.unsqueeze(0)
        
        # Pad or truncate to sequence length
        if sequence_tensor.size(1) < self.sequence_length:
            padding = torch.zeros(
                1, self.sequence_length - sequence_tensor.size(1), self.emotion_input_size
            )
            sequence_tensor = torch.cat([sequence_tensor, padding], dim=1)
        elif sequence_tensor.size(1) > self.sequence_length:
            sequence_tensor = sequence_tensor[:, :self.sequence_length, :]
        
        return sequence_tensor
    
    def extract_gloss_sequence(self, hand_landmarks_sequence: List[Dict], emotion_sequence: List[Dict]) -> Dict:
        """
        Extract gloss sequence from hand and emotion data
        
        Args:
            hand_landmarks_sequence: List of hand landmark dictionaries
            emotion_sequence: List of emotion dictionaries
            
        Returns:
            Dict containing gloss predictions and features
        """
        # Prepare sequences
        hand_tensor = self.prepare_hand_sequence(hand_landmarks_sequence)
        emotion_tensor = self.prepare_emotion_sequence(emotion_sequence)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(hand_tensor, emotion_tensor)
        
        # Convert to numpy and create dictionary
        gloss_sequence = {
            "gesture_probs": outputs["gesture_probs"].cpu().numpy().flatten(),
            "gesture_logits": outputs["gesture_logits"].cpu().numpy().flatten(),
            "predicted_gloss": int(torch.argmax(outputs["gesture_probs"], dim=1).cpu().numpy()[0]),
            "confidence": torch.max(outputs["gesture_probs"]).cpu().numpy().item(),
            "attention_weights": outputs["attention_weights"].cpu().numpy(),
            "fused_features": outputs["fused_features"].cpu().numpy().flatten()
        }
        
        return gloss_sequence
