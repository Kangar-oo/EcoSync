"""
LSTM and Temporal Models for EchoSync
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np


class TemporalLSTM(nn.Module):
    """LSTM for processing temporal sequences"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2,
                 bidirectional: bool = False, dropout: float = 0.3):
        super(TemporalLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output projection
        output_size = hidden_size * 2 if bidirectional else hidden_size
        self.output_projection = nn.Linear(output_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Process temporal sequence"""
        # LSTM forward pass
        outputs, (hidden, cell) = self.lstm(x)
        
        # Take last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last_hidden = hidden[-1]
        
        # Project output
        projected_output = self.output_projection(last_hidden)
        projected_output = self.dropout(projected_output)
        
        return {
            "sequence_output": outputs,
            "last_hidden": last_hidden,
            "projected_output": projected_output,
            "hidden_states": hidden,
            "cell_states": cell
        }


class GestureSequenceLSTM(nn.Module):
    """LSTM specifically for gesture sequence processing"""
    
    def __init__(self, hand_landmark_dim: int, emotion_dim: int, 
                 hidden_size: int = 256, num_layers: int = 2):
        super(GestureSequenceLSTM, self).__init__()
        
        self.hand_landmark_dim = hand_landmark_dim
        self.emotion_dim = emotion_dim
        self.hidden_size = hidden_size
        
        # Hand sequence LSTM
        self.hand_lstm = TemporalLSTM(
            input_size=hand_landmark_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=False
        )
        
        # Emotion sequence LSTM
        self.emotion_lstm = TemporalLSTM(
            input_size=emotion_dim,
            hidden_size=hidden_size // 2,
            num_layers=num_layers,
            bidirectional=False
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + hidden_size // 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU()
        )
        
        # Gesture classification
        self.gesture_classifier = nn.Sequential(
            nn.Linear(hidden_size // 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 100)  # 100 gesture classes
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
    
    def forward(self, hand_sequence: torch.Tensor, emotion_sequence: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Process gesture and emotion sequences"""
        # Process hand sequence
        hand_outputs = self.hand_lstm(hand_sequence)
        
        # Process emotion sequence
        emotion_outputs = self.emotion_lstm(emotion_sequence)
        
        # Apply attention to hand sequence
        attended_hand, attention_weights = self.attention(
            hand_outputs["sequence_output"],
            hand_outputs["sequence_output"],
            hand_outputs["sequence_output"]
        )
        
        # Take last attended features
        last_attended = attended_hand[:, -1, :]
        
        # Fuse hand and emotion features
        combined_features = torch.cat([
            last_attended,
            emotion_outputs["projected_output"]
        ], dim=1)
        
        fused_features = self.fusion(combined_features)
        
        # Classify gesture
        gesture_logits = self.gesture_classifier(fused_features)
        gesture_probs = torch.softmax(gesture_logits, dim=1)
        
        return {
            "gesture_logits": gesture_logits,
            "gesture_probs": gesture_probs,
            "fused_features": fused_features,
            "attention_weights": attention_weights,
            "hand_features": hand_outputs,
            "emotion_features": emotion_outputs
        }


class BiDirectionalLSTM(nn.Module):
    """Bidirectional LSTM for enhanced temporal modeling"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2,
                 dropout: float = 0.3):
        super(BiDirectionalLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1)  # Binary classification
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through bidirectional LSTM"""
        outputs, (hidden, cell) = self.lstm(x)
        
        # Concatenate forward and backward hidden states
        last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        
        # Project output
        projected = self.output_projection(last_hidden)
        projected = self.dropout(projected)
        
        # Classification
        logits = self.classifier(projected)
        probs = torch.sigmoid(logits)
        
        return {
            "sequence_output": outputs,
            "last_hidden": last_hidden,
            "projected_output": projected,
            "logits": logits,
            "probabilities": probs
        }


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network for sequence processing"""
    
    def __init__(self, input_size: int, num_channels: List[int], 
                 kernel_size: int = 3, dropout: float = 0.3):
        super(TemporalConvNet, self).__init__()
        
        self.layers = nn.ModuleList()
        
        # Build TCN layers
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            self.layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    padding=(kernel_size-1) * dilation_size // 2,
                    dropout=dropout
                )
            )
        
        # Output projection
        self.output_projection = nn.Linear(num_channels[-1], num_channels[-1] // 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through TCN"""
        for layer in self.layers:
            x = layer(x)
        
        # Take last time step
        last_output = x[:, -1, :]
        
        # Project output
        projected = self.output_projection(last_output)
        
        return projected


class TemporalBlock(nn.Module):
    """TCN temporal block with residual connections"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int, dilation: int, padding: int, dropout: float = 0.3):
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # Downsample if needed for residual connection
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection"""
        # Convolution layers
        out = self.conv1(x)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(x)
        else:
            residual = x
        
        return out + residual


class AttentionLSTM(nn.Module):
    """LSTM with attention mechanism"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2,
                 attention_heads: int = 8, dropout: float = 0.3):
        super(AttentionLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layers
        self.output_projection = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout = nn.Dropout(dropout)
        
        # Classification
        self.classifier = nn.Linear(hidden_size // 2, 1)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with attention"""
        # LSTM forward pass
        lstm_outputs, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attended_outputs, attention_weights = self.attention(
            lstm_outputs, lstm_outputs, lstm_outputs
        )
        
        # Take last attended output
        last_attended = attended_outputs[:, -1, :]
        
        # Project and classify
        projected = self.output_projection(last_attended)
        projected = self.dropout(projected)
        
        logits = self.classifier(projected)
        probs = torch.sigmoid(logits)
        
        return {
            "lstm_outputs": lstm_outputs,
            "attended_outputs": attended_outputs,
            "attention_weights": attention_weights,
            "last_attended": last_attended,
            "projected_output": projected,
            "logits": logits,
            "probabilities": probs
        }


class SequenceEncoder(nn.Module):
    """General sequence encoder using LSTM/GRU"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2,
                 rnn_type: str = "LSTM", bidirectional: bool = True,
                 dropout: float = 0.3):
        super(SequenceEncoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        
        # Choose RNN type
        if rnn_type.upper() == "LSTM":
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=bidirectional
            )
        elif rnn_type.upper() == "GRU":
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=bidirectional
            )
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
        
        # Output projection
        output_size = hidden_size * 2 if bidirectional else hidden_size
        self.output_projection = nn.Linear(output_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode sequence"""
        outputs, hidden = self.rnn(x)
        
        # Extract last hidden state
        if self.bidirectional:
            if isinstance(hidden, tuple):  # LSTM
                hidden = hidden[0]
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            if isinstance(hidden, tuple):  # LSTM
                hidden = hidden[0]
            last_hidden = hidden[-1]
        
        # Project output
        projected = self.output_projection(last_hidden)
        projected = self.dropout(projected)
        
        return {
            "sequence_output": outputs,
            "last_hidden": last_hidden,
            "projected_output": projected
        }
