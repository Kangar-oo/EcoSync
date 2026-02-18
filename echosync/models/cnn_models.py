"""
Neural Network Models for EchoSync
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List, Tuple, Optional
import numpy as np


class ResNetBackbone(nn.Module):
    """ResNet backbone for feature extraction"""
    
    def __init__(self, pretrained: bool = True, layers: int = 50):
        super(ResNetBackbone, self).__init__()
        
        if layers == 18:
            self.backbone = models.resnet18(pretrained=pretrained)
            self.feature_dim = 512
        elif layers == 34:
            self.backbone = models.resnet34(pretrained=pretrained)
            self.feature_dim = 512
        elif layers == 50:
            self.backbone = models.resnet50(pretrained=pretrained)
            self.feature_dim = 2048
        elif layers == 101:
            self.backbone = models.resnet101(pretrained=pretrained)
            self.feature_dim = 2048
        else:
            raise ValueError(f"Unsupported ResNet layers: {layers}")
        
        # Remove final classification layer
        self.backbone.fc = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from input"""
        return self.backbone(x)


class VGGBackbone(nn.Module):
    """VGG backbone for emotion recognition"""
    
    def __init__(self, pretrained: bool = True, layers: int = 16):
        super(VGGBackbone, self).__init__()
        
        if layers == 11:
            self.backbone = models.vgg11(pretrained=pretrained)
        elif layers == 13:
            self.backbone = models.vgg13(pretrained=pretrained)
        elif layers == 16:
            self.backbone = models.vgg16(pretrained=pretrained)
        elif layers == 19:
            self.backbone = models.vgg19(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported VGG layers: {layers}")
        
        # Modify classifier for emotion recognition
        self.backbone.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 7)  # 7 basic emotions
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract emotion features from input"""
        return self.backbone(x)


class XceptionBackbone(nn.Module):
    """Xception backbone for emotion recognition"""
    
    def __init__(self, num_classes: int = 7):
        super(XceptionBackbone, self).__init__()
        
        # Entry flow
        self.entry_flow = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        
        # Middle flow (simplified)
        self.middle_flow = nn.Sequential(
            nn.Conv2d(256, 728, 3, padding=1),
            nn.BatchNorm2d(728),
            nn.ReLU(),
            nn.Conv2d(728, 728, 3, padding=1),
            nn.BatchNorm2d(728),
            nn.ReLU(),
            nn.Conv2d(728, 728, 3, padding=1),
            nn.BatchNorm2d(728),
            nn.ReLU(),
        )
        
        # Exit flow
        self.exit_flow = nn.Sequential(
            nn.Conv2d(728, 1024, 3, stride=2, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract emotion features from input"""
        x = self.entry_flow(x)
        x = self.middle_flow(x)
        x = self.exit_flow(x)
        return x


class HandLandmarkNet(nn.Module):
    """Network for predicting hand landmarks from images"""
    
    def __init__(self, num_landmarks: int = 21):
        super(HandLandmarkNet, self).__init__()
        self.num_landmarks = num_landmarks
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Landmark prediction
        self.landmark_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_landmarks * 3)  # x, y, z coordinates
        )
        
        # Confidence prediction
        self.confidence_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict hand landmarks and confidence"""
        features = self.features(x)
        
        landmarks = self.landmark_head(features)
        landmarks = landmarks.view(-1, self.num_landmarks, 3)
        
        confidence = self.confidence_head(features.view(features.size(0), -1))
        
        return {
            "landmarks": landmarks,
            "confidence": confidence
        }


class EmotionRecognitionNet(nn.Module):
    """Network for emotion recognition from facial expressions"""
    
    def __init__(self, num_emotions: int = 7):
        super(EmotionRecognitionNet, self).__init__()
        self.num_emotions = num_emotions
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  # Grayscale input
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Emotion classification
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_emotions)
        )
        
        # Arousal/Valence regression
        self.affect_regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),  # arousal, valence
            nn.Tanh()  # Range [-1, 1]
        )
        
        # Intensity regression
        self.intensity_regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Range [0, 1]
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Recognize emotions and affective dimensions"""
        features = self.features(x)
        
        # Get pooled features for regression
        pooled_features = nn.AdaptiveAvgPool2d((1, 1))(features).view(features.size(0), -1)
        
        # Emotion classification
        emotion_logits = self.classifier(features)
        emotion_probs = torch.softmax(emotion_logits, dim=1)
        
        # Affective dimensions
        affect = self.affect_regressor(pooled_features)
        arousal = affect[:, 0]
        valence = affect[:, 1]
        
        # Intensity
        intensity = self.intensity_regressor(pooled_features)
        
        return {
            "emotion_logits": emotion_logits,
            "emotion_probs": emotion_probs,
            "arousal": arousal,
            "valence": valence,
            "intensity": intensity
        }


class MultiModalFusion(nn.Module):
    """Multi-modal fusion layer for combining hand and emotion features"""
    
    def __init__(self, hand_dim: int, emotion_dim: int, fusion_dim: int = 512):
        super(MultiModalFusion, self).__init__()
        
        # Projections to common space
        self.hand_projection = nn.Linear(hand_dim, fusion_dim)
        self.emotion_projection = nn.Linear(emotion_dim, fusion_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Fusion layers
        self.fusion_layers = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Output heads
        self.gesture_classifier = nn.Linear(fusion_dim // 2, 100)  # 100 gestures
        self.emotion_enhancer = nn.Linear(fusion_dim // 2, emotion_dim)
    
    def forward(self, hand_features: torch.Tensor, emotion_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Fuse hand and emotion features"""
        # Project to common space
        hand_proj = self.hand_projection(hand_features)
        emotion_proj = self.emotion_projection(emotion_features)
        
        # Create sequence for attention
        sequence = torch.stack([hand_proj, emotion_proj], dim=1)  # [batch, 2, fusion_dim]
        
        # Apply attention
        attended, attention_weights = self.attention(sequence, sequence, sequence)
        
        # Concatenate attended features
        fused = torch.cat([attended[:, 0, :], attended[:, 1, :]], dim=1)
        
        # Apply fusion layers
        fused_features = self.fusion_layers(fused)
        
        # Generate outputs
        gesture_logits = self.gesture_classifier(fused_features)
        emotion_enhanced = self.emotion_enhancer(fused_features)
        
        return {
            "gesture_logits": gesture_logits,
            "emotion_enhanced": emotion_enhanced,
            "fused_features": fused_features,
            "attention_weights": attention_weights
        }
