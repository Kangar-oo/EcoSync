"""
Training script for EchoSync models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import argparse
import os
from tqdm import tqdm
import json

from echosync import Config
from echosync.vision import SpatialStream, AffectiveStream, TemporalIntegration
from echosync.nlg import TransformerNLG, GrammarMapper
from echosync.models import ResNetBackbone, VGGBackbone, GestureSequenceLSTM


class ISLDataset(Dataset):
    """Dataset for ISL training data"""
    
    def __init__(self, data_dir: str, split: str = "train"):
        self.data_dir = data_dir
        self.split = split
        self.samples = self._load_samples()
    
    def _load_samples(self):
        """Load training samples"""
        # This is a placeholder - in practice, you would load actual ISL data
        samples = []
        
        # Generate synthetic data for demonstration
        num_samples = 1000 if self.split == "train" else 200
        
        for i in range(num_samples):
            sample = {
                "frames": np.random.rand(30, 224, 224, 3),  # 30 frames
                "hand_landmarks": np.random.rand(30, 42),     # 21 landmarks * 2 hands * 2 coords
                "emotion_labels": np.random.randint(0, 7, 30), # 7 emotions
                "gloss_labels": np.random.randint(0, 100, 30), # 100 glosses
                "text": "sample text"
            }
            samples.append(sample)
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


class EchoSyncTrainer:
    """Trainer for EchoSync models"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # Initialize models
        self.spatial_stream = SpatialStream(config).to(self.device)
        self.affective_stream = AffectiveStream(config).to(self.device)
        self.temporal_integration = TemporalIntegration(config).to(self.device)
        self.transformer_nlg = TransformerNLG(config).to(self.device)
        
        # Optimizers
        self.spatial_optimizer = optim.Adam(
            self.spatial_stream.parameters(), 
            lr=config.LEARNING_RATE
        )
        self.affective_optimizer = optim.Adam(
            self.affective_stream.parameters(), 
            lr=config.LEARNING_RATE
        )
        self.temporal_optimizer = optim.Adam(
            self.temporal_integration.parameters(), 
            lr=config.LEARNING_RATE
        )
        self.nlg_optimizer = optim.Adam(
            self.transformer_nlg.parameters(), 
            lr=config.LEARNING_RATE
        )
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        
        # Training state
        self.epoch = 0
        self.best_loss = float('inf')
        self.training_history = []
    
    def train_spatial_stream(self, dataloader: DataLoader, num_epochs: int = 10):
        """Train spatial stream (hand tracking)"""
        print("Training Spatial Stream...")
        
        self.spatial_stream.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                # Extract frames and landmarks
                frames = torch.tensor(batch["frames"], dtype=torch.float32).to(self.device)
                landmarks = torch.tensor(batch["hand_landmarks"], dtype=torch.float32).to(self.device)
                
                # Reshape frames for CNN
                batch_size, seq_len, h, w, c = frames.shape
                frames = frames.view(-1, c, h, w)  # Combine batch and sequence
                
                # Forward pass
                self.spatial_optimizer.zero_grad()
                outputs = self.spatial_stream(frames)
                
                # Calculate loss
                predicted_landmarks = outputs["landmarks"]
                # Reshape to match target
                predicted_landmarks = predicted_landmarksp.view(batch_size, seq_len, -1)
                
                loss = self.mse_loss(predicted_landmarks, landmarks)
                
                # Backward pass
                loss.backward()
                self.spatial_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint("spatial_stream", epoch, avg_loss)
    
    def train_affective_stream(self, dataloader: DataLoader, num_epochs: int = 10):
        """Train affective stream (emotion detection)"""
        print("Training Affective Stream...")
        
        self.affective_stream.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                # Extract frames and emotion labels
                frames = torch.tensor(batch["frames"], dtype=torch.float32).to(self.device)
                emotion_labels = torch.tensor(batch["emotion_labels"], dtype=torch.long).to(self.device)
                
                # Reshape frames
                batch_size, seq_len, h, w, c = frames.shape
                frames = frames.view(-1, c, h, w)
                emotion_labels = emotion_labels.view(-1)
                
                # Forward pass
                self.affective_optimizer.zero_grad()
                outputs = self.affective_stream(frames)
                
                # Calculate loss
                emotion_logits = outputs["emotion_logits"]
                loss = self.ce_loss(emotion_logits, emotion_labels)
                
                # Backward pass
                loss.backward()
                self.affective_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint("affective_stream", epoch, avg_loss)
    
    def train_temporal_integration(self, dataloader: DataLoader, num_epochs: int = 10):
        """Train temporal integration (LSTM)"""
        print("Training Temporal Integration...")
        
        self.temporal_integration.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                # Extract sequences
                hand_landmarks = torch.tensor(batch["hand_landmarks"], dtype=torch.float32).to(self.device)
                emotion_labels = torch.tensor(batch["emotion_labels"], dtype=torch.float32).to(self.device)
                gloss_labels = torch.tensor(batch["gloss_labels"], dtype=torch.long).to(self.device)
                
                # Prepare emotion vectors (one-hot encoding)
                emotion_vectors = torch.zeros(hand_landmarks.size(0), hand_landmarks.size(1), 7).to(self.device)
                for i in range(hand_landmarks.size(0)):
                    for j in range(hand_landmarks.size(1)):
                        emotion_idx = emotion_labels[i, j]
                        emotion_vectors[i, j, emotion_idx] = 1.0
                
                # Forward pass
                self.temporal_optimizer.zero_grad()
                outputs = self.temporal_integration(hand_landmarks, emotion_vectors)
                
                # Calculate loss
                gesture_logits = outputs["gesture_logits"]
                # Use last frame label for sequence classification
                target_labels = gloss_labels[:, -1]
                loss = self.ce_loss(gesture_logits, target_labels)
                
                # Backward pass
                loss.backward()
                self.temporal_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint("temporal_integration", epoch, avg_loss)
    
    def train_nlg(self, dataloader: DataLoader, num_epochs: int = 10):
        """Train Natural Language Generation model"""
        print("Training NLG Model...")
        
        self.transformer_nlg.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                # Extract data
                gloss_sequences = torch.tensor(batch["gloss_labels"], dtype=torch.long).to(self.device)
                emotion_vectors = torch.zeros(gloss_sequences.size(0), 7).to(self.device)
                
                # Create target sequences (simplified)
                target_sequences = gloss_sequences  # In practice, would be actual text tokens
                
                # Forward pass
                self.nlg_optimizer.zero_grad()
                outputs = self.transformer_nlg(gloss_sequences, target_sequences, emotion_vectors)
                
                # Calculate loss
                logits = outputs["logits"]
                # Reshape for cross entropy
                logits = logits.view(-1, logits.size(-1))
                targets = target_sequences.view(-1)
                loss = self.ce_loss(logits, targets)
                
                # Backward pass
                loss.backward()
                self.nlg_optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({"loss": loss.item()})
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint("nlg", epoch, avg_loss)
    
    def train_full_pipeline(self, dataloader: DataLoader, num_epochs: int = 20):
        """Train full pipeline end-to-end"""
        print("Training Full Pipeline...")
        
        # Put all models in training mode
        self.spatial_stream.train()
        self.affective_stream.train()
        self.temporal_integration.train()
        self.transformer_nlg.train()
        
        # Combined optimizer
        all_params = (list(self.spatial_stream.parameters()) + 
                    list(self.affective_stream.parameters()) +
                    list(self.temporal_integration.parameters()) +
                    list(self.transformer_nlg.parameters()))
        
        optimizer = optim.Adam(all_params, lr=self.config.LEARNING_RATE)
        
        for epoch in range(num_epochs):
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch in pbar:
                optimizer.zero_grad()
                
                # Extract data
                frames = torch.tensor(batch["frames"], dtype=torch.float32).to(self.device)
                hand_landmarks = torch.tensor(batch["hand_landmarks"], dtype=torch.float32).to(self.device)
                emotion_labels = torch.tensor(batch["emotion_labels"], dtype=torch.long).to(self.device)
                gloss_labels = torch.tensor(batch["gloss_labels"], dtype=torch.long).to(self.device)
                
                # Forward pass through pipeline
                # 1. Spatial stream
                batch_size, seq_len, h, w, c = frames.shape
                frames_flat = frames.view(-1, c, h, w)
                spatial_outputs = self.spatial_stream(frames_flat)
                
                # 2. Affective stream
                emotion_vectors = torch.zeros(batch_size, seq_len, 7).to(self.device)
                for i in range(batch_size):
                    for j in range(seq_len):
                        emotion_idx = emotion_labels[i, j]
                        emotion_vectors[i, j, emotion_idx] = 1.0
                
                affective_outputs = self.affective_stream(frames_flat)
                
                # 3. Temporal integration
                temporal_outputs = self.temporal_integration(hand_landmarks, emotion_vectors)
                
                # 4. NLG
                nlg_outputs = self.transformer_nlg(
                    gloss_sequences, gloss_sequences, emotion_vectors[:, 0, :]
                )
                
                # Calculate combined loss
                spatial_loss = self.mse_loss(
                    spatial_outputs["landmarks"].view(batch_size, seq_len, -1), 
                    hand_landmarks
                )
                
                emotion_loss = self.ce_loss(
                    affective_outputs["emotion_logits"], 
                    emotion_labels.view(-1)
                )
                
                gesture_loss = self.ce_loss(
                    temporal_outputs["gesture_logits"], 
                    gloss_labels[:, -1]
                )
                
                nlg_loss = self.ce_loss(
                    nlg_outputs["logits"].view(-1, nlg_outputs["logits"].size(-1)),
                    gloss_labels.view(-1)
                )
                
                # Combined loss
                total_batch_loss = spatial_loss + emotion_loss + gesture_loss + nlg_loss
                
                # Backward pass
                total_batch_loss.backward()
                optimizer.step()
                
                total_loss += total_batch_loss.item()
                num_batches += 1
                
                pbar.set_postfix({
                    "spatial": spatial_loss.item(),
                    "emotion": emotion_loss.item(), 
                    "gesture": gesture_loss.item(),
                    "nlg": nlg_loss.item(),
                    "total": total_batch_loss.item()
                })
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint("full_pipeline", epoch, avg_loss)
    
    def save_checkpoint(self, model_name: str, epoch: int, loss: float):
        """Save model checkpoint"""
        checkpoint_dir = f"checkpoints/{model_name}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "config": self.config.to_dict()
        }
        
        if model_name == "spatial_stream":
            checkpoint["model_state"] = self.spatial_stream.state_dict()
            checkpoint["optimizer_state"] = self.spatial_optimizer.state_dict()
        elif model_name == "affective_stream":
            checkpoint["model_state"] = self.affective_stream.state_dict()
            checkpoint["optimizer_state"] = self.affective_optimizer.state_dict()
        elif model_name == "temporal_integration":
            checkpoint["model_state"] = self.temporal_integration.state_dict()
            checkpoint["optimizer_state"] = self.temporal_optimizer.state_dict()
        elif model_name == "nlg":
            checkpoint["model_state"] = self.transformer_nlg.state_dict()
            checkpoint["optimizer_state"] = self.nlg_optimizer.state_dict()
        elif model_name == "full_pipeline":
            checkpoint["spatial_state"] = self.spatial_stream.state_dict()
            checkpoint["affective_state"] = self.affective_stream.state_dict()
            checkpoint["temporal_state"] = self.temporal_integration.state_dict()
            checkpoint["nlg_state"] = self.transformer_nlg.state_dict()
        
        torch.save(checkpoint, f"{checkpoint_dir}/best_model.pth")
        print(f"Saved {model_name} checkpoint at epoch {epoch}")
    
    def load_checkpoint(self, model_name: str, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if model_name == "spatial_stream":
            self.spatial_stream.load_state_dict(checkpoint["model_state"])
            self.spatial_optimizer.load_state_dict(checkpoint["optimizer_state"])
        elif model_name == "affective_stream":
            self.affective_stream.load_state_dict(checkpoint["model_state"])
            self.affective_optimizer.load_state_dict(checkpoint["optimizer_state"])
        elif model_name == "temporal_integration":
            self.temporal_integration.load_state_dict(checkpoint["model_state"])
            self.temporal_optimizer.load_state_dict(checkpoint["optimizer_state"])
        elif model_name == "nlg":
            self.transformer_nlg.load_state_dict(checkpoint["model_state"])
            self.nlg_optimizer.load_state_dict(checkpoint["optimizer_state"])
        elif model_name == "full_pipeline":
            self.spatial_stream.load_state_dict(checkpoint["spatial_state"])
            self.affective_stream.load_state_dict(checkpoint["affective_state"])
            self.temporal_integration.load_state_dict(checkpoint["temporal_state"])
            self.transformer_nlg.load_state_dict(checkpoint["nlg_state"])
        
        print(f"Loaded {model_name} checkpoint from {checkpoint_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="EchoSync Training")
    parser.add_argument("--model", choices=["spatial", "affective", "temporal", "nlg", "full"], 
                       default="full", help="Model to train")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    
    args = parser.parse_args()
    
    # Initialize config and trainer
    config = Config()
    config.LEARNING_RATE = args.learning_rate
    config.BATCH_SIZE = args.batch_size
    config.EPOCHS = args.epochs
    
    trainer = EchoSyncTrainer(config)
    
    # Create datasets and dataloaders
    train_dataset = ISLDataset(args.data_dir, "train")
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    print(f"Training {args.model} model for {args.epochs} epochs...")
    print(f"Batch size: {config.BATCH_SIZE}, Learning rate: {config.LEARNING_RATE}")
    
    # Train selected model
    if args.model == "spatial":
        trainer.train_spatial_stream(train_loader, args.epochs)
    elif args.model == "affective":
        trainer.train_affective_stream(train_loader, args.epochs)
    elif args.model == "temporal":
        trainer.train_temporal_integration(train_loader, args.epochs)
    elif args.model == "nlg":
        trainer.train_nlg(train_loader, args.epochs)
    elif args.model == "full":
        trainer.train_full_pipeline(train_loader, args.epochs)
    
    print("Training completed!")


if __name__ == "__main__":
    main()
