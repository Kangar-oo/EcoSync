"""
NLG Layer: Transformer-based Encoder-Decoder Model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import Dict, List, Tuple, Optional
import numpy as np
from ..config import Config


class TransformerEncoder(nn.Module):
    """Transformer Encoder for gloss sequence processing"""
    
    def __init__(self, config: Config):
        super(TransformerEncoder, self).__init__()
        self.config = config
        self.vocab_size = 100  # Number of glosses
        self.d_model = config.HIDDEN_SIZE
        self.num_layers = config.NUM_LAYERS
        self.num_heads = config.NUM_ATTENTION_HEADS
        self.d_ff = 2048
        self.dropout = 0.1
        
        # Embedding layer
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.positional_encoding = self._create_positional_encoding(1000, self.d_model)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=self.num_layers
        )
        
        # Emotion integration layer
        self.emotion_projection = nn.Linear(len(config.EMOTION_CATEGORIES) + 3, self.d_model)
        self.emotion_gate = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Sigmoid()
        )
    
    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create positional encoding matrix"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)
    
    def forward(self, gloss_sequence: torch.Tensor, emotion_vector: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder
        
        Args:
            gloss_sequence: Gloss sequence of shape (batch, seq_len)
            emotion_vector: Emotion vector of shape (batch, emotion_dim)
            
        Returns:
            Encoded sequence with emotion integration
        """
        batch_size, seq_len = gloss_sequence.size()
        
        # Embed gloss sequence
        embedded = self.embedding(gloss_sequence)
        
        # Add positional encoding
        positional_encoding = self.positional_encoding[:, :seq_len, :].to(gloss_sequence.device)
        embedded = embedded + positional_encoding
        
        # Project emotion vector
        emotion_projected = self.emotion_projection(emotion_vector).unsqueeze(1)
        emotion_projected = emotion_projected.expand(-1, seq_len, -1)
        
        # Integrate emotion using gating
        combined = torch.cat([embedded, emotion_projected], dim=2)
        gate = self.emotion_gate(combined)
        
        # Apply emotion gating
        emotion_enhanced = embedded * gate + emotion_projected * (1 - gate)
        
        # Pass through transformer encoder
        encoded = self.transformer_encoder(emotion_enhanced)
        
        return encoded


class TransformerDecoder(nn.Module):
    """Transformer Decoder for text generation"""
    
    def __init__(self, config: Config):
        super(TransformerDecoder, self).__init__()
        self.config = config
        self.vocab_size = config.VOCAB_SIZE
        self.d_model = config.HIDDEN_SIZE
        self.num_layers = config.NUM_LAYERS
        self.num_heads = config.NUM_ATTENTION_HEADS
        self.d_ff = 2048
        self.dropout = 0.1
        self.max_seq_len = config.MAX_SEQUENCE_LENGTH
        
        # Embedding layer
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.positional_encoding = self._create_positional_encoding(self.max_seq_len, self.d_model)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.num_layers
        )
        
        # Output projection
        self.output_projection = nn.Linear(self.d_model, self.vocab_size)
        
        # Emotion integration for decoder
        self.emotion_projection = nn.Linear(len(config.EMOTION_CATEGORIES) + 3, self.d_model)
    
    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create positional encoding matrix"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)
    
    def forward(self, target_sequence: torch.Tensor, encoder_output: torch.Tensor, 
                emotion_vector: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through decoder
        
        Args:
            target_sequence: Target sequence of shape (batch, tgt_len)
            encoder_output: Encoder output of shape (batch, src_len, d_model)
            emotion_vector: Emotion vector of shape (batch, emotion_dim)
            tgt_mask: Target mask for causal attention
            
        Returns:
            Output logits of shape (batch, tgt_len, vocab_size)
        """
        batch_size, tgt_len = target_sequence.size()
        
        # Embed target sequence
        embedded = self.embedding(target_sequence)
        
        # Add positional encoding
        positional_encoding = self.positional_encoding[:, :tgt_len, :].to(target_sequence.device)
        embedded = embedded + positional_encoding
        
        # Project and integrate emotion
        emotion_projected = self.emotion_projection(emotion_vector).unsqueeze(1)
        emotion_projected = emotion_projected.expand(-1, tgt_len, -1)
        embedded = embedded + emotion_projected
        
        # Pass through transformer decoder
        decoded = self.transformer_decoder(
            tgt=embedded,
            memory=encoder_output,
            tgt_mask=tgt_mask
        )
        
        # Project to vocabulary
        output_logits = self.output_projection(decoded)
        
        return output_logits


class TransformerNLG(nn.Module):
    """Complete Transformer-based Natural Language Generation model"""
    
    def __init__(self, config: Config):
        super(TransformerNLG, self).__init__()
        self.config = config
        
        # Initialize encoder and decoder
        self.encoder = TransformerEncoder(config)
        self.decoder = TransformerDecoder(config)
        
        # Load pre-trained tokenizer for text generation
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except:
            # Fallback to basic tokenizer if model not available
            self.tokenizer = None
        
        # Emotion vocabulary modulation
        self.emotion_vocab_modulator = nn.ModuleDict({
            emotion: nn.Linear(config.HIDDEN_SIZE, config.VOCAB_SIZE)
            for emotion in config.EMOTION_CATEGORIES
        })
    
    def forward(self, gloss_sequence: torch.Tensor, target_sequence: torch.Tensor, 
                emotion_vector: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through complete NLG model
        
        Args:
            gloss_sequence: Input gloss sequence
            target_sequence: Target text sequence
            emotion_vector: Emotion vector
            
        Returns:
            Dict containing output logits and attention weights
        """
        # Encode gloss sequence with emotion
        encoder_output = self.encoder(gloss_sequence, emotion_vector)
        
        # Create target mask for causal attention
        tgt_seq_len = target_sequence.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len).to(target_sequence.device)
        
        # Decode to text with emotion
        decoder_output = self.decoder(
            target_sequence, 
            encoder_output, 
            emotion_vector, 
            tgt_mask
        )
        
        # Apply emotion-specific vocabulary modulation
        dominant_emotion_idx = torch.argmax(emotion_vector[:, :len(self.config.EMOTION_CATEGORIES)], dim=1)
        modulated_output = decoder_output.clone()
        
        for i, emotion_idx in enumerate(dominant_emotion_idx):
            emotion_name = self.config.EMOTION_CATEGORIES[emotion_idx.item()]
            if emotion_name in self.emotion_vocab_modulator:
                modulation = self.emotion_vocab_modulator[emotion_name](encoder_output[:, i:i+1, :])
                modulated_output[i] = decoder_output[i] + 0.1 * modulation.squeeze(1)
        
        return {
            "logits": modulated_output,
            "encoder_output": encoder_output,
            "decoder_output": decoder_output
        }
    
    def generate(self, gloss_sequence: torch.Tensor, emotion_vector: torch.Tensor, 
                 max_length: int = 50) -> List[str]:
        """
        Generate text from gloss sequence and emotion
        
        Args:
            gloss_sequence: Input gloss sequence
            emotion_vector: Emotion vector
            max_length: Maximum generation length
            
        Returns:
            List of generated tokens
        """
        self.eval()
        with torch.no_grad():
            # Encode input
            encoder_output = self.encoder(gloss_sequence, emotion_vector)
            
            # Start with BOS token
            if self.tokenizer:
                bos_token = self.tokenizer.bos_token_id or 1
            else:
                bos_token = 1
            
            generated_tokens = [bos_token]
            
            for _ in range(max_length):
                # Convert to tensor
                target_tensor = torch.tensor([generated_tokens], dtype=torch.long).to(gloss_sequence.device)
                
                # Create mask
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(len(generated_tokens)).to(gloss_sequence.device)
                
                # Decode
                decoder_output = self.decoder(
                    target_tensor,
                    encoder_output,
                    emotion_vector,
                    tgt_mask
                )
                
                # Get next token
                next_token_logits = decoder_output[0, -1, :]
                next_token_probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.argmax(next_token_probs).item()
                
                # Stop if EOS token
                if (self.tokenizer and next_token == self.tokenizer.eos_token_id) or next_token == 2:
                    break
                
                generated_tokens.append(next_token)
            
            # Convert tokens to text
            if self.tokenizer:
                text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                return text.split()
            else:
                return [str(token) for token in generated_tokens]
    
    def translate_gloss_to_text(self, gloss_sequence: List[int], emotion_vector: np.ndarray) -> str:
        """
        Translate gloss sequence to text with emotion modulation
        
        Args:
            gloss_sequence: List of gloss IDs
            emotion_vector: Emotion probability vector
            
        Returns:
            Generated text string
        """
        # Convert to tensors
        gloss_tensor = torch.tensor([gloss_sequence], dtype=torch.long)
        emotion_tensor = torch.tensor([emotion_vector], dtype=torch.float32)
        
        # Generate text
        generated_tokens = self.generate(gloss_tensor, emotion_tensor)
        
        # Join tokens into text
        if isinstance(generated_tokens[0], str):
            return " ".join(generated_tokens)
        else:
            return " ".join(str(token) for token in generated_tokens)
