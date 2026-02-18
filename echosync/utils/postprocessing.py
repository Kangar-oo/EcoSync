"""
Post-processing utilities for EchoSync pipeline
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag


class TextPostProcessor:
    """Post-process generated text for natural language quality"""
    
    def __init__(self):
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
        
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize generated text
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common capitalization issues
        text = self._fix_capitalization(text)
        
        # Fix punctuation
        text = self._fix_punctuation(text)
        
        # Remove repeated words
        text = self._remove_repeated_words(text)
        
        # Fix article usage
        text = self._fix_articles(text)
        
        return text.strip()
    
    def _fix_capitalization(self, text: str) -> str:
        """Fix capitalization issues"""
        # Capitalize first letter of sentences
        sentences = sent_tokenize(text)
        fixed_sentences = []
        
        for sentence in sentences:
            if sentence:
                # Capitalize first letter
                sentence = sentence[0].upper() + sentence[1:]
                
                # Capitalize 'I'
                sentence = re.sub(r'\bi\b', 'I', sentence)
                
                fixed_sentences.append(sentence)
        
        return ' '.join(fixed_sentences)
    
    def _fix_punctuation(self, text: str) -> str:
        """Fix punctuation issues"""
        # Add missing periods
        if text and text[-1] not in '.!?':
            text += '.'
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([,.!?])', r'\1', text)
        text = re.sub(r'([,.!?])(\w)', r'\1 \2', text)
        
        # Remove multiple punctuation
        text = re.sub(r'([,.!?])\1+', r'\1', text)
        
        return text
    
    def _remove_repeated_words(self, text: str) -> str:
        """Remove repeated words"""
        words = word_tokenize(text)
        if not words:
            return text
        
        filtered_words = [words[0]]
        
        for word in words[1:]:
            if word.lower() != filtered_words[-1].lower():
                filtered_words.append(word)
        
        return ' '.join(filtered_words)
    
    def _fix_articles(self, text: str) -> str:
        """Fix article usage (a/an)"""
        words = word_tokenize(text)
        if not words:
            return text
        
        fixed_words = []
        
        for i, word in enumerate(words):
            if word.lower() in ['a', 'an']:
                # Check next word
                if i + 1 < len(words):
                    next_word = words[i + 1].lower()
                    # Use 'an' before vowel sounds
                    if next_word[0] in 'aeiou':
                        fixed_words.append('an')
                    else:
                        fixed_words.append('a')
                else:
                    fixed_words.append(word)
            else:
                fixed_words.append(word)
        
        return ' '.join(fixed_words)
    
    def enhance_fluency(self, text: str) -> str:
        """
        Enhance text fluency and naturalness
        
        Args:
            text: Input text
            
        Returns:
            Enhanced text
        """
        # Add appropriate connectors
        text = self._add_connectors(text)
        
        # Improve word choice
        text = self._improve_word_choice(text)
        
        # Ensure subject-verb agreement
        text = self._fix_subject_verb_agreement(text)
        
        return text
    
    def _add_connectors(self, text: str) -> str:
        """Add appropriate sentence connectors"""
        sentences = sent_tokenize(text)
        
        if len(sentences) <= 1:
            return text
        
        # Simple heuristic for adding connectors
        connectors = ['Also', 'Furthermore', 'In addition', 'Moreover', 'However', 'Therefore']
        
        # Add connector to second sentence if appropriate
        if len(sentences) > 1:
            # Simple check: if sentences are related, add connector
            if np.random.random() > 0.5:  # 50% chance to add connector
                connector = np.random.choice(connectors)
                sentences[1] = f"{connector}, {sentences[1].lower()}"
        
        return ' '.join(sentences)
    
    def _improve_word_choice(self, text: str) -> str:
        """Improve word choice for better expression"""
        word_improvements = {
            'good': ['excellent', 'wonderful', 'great', 'fantastic'],
            'bad': ['terrible', 'awful', 'poor', 'unfortunate'],
            'big': ['large', 'huge', 'enormous', 'massive'],
            'small': ['tiny', 'little', 'compact', 'minute'],
            'said': ['mentioned', 'stated', 'explained', 'expressed'],
            'get': ['obtain', 'receive', 'acquire', 'gain'],
            'make': ['create', 'produce', 'generate', 'form']
        }
        
        words = word_tokenize(text)
        improved_words = []
        
        for word in words:
            word_lower = word.lower()
            if word_lower in word_improvements and np.random.random() > 0.7:
                # 30% chance to replace with better word
                replacement = np.random.choice(word_improvements[word_lower])
                # Preserve capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                improved_words.append(replacement)
            else:
                improved_words.append(word)
        
        return ' '.join(improved_words)
    
    def _fix_subject_verb_agreement(self, text: str) -> str:
        """Fix subject-verb agreement issues"""
        # This is a simplified implementation
        # In practice, you'd want more sophisticated NLP parsing
        
        words = word_tokenize(text)
        tagged_words = pos_tag(words)
        
        fixed_words = []
        i = 0
        
        while i < len(tagged_words):
            word, tag = tagged_words[i]
            
            # Check for common agreement issues
            if tag == 'VBZ' and i > 0:  # Third person singular present
                prev_word, prev_tag = tagged_words[i-1]
                if prev_tag in ['NN', 'NNS']:  # Noun
                    # Check if it's plural
                    if prev_word.endswith('s') and not prev_word.endswith('ss'):
                        # Change to plural verb form
                        if word.endswith('s'):
                            fixed_words.append(word[:-1])
                        else:
                            fixed_words.append(word)
                    else:
                        fixed_words.append(word)
                else:
                    fixed_words.append(word)
            else:
                fixed_words.append(word)
            
            i += 1
        
        return ' '.join(fixed_words)


class AudioPostProcessor:
    """Post-process generated audio for better quality"""
    
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
    
    def enhance_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Enhance audio quality
        
        Args:
            audio: Input audio signal
            
        Returns:
            Enhanced audio
        """
        if len(audio) == 0:
            return audio
        
        # Apply noise reduction
        audio = self._reduce_noise(audio)
        
        # Normalize audio
        audio = self._normalize_audio(audio)
        
        # Apply dynamic range compression
        audio = self._compress_dynamic_range(audio)
        
        # Add subtle reverb for naturalness
        audio = self._add_reverb(audio)
        
        return audio
    
    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """Simple noise reduction"""
        # Use spectral subtraction (simplified)
        if len(audio) < 1024:
            return audio
        
        # Estimate noise from silence (first few samples)
        noise_profile = np.abs(audio[:256])
        noise_threshold = np.mean(noise_profile) + 2 * np.std(noise_profile)
        
        # Apply noise gate
        clean_audio = audio.copy()
        clean_audio[np.abs(clean_audio) < noise_threshold] *= 0.1
        
        return clean_audio
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to optimal level"""
        if len(audio) == 0:
            return audio
        
        # Peak normalization
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            target_level = 0.95  # Target peak level
            audio = audio * (target_level / max_val)
        
        return audio
    
    def _compress_dynamic_range(self, audio: np.ndarray, ratio: float = 4.0) -> np.ndarray:
        """Apply dynamic range compression"""
        if len(audio) == 0:
            return audio
        
        # Simple compression: reduce loud parts, boost quiet parts
        threshold = 0.7
        makeup_gain = 1.1
        
        compressed_audio = audio.copy()
        
        # Compress above threshold
        mask = np.abs(audio) > threshold
        compressed_audio[mask] = threshold + (audio[mask] - threshold) / ratio
        
        # Apply makeup gain
        compressed_audio *= makeup_gain
        
        return compressed_audio
    
    def _add_reverb(self, audio: np.ndarray, wet_level: float = 0.1) -> np.ndarray:
        """Add subtle reverb for naturalness"""
        if len(audio) == 0:
            return audio
        
        # Simple convolution reverb using exponentially decaying impulse response
        reverb_length = int(0.3 * self.sample_rate)  # 300ms reverb
        impulse_response = np.exp(-np.linspace(0, 5, reverb_length))
        impulse_response = impulse_response / np.sum(impulse_response)
        
        # Convolve audio with impulse response
        if len(audio) >= len(impulse_response):
            reverb_signal = np.convolve(audio, impulse_response, mode='same')
        else:
            reverb_signal = np.convolve(audio, impulse_response, mode='valid')
        
        # Mix dry and wet signals
        if len(reverb_signal) == len(audio):
            mixed_audio = (1 - wet_level) * audio + wet_level * reverb_signal
        else:
            mixed_audio = audio
        
        return mixed_audio
    
    def trim_silence(self, audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
        """
        Trim silence from beginning and end of audio
        
        Args:
            audio: Input audio
            threshold: Silence threshold
            
        Returns:
            Trimmed audio
        """
        if len(audio) == 0:
            return audio
        
        # Find start and end of audio above threshold
        audio_abs = np.abs(audio)
        above_threshold = audio_abs > threshold
        
        if not np.any(above_threshold):
            return audio  # All silence
        
        start_idx = np.argmax(above_threshold)
        end_idx = len(audio) - np.argmax(above_threshold[::-1])
        
        return audio[start_idx:end_idx]
    
    def crossfade_audio(self, audio1: np.ndarray, audio2: np.ndarray, 
                       fade_duration: float = 0.1) -> np.ndarray:
        """
        Crossfade between two audio segments
        
        Args:
            audio1: First audio segment
            audio2: Second audio segment
            fade_duration: Crossfade duration in seconds
            
        Returns:
            Crossfaded audio
        """
        if len(audio1) == 0:
            return audio2
        if len(audio2) == 0:
            return audio1
        
        fade_samples = int(fade_duration * self.sample_rate)
        fade_samples = min(fade_samples, len(audio1), len(audio2))
        
        if fade_samples <= 1:
            return np.concatenate([audio1, audio2])
        
        # Create fade curves
        fade_out = np.linspace(1, 0, fade_samples)
        fade_in = np.linspace(0, 1, fade_samples)
        
        # Apply crossfade
        result = audio1.copy()
        result[-fade_samples:] *= fade_out
        
        crossfade_part = audio2[:fade_samples] * fade_in
        result[-fade_samples:] += crossfade_part
        
        # Add remaining part of audio2
        result = np.concatenate([result, audio2[fade_samples:]])
        
        return result


class EmotionPostProcessor:
    """Post-process emotion vectors for consistency"""
    
    def __init__(self, emotion_categories: List[str]):
        self.emotion_categories = emotion_categories
    
    def smooth_emotion_sequence(self, emotion_sequence: List[np.ndarray], 
                               window_size: int = 5) -> List[np.ndarray]:
        """
        Apply temporal smoothing to emotion sequence
        
        Args:
            emotion_sequence: Sequence of emotion vectors
            window_size: Smoothing window size
            
        Returns:
            Smoothed emotion sequence
        """
        if len(emotion_sequence) < window_size:
            return emotion_sequence
        
        smoothed = []
        
        for i in range(len(emotion_sequence)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(emotion_sequence), i + window_size // 2 + 1)
            
            # Average emotion vectors in window
            window_vectors = emotion_sequence[start_idx:end_idx]
            smoothed_vector = np.mean(window_vectors, axis=0)
            
            # Renormalize to probability distribution
            smoothed_vector = smoothed_vector / np.sum(smoothed_vector)
            
            smoothed.append(smoothed_vector)
        
        return smoothed
    
    def enhance_emotion_contrast(self, emotion_vector: np.ndarray, 
                                enhancement_factor: float = 1.2) -> np.ndarray:
        """
        Enhance emotion contrast for more expressive output
        
        Args:
            emotion_vector: Input emotion vector
            enhancement_factor: Factor to enhance contrast
            
        Returns:
            Enhanced emotion vector
        """
        enhanced = emotion_vector.copy()
        
        # Apply power transformation to enhance differences
        enhanced = np.power(enhanced, 1.0 / enhancement_factor)
        
        # Renormalize
        enhanced = enhanced / np.sum(enhanced)
        
        return enhanced
    
    def blend_emotion_with_context(self, current_emotion: np.ndarray,
                                  context_emotion: np.ndarray,
                                  weight: float = 0.3) -> np.ndarray:
        """
        Blend current emotion with contextual emotion
        
        Args:
            current_emotion: Current frame emotion
            context_emotion: Context emotion (e.g., from previous frames)
            weight: Weight for context emotion
            
        Returns:
            Blended emotion vector
        """
        blended = (1 - weight) * current_emotion + weight * context_emotion
        
        # Renormalize
        blended = blended / np.sum(blended)
        
        return blended
    
    def validate_emotion_consistency(self, emotion_sequence: List[np.ndarray],
                                   max_change_threshold: float = 0.5) -> List[bool]:
        """
        Validate emotion consistency across sequence
        
        Args:
            emotion_sequence: Sequence of emotion vectors
            max_change_threshold: Maximum allowed change between frames
            
        Returns:
            List of consistency flags for each frame
        """
        if len(emotion_sequence) < 2:
            return [True] * len(emotion_sequence)
        
        consistency_flags = [True]  # First frame is always consistent
        
        for i in range(1, len(emotion_sequence)):
            # Calculate change from previous frame
            change = np.linalg.norm(emotion_sequence[i] - emotion_sequence[i-1])
            
            # Check if change is within threshold
            is_consistent = change <= max_change_threshold
            consistency_flags.append(is_consistent)
        
        return consistency_flags
