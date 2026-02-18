"""
Synthesis Layer: SSML Generator for Affective Speech Synthesis
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
from typing import Dict, List, Optional, Tuple
from ..config import Config


class SSMLGenerator:
    """SSML Generator for creating emotion-modulated speech markup"""
    
    def __init__(self, config: Config):
        self.config = config
        self.emotion_categories = config.EMOTION_CATEGORIES
        
        # Emotion-to-SSML parameter mappings
        self.emotion_mappings = {
            "happy": {
                "pitch": "+20%",
                "rate": "+10%",
                "volume": "+5dB",
                "emphasis": "moderate",
                "break_strength": "medium"
            },
            "sad": {
                "pitch": "-15%",
                "rate": "-20%",
                "volume": "-3dB",
                "emphasis": "light",
                "break_strength": "strong"
            },
            "angry": {
                "pitch": "+30%",
                "rate": "+25%",
                "volume": "+8dB",
                "emphasis": "strong",
                "break_strength": "weak"
            },
            "fear": {
                "pitch": "+25%",
                "rate": "+30%",
                "volume": "+2dB",
                "emphasis": "moderate",
                "break_strength": "weak"
            },
            "surprise": {
                "pitch": "+35%",
                "rate": "+15%",
                "volume": "+4dB",
                "emphasis": "strong",
                "break_strength": "medium"
            },
            "disgust": {
                "pitch": "-10%",
                "rate": "+5%",
                "volume": "-2dB",
                "emphasis": "light",
                "break_strength": "medium"
            },
            "neutral": {
                "pitch": "default",
                "rate": "default",
                "volume": "default",
                "emphasis": "none",
                "break_strength": "medium"
            }
        }
        
        # Punctuation-based prosody rules
        self.punctuation_rules = {
            ".": {"break": "500ms", "pitch": "-5%"},
            "!": {"break": "300ms", "pitch": "+10%"},
            "?": {"break": "400ms", "pitch": "+15%"},
            ",": {"break": "200ms", "pitch": "default"},
            ";": {"break": "300ms", "pitch": "default"},
            ":": {"break": "250ms", "pitch": "default"}
        }
        
        # Word emphasis patterns
        self.emphasis_words = {
            "important": ["important", "crucial", "essential", "critical", "vital"],
            "emotional": ["love", "hate", "beautiful", "terrible", "amazing"],
            "intensity": ["very", "extremely", "absolutely", "completely", "totally"]
        }
    
    def generate_ssml(self, text: str, emotion_vector: np.ndarray, 
                     arousal: float = 0.0, valence: float = 0.0) -> str:
        """
        Generate SSML markup from text and emotion data
        
        Args:
            text: Input text to synthesize
            emotion_vector: Emotion probability vector
            arousal: Arousal value (-1 to 1)
            valence: Valence value (-1 to 1)
            
        Returns:
            SSML markup string
        """
        # Identify dominant emotion
        dominant_emotion = self._identify_dominant_emotion(emotion_vector)
        
        # Get emotion parameters
        emotion_params = self.emotion_mappings.get(dominant_emotion, self.emotion_mappings["neutral"])
        
        # Adjust parameters based on arousal and valence
        adjusted_params = self._adjust_emotion_parameters(emotion_params, arousal, valence)
        
        # Parse text into sentences and words
        sentences = self._parse_text(text)
        
        # Generate SSML structure
        ssml_root = ET.Element("speak")
        ssml_root.set("version", "1.0")
        ssml_root.set("xmlns", "http://www.w3.org/2001/10/synthesis")
        ssml_root.set("xml:lang", "en-US")
        
        # Add voice element with emotion settings
        voice = ET.SubElement(ssml_root, "voice")
        
        # Add prosody element for overall emotion
        prosody = ET.SubElement(voice, "prosody")
        prosody.set("pitch", adjusted_params["pitch"])
        prosody.set("rate", adjusted_params["rate"])
        prosody.set("volume", adjusted_params["volume"])
        
        # Process each sentence
        for i, sentence in enumerate(sentences):
            if i > 0:
                # Add sentence break
                break_element = ET.SubElement(prosody, "break")
                break_element.set("time", "600ms")
            
            # Process sentence words
            self._process_sentence(prosody, sentence, adjusted_params, emotion_vector)
        
        # Convert to pretty-printed XML
        ssml_string = minidom.parseString(ET.tostring(ssml_root)).toprettyxml(indent="  ")
        
        # Clean up XML declaration and extra whitespace
        ssml_lines = ssml_string.split('\n')
        ssml_lines = [line for line in ssml_lines if line.strip() and not line.strip().startswith('?xml')]
        
        return '\n'.join(ssml_lines)
    
    def _identify_dominant_emotion(self, emotion_vector: np.ndarray) -> str:
        """Identify the dominant emotion from probability vector"""
        if len(emotion_vector) != len(self.emotion_categories):
            return "neutral"
        
        dominant_idx = np.argmax(emotion_vector)
        return self.emotion_categories[dominant_idx]
    
    def _adjust_emotion_parameters(self, base_params: Dict, arousal: float, valence: float) -> Dict:
        """Adjust emotion parameters based on arousal and valence"""
        adjusted_params = base_params.copy()
        
        # Adjust pitch based on arousal
        if arousal > 0.5:
            # High arousal -> increase pitch
            pitch_adjustment = f"+{int(arousal * 20)}%"
            if adjusted_params["pitch"] != "default":
                # Combine with existing pitch
                if "+" in adjusted_params["pitch"]:
                    base_pitch = int(adjusted_params["pitch"].replace("+", "").replace("%", ""))
                    adjusted_params["pitch"] = f"+{base_pitch + int(arousal * 20)}%"
        elif arousal < -0.5:
            # Low arousal -> decrease pitch
            pitch_adjustment = f"{int(arousal * 15)}%"
            if adjusted_params["pitch"] != "default":
                if "-" in adjusted_params["pitch"]:
                    base_pitch = int(adjusted_params["pitch"].replace("-", "").replace("%", ""))
                    adjusted_params["pitch"] = f"-{base_pitch + int(abs(arousal) * 15)}%"
        
        # Adjust rate based on arousal
        if arousal > 0.3:
            rate_adjustment = f"+{int(arousal * 15)}%"
            if adjusted_params["rate"] != "default" and "+" in adjusted_params["rate"]:
                base_rate = int(adjusted_params["rate"].replace("+", "").replace("%", ""))
                adjusted_params["rate"] = f"+{base_rate + int(arousal * 15)}%"
        elif arousal < -0.3:
            rate_adjustment = f"{int(arousal * 10)}%"
            if adjusted_params["rate"] != "default" and "-" in adjusted_params["rate"]:
                base_rate = int(adjusted_params["rate"].replace("-", "").replace("%", ""))
                adjusted_params["rate"] = f"-{base_rate + int(abs(arousal) * 10)}%"
        
        # Adjust volume based on valence
        if valence > 0.3:
            # Positive valence -> increase volume slightly
            if adjusted_params["volume"] != "default" and "+" in adjusted_params["volume"]:
                base_volume = int(adjusted_params["volume"].replace("+", "").replace("dB", ""))
                adjusted_params["volume"] = f"+{base_volume + 2}dB"
        elif valence < -0.3:
            # Negative valence -> decrease volume slightly
            if adjusted_params["volume"] != "default" and "-" in adjusted_params["volume"]:
                base_volume = int(adjusted_params["volume"].replace("-", "").replace("dB", ""))
                adjusted_params["volume"] = f"-{base_volume + 1}dB"
        
        return adjusted_params
    
    def _parse_text(self, text: str) -> List[str]:
        """Parse text into sentences"""
        # Simple sentence splitting based on punctuation
        sentences = []
        current_sentence = ""
        
        for char in text:
            current_sentence += char
            if char in ".!?":
                if current_sentence.strip():
                    sentences.append(current_sentence.strip())
                current_sentence = ""
        
        # Add remaining text
        if current_sentence.strip():
            sentences.append(current_sentence.strip())
        
        return sentences
    
    def _process_sentence(self, parent_element: ET.Element, sentence: str, 
                         emotion_params: Dict, emotion_vector: np.ndarray):
        """Process a single sentence and add SSML elements"""
        # Split sentence into words
        words = sentence.split()
        
        for i, word in enumerate(words):
            # Check for punctuation
            has_punctuation = False
            punctuation = ""
            clean_word = word
            
            if word and word[-1] in self.punctuation_rules:
                punctuation = word[-1]
                clean_word = word[:-1]
                has_punctuation = True
            
            # Determine if word needs emphasis
            emphasis_level = self._determine_emphasis(clean_word, emotion_vector)
            
            # Create word element
            if emphasis_level != "none":
                word_element = ET.SubElement(parent_element, "emphasis")
                word_element.set("level", emphasis_level)
                word_text = clean_word
            else:
                word_element = parent_element
                word_text = clean_word
            
            # Add word text
            if word_text:
                text_node = word_element if isinstance(word_element, ET.Element) else parent_element
                if hasattr(text_node, 'text'):
                    if text_node.text:
                        text_node.text += " " + word_text
                    else:
                        text_node.text = word_text
                else:
                    # For parent_element, we need to handle differently
                    if len(text_node) == 0:
                        text_node.text = word_text
                    else:
                        text_node[-1].tail = (text_node[-1].tail or "") + " " + word_text
            
            # Add punctuation break if needed
            if has_punctuation and punctuation in self.punctuation_rules:
                break_element = ET.SubElement(parent_element, "break")
                break_time = self.punctuation_rules[punctuation]["break"]
                break_element.set("time", break_time)
                
                # Add pitch modification for punctuation
                pitch_mod = self.punctuation_rules[punctuation]["pitch"]
                if pitch_mod != "default":
                    pitch_element = ET.SubElement(parent_element, "prosody")
                    pitch_element.set("pitch", pitch_mod)
                    pitch_element.text = punctuation
                else:
                    if len(parent_element) > 0:
                        parent_element[-1].tail = (parent_element[-1].tail or "") + punctuation
                    else:
                        parent_element.text = (parent_element.text or "") + punctuation
            
            # Add word break if needed
            if i < len(words) - 1:
                break_element = ET.SubElement(parent_element, "break")
                break_element.set("time", "100ms")
    
    def _determine_emphasis(self, word: str, emotion_vector: np.ndarray) -> str:
        """Determine emphasis level for a word"""
        word_lower = word.lower()
        
        # Check for emphasis words
        for category, emphasis_words in self.emphasis_words.items():
            if word_lower in emphasis_words:
                if category == "important":
                    return "strong"
                elif category == "emotional":
                    return "moderate"
                elif category == "intensity":
                    return "moderate"
        
        # Check emotion intensity
        emotion_intensity = np.max(emotion_vector)
        if emotion_intensity > 0.7:
            return "moderate"
        elif emotion_intensity > 0.5:
            return "light"
        
        return "none"
    
    def add_emotional_effects(self, ssml: str, effects: Dict[str, any]) -> str:
        """Add additional emotional effects to existing SSML"""
        # Parse existing SSML
        try:
            root = ET.fromstring(ssml)
        except:
            return ssml  # Return original if parsing fails
        
        # Add sound effects if specified
        if "sound_effects" in effects:
            for effect in effects["sound_effects"]:
                sound_element = ET.Element("audio")
                sound_element.set("src", effect["src"])
                if "volume" in effect:
                    sound_element.set("volume", effect["volume"])
                
                # Insert at beginning
                root.insert(0, sound_element)
        
        # Add background music if specified
        if "background_music" in effects:
            music = effects["background_music"]
            music_element = ET.Element("audio")
            music_element.set("src", music["src"])
            music_element.set("repeat", "looped")
            music_element.set("volume", music.get("volume", "-10dB"))
            
            # Insert at beginning
            root.insert(0, music_element)
        
        # Convert back to string
        return minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    
    def validate_ssml(self, ssml: str) -> Tuple[bool, List[str]]:
        """Validate SSML markup and return errors if any"""
        errors = []
        
        try:
            # Try to parse XML
            ET.fromstring(ssml)
        except ET.ParseError as e:
            errors.append(f"XML parsing error: {str(e)}")
            return False, errors
        
        # Check for required elements
        if "<speak" not in ssml:
            errors.append("Missing root <speak> element")
        
        if "<prosody" not in ssml:
            errors.append("Missing <prosody> element for emotion control")
        
        # Check for valid emotion parameters
        valid_emotions = set(self.emotion_mappings.keys())
        for emotion in valid_emotions:
            if emotion in ssml.lower() and emotion not in self.emotion_mappings:
                errors.append(f"Unknown emotion: {emotion}")
        
        return len(errors) == 0, errors
