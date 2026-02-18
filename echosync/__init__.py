"""
EchoSync: Real-time ISL to Speech Translation Framework
"""

__version__ = "1.0.0"
__author__ = "EchoSync Team"

from .main import EchoSyncPipeline
from .config import Config

__all__ = ["EchoSyncPipeline", "Config"]
