from dataclasses import dataclass
from pathlib import Path
from ..service import RepresentationConfig, RepresentationService
DEFAULT_LEGACY_SCRIPT=str(Path(__file__).with_name("legacy.py"))
@dataclass
class TokenBestOfNConfig(RepresentationConfig):
    transformer_signal: str = 'text'
class TokenBestOfNService(RepresentationService):
    pass
