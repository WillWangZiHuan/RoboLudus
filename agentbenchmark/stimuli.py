"""Verbatim stimuli used for P1. Keep text and scene identifiers byte-stable."""
import json
from pathlib import Path

TEXT = json.loads(Path(__file__).with_name("p1_inputs.json").read_bytes())
