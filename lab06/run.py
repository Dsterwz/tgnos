"""Сравнение вариантов GGUF по журналу запросов."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import psutil
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lab05.run import (ENCODER, MODEL, AutoTokenizer, count_tokens, load,
                       normalize, outcome, parse, prompt, retrieve,
                       split_documents)

ART = HERE / "artifacts"
JOURNAL = ART / "requests.jsonl"
METRICS = ART / "metrics.json"
VARIANTS = ("bf16", "q8_0", "q4_k_m")
HOST = "http://127.0.0.1:8090"
