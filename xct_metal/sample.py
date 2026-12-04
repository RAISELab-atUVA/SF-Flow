#!/usr/bin/env python3
"""Run the shared SF-Flow sampler with this application's configuration."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sf_flow.sample import main

if __name__ == '__main__':
    main(HERE / 'config.json')
