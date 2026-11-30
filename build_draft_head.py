#!/usr/bin/env python3
"""Standalone entry point: build or verify a reduced-vocabulary hf_int4_g16 draft lm_head."""
import sys

from hf_int4_g16_xpu.draft_head import main

if __name__ == "__main__":
    sys.exit(main())
