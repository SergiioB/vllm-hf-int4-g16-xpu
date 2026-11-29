#!/usr/bin/env python3
"""Standalone entry point for the GPTQ calibration and evaluation corpus builder."""
from hf_int4_g16_xpu.gptq_corpus import main

if __name__ == "__main__":
    main()
