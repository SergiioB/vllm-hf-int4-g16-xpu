#!/usr/bin/env python3
"""Standalone entry point for the Full-H GPTQ quantizer (writes packed layer files for --packed-from)."""
from hf_int4_g16_xpu.gptq_family import main

if __name__ == "__main__":
    main()
