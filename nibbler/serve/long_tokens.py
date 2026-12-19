"""NX2_LONG_TOKENS default, measured on an M5 Max (36 GB) on 2026-11-03 with a fine-tuned build of this architecture (set NX2_LONG_TOKENS to override): decode tok/s, speculative (spec) vs the paged sparse cache (long), and the speculative prefill peak (GB, cap 24.92): {"65536": [93.2, null, 23.58], "81920": [84.5, 68.4, 23.95], "98304": [59.1, 66.6, 24.31]}"""
LONG_TOKENS_DEFAULT = 94208
