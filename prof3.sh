#!/bin/bash
rm -rf /tmp/prof_attn; mkdir -p /tmp/prof_attn; cd /tmp/prof_attn
rocprofv3 --kernel-trace -o tr -- /w/erisinky/target/release/inkling bench -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf -f /w/erisinky/ref/long_prompt.txt -n 128 -c 4096 --effort none >/dev/null 2>&1
