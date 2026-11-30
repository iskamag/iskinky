#!/bin/bash
for ch in 256 1024; do
  for i in 1 2 3; do
    for v in new2 new3; do
      out=$(INK_CHUNK=$ch INK_KERNELS=/w/erisinky/target/ab_$v/k.so ./target/ab_$v/inkling bench -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf -f ref/long_prompt.txt -n 128 -c 4096 --effort none 2>/dev/null | grep decode)
      echo "ch=$ch pair=$i $v: $out"
    done
  done
done
