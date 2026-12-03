# `ref/mi/corpus` -- teacher-forced KL corpora

One sample per line; `inkling kld -f <file> --ref <dump> [--special]` prefills each line in
chunks and compares the next-token distribution at the last position of every chunk, so a line
shorter than `chunk` contributes exactly one compared position. The first `n` tokens of the
whole file are used (`-n`, default 98304).

| file | lines | what |
|---|---|---|
| `code_kl.txt` | 16 | the archive's `codeKL` set: Python/Rust/C/SQL prompts, chat-templated with `Thinking effort level: 0`, ending in the thinking opener. Needs `--special`. |
| `general_kl.txt` | 32 | `general-KL` floor: prose, memory/science explanation, code, SQL, arithmetic reasoning. Plain text, no template. |

Provenance: both were authored for the neon research pass and live untracked under
`ref/research/neon/data/{code_tmpl0,gkl_corpus}.txt`; they are copied here so the acceptance
numbers in `docs/mi-ledger.md` / commit messages can be reproduced without that checkout.
`code_kl.txt` positions are the first **thinking** token, not the first visible token -- the
template ends in `<|message_model|><|content_thinking|>`, matching the archive's
`add_generation_prompt=True` readout.

The numbers are not comparable across corpora: `codeKL` and `gKL` are separate measurements, and
neither is the 16-prompt engine `kld` over raw code used in `docs/mi-ledger.md` (that one is
untemplated, takes chunk boundaries, and is quoted as such).

## Contrast sets (direction mining, not KL)

`effort_contrast.txt` -- 8 instruction prompts captured twice, at `--effort none` and
`--effort high`; the only difference is the template's `Thinking effort level:` value, so a
difference of means per execution is a prompt-conditioned "deliberation" axis
(`tools/mi/directions.py`, profile in `ref/mi/dirs/effort.json`). Capture with
`inkling probe --mode prefill --prompts effort_contrast.txt -n 0`, once per effort.
