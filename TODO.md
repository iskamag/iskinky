# TODO

Open, verified issues after the `serve`/pack cleanup. Each entry has the repro and what is already known.

## 1. Verify contrast tail: one packed pass, not decode-identical

`verify_batch_multi` runs the block's contrast tail as one packed pass, so token `b` reads the contrast
K/V rows of the tokens below it where a sequential decode step reads the real ones. Cost of the exact
form: one tail pass per token (measured +18% verify at T=4, +27% at T=8 against the packed pass), which
defeats the point of speculating, so the packed pass is what ships and the deviation is bounded in
`tests/specdec_exact.rs` (`check_packed_verify_deviation`: KLD < 0.05 against decode, at most one moved
argmax in ten).

Making it exact *and* one pass needs the contrast rows out of the block's cache reads without leaving the
batched kernels. Sized and attempted (`stash@{0}`, "wip batched-exact contrast"): the 3-tap history can
be read from the real `HIST`/`cs_pre` instead of a ring (the `hist_src` mode in
`k_verify_kvprep_multi`/`k_verify_postconv_multi`, conv history exonerated by A/B), but the attention of
row `b` still has to see the real rows below it, and doing that per row with the decode attention kernel
leaves the block at 4.4 logit delta against decode's 1.5 geometry floor -- so the remaining piece is a
batched attention that takes the row's own K/V from a scratch buffer and everything below it from the
page table.

`--spec-loop`'s own verify (`Engine::spec_loop_round_on`) keeps the same packed contrast for `ntok > 1`.

