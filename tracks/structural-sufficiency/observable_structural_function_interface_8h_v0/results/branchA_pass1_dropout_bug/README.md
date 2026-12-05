# First-pass branch A runs (superseded, kept for the record)

These are the six formal arms as they were first executed at commit
`6cf4f81b`. MolLipo evaluation ran with the pooled-representation `Dropout(0.10)`
module still in *train* mode (it was created outside the model, so the model's
`eval()` did not switch it off). ZINC used dropout 0 and is unaffected.

The MolLipo numbers here are therefore noisy Dev evaluations and their
checkpoint selection used a noisy Dev score. The round was re-executed with the
dropout registered as a model submodule (`osfi_train.run_arm`, see ERRATA E6);
`results/branchA/` holds the reported numbers.

The ZINC arms do **not** reproduce the re-run bitwise: the first six epochs agree
to ~1e-8 and the traces diverge from about epoch 7-10, so a re-run on the same
code is a different GPU/runtime state. The BIND-minus-MEAN gain is 0.2216 here
against 0.2236 in the re-run (0.9 % relative); the per-arm best MAE differs by
1.3 %-5.4 %. The re-run numbers are the reported ones.
