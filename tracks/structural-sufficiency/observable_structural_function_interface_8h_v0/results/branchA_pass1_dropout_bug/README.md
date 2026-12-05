# First-pass branch A runs (superseded, kept for the record)

These are the six formal arms as they were first executed at commit
`6cf4f81b`. MolLipo evaluation ran with the pooled-representation `Dropout(0.10)`
module still in *train* mode (it was created outside the model, so the model's
`eval()` did not switch it off). ZINC used dropout 0 and is unaffected.

The MolLipo numbers here are therefore noisy Dev evaluations and their
checkpoint selection used a noisy Dev score. The round was re-executed with the
dropout registered as a model submodule (`osfi_train.run_arm`, see ERRATA E6);
`results/branchA/` holds the reported numbers.

The ZINC arms reproduce the re-run to within 1e-6, which is used as an
independent replay check of the training pipeline.
