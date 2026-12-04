# DECISION — lscd-v0

- Formal commit: `f31180d5` (results), training code `8052d9b5`, protocol `22ea925a`.
- Gate outcome: `STRONG_CLEAN_REPLICATED` + `RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE`
  → protocol **Case B**.
- Completed formal units: `CLEAN-s1`, `RAW-s1`, `CLEAN-V-s1`.
- Skipped by the frozen gate: `LOCAL-s1` (RAW gap −0.0017 / −0.0013 < 0.030),
  `INHERITED-NS-s1` and `RAW-R3-s1` (Stage C requires `RESIDUAL_GAP_REMAINS` from
  a completed LOCAL-s1).
- Readout: CLEAN-V-s1 +0.00685 Final / +0.00627 Last20 vs CLEAN-s1, both at the
  strong coordinates → `MOMENT_READER_WITHIN_MARGIN`.
- Stop: no additional seed, arm, radius, feature group or readout is run from
  this round. H2/H3 remain untested by design.
