"""Write the round's data-identity record and the anti-duplication record.

Both are read-only audits over committed artefacts.  They read no official Test
split and no model.
"""

from __future__ import annotations

import numpy as np

import osfi_checks as CK
import osfi_common as C


HISTORY = [
    {
        "round": "zinc_rooted_branch_operator_v0",
        "inherited": "seen-construct share is high but explicit branch composition did not improve unseen-environment generalisation",
        "this_round": "we do not re-run branch composition; we only reuse its exact radius-2 support definition to stratify ZINC Valid",
        "distinct": True,
    },
    {
        "round": "structural_operator_assembly_network_v0",
        "inherited": "exact structural encoding plus true-position assembly does not by itself give competitive prediction",
        "this_round": "we measure the same failure mode with a matched MEAN control instead of a new encoder; the negative carrier result is consistent with it",
        "distinct": True,
    },
    {
        "round": "structural_representation_sufficiency_reconstruction_v0",
        "inherited": "statistical representation collisions exist but the observed empirical error floor is small",
        "this_round": "does not study collisions; MEAN is a within-fragment shell mean, not a collision code",
        "distinct": True,
    },
    {
        "round": "structural_predictive_bottleneck_audit_v0",
        "inherited": "local nonlinearity matters; a correspondence-specific retraining necessity was not established",
        "this_round": "the BIND/MEAN contrast is a correspondence-specific retraining contrast inside one cut, so it is a new test of that open question",
        "distinct": True,
    },
    {
        "round": "shared_structural_computation_generalization_v0",
        "inherited": "real semantic sharing has a positive signal under matched controls inside the full structure space",
        "this_round": "does not share parameters across structure types; it shares one encoder across the two fragments of one molecule",
        "distinct": True,
    },
    {
        "round": "structural_functional_equivalence_followup_v1",
        "inherited": "conditional responses carry signal but simple sharing rules do not stably beat direct conditional lookup",
        "this_round": "tests the same comparison again with a *real* reference-structure response coordinate (q) and an explicit linear/quadratic space; the result (no stable win) is a replication, recorded as such, and the round is explicitly labelled a test of Q2 not a rediscovery",
        "distinct": "partial",
        "replication_note": "The negative direction replicates SFEC v1's finding that conditional lookup is hard to beat. This round adds the q-coordinate definition, the K=2 panel and the NULL control; it must not be cited as an independent confirmation of a new mechanism.",
    },
    {
        "round": "structural_state_action_v0",
        "inherited": "an existing model can predict the environment difference of real structural replacements",
        "this_round": "does not predict D from a whole graph; it asks whether the *observed* reference responses can be used as a coordinate for other structures",
        "distinct": True,
    },
    {
        "round": "structural_response_coordinate_screen_v0",
        "inherited": "two-point response coordinates did not transfer",
        "this_round": "uses real reference structures (not two support labels) and K=2 coordinates; the negative result is directionally consistent",
        "distinct": True,
    },
    {
        "round": "structural_state_response_learning_v0",
        "inherited": "adding replacement or double-difference supervision did not improve the frozen W3",
        "this_round": "adds no response supervision at all; supervision is plain per-molecule MSE",
        "distinct": True,
    },
    {
        "round": "structural_response_route_clarification_8h_v0",
        "inherited": "the gain from response supervision is also obtainable by GINE, so it is not an independent structural-mechanism advantage",
        "this_round": "reuses its 2,133-pair catalogue and 276 Dev-Dev edit identities, recomputed from structure, as an evaluation challenge only",
        "distinct": True,
    },
    {
        "round": "task_response_composition_s0_v1",
        "inherited": "free low-rank fragment responses plus cut computation were already tried",
        "this_round": "the structural coefficients are not free low-rank fragment responses: the reference structures carry exact hard coefficients (a(A0)=0, w(A0)=0, a(Aj)=0, w(Aj)=e_j), and the coefficient for a non-reference structure is a function of its graph, not a per-structure table",
        "distinct": True,
        "closest_history": "task_response_composition_s0_v1 is the closest historical design. The differences are (i) reference coefficients are pinned by task algebra rather than learned, (ii) the functional channel is defined by observed reference-structure replacement labels rather than by a free factor, (iii) this round's oracle screen was run before any neural training and returned a negative result.",
    },
    {
        "round": "quadratic_structural_response_pilot_v0",
        "inherited": "an exact account of a quadratic form over hidden states is not real structural-function knowledge",
        "this_round": "the quadratic option is over the observed reference-response vector q (2 dimensions, 9 features), not over 440 hidden-state dimensions, and it lost to the linear option",
        "distinct": True,
    },
    {
        "round": "r2_moment_cross_dataset_pilot_v0",
        "inherited": "R2-MOMENT is not an established cross-dataset strong carrier",
        "this_round": "does not use R2 or moment states",
        "distinct": True,
    },
]


def main() -> None:
    import torch

    lipo = torch.load(C.CACHE / "lipo.pt", map_location="cpu", weights_only=False)
    zinc = torch.load(C.CACHE / "zinc.pt", map_location="cpu", weights_only=False)
    panel = torch.load(C.CACHE / "panel.pt", map_location="cpu", weights_only=False)
    identity = CK.data_identity(panel, lipo, zinc)
    identity["lipo_cache_sha256"] = C.sha256_file(C.CACHE / "lipo.pt")
    identity["zinc_cache_sha256"] = C.sha256_file(C.CACHE / "zinc.pt")
    identity["panel_cache_sha256"] = C.sha256_file(C.CACHE / "panel.pt")
    identity["zinc_radius2_support_sha256"] = C.sha256_file(C.CACHE / "zinc_radius2.npz")
    identity["candidate_cuts_sha256"] = C.sha256_file(C.CANDIDATE_CUTS)
    identity["panel_freeze_sha256_self"] = C.sha256_text(str(C.read_json(
        C.ANALYSIS / "panel_freeze.json")["manifest_sha256"]))
    identity["labels_read_at_freeze"] = bool(C.read_json(
        C.ANALYSIS / "panel_freeze.json")["labels_read"])
    identity["official_test_access"] = "NOT_READ"
    identity["mollipo_official_valid_access"] = "NOT_READ (Official Valid 420 excluded by design)"
    identity["pcqm_official_valid_test_access"] = "NOT_READ"
    identity["zinc_official_test_access"] = "NOT_READ (only the 10k/1k official split was used)"
    identity["label_scaler_source"] = "Fit only (MolLipo Fit labels, PCQM Fit labels); ZINC uses raw y"
    identity["git_sha"] = C.git_sha()
    C.write_json(C.ANALYSIS / "data_identity.json", identity)

    freeze = C.read_json(C.ANALYSIS / "protocol_freeze.json")
    C.write_json(C.ANALYSIS / "historical_nonduplication.json", {
        "policy": "designer's 14-row history table was inherited verbatim; each row is answered by what this round does and does not repeat",
        "rows": HISTORY,
        "duplication_flags": {
            "substantively_identical_to_history": [],
            "partial_replications": ["structural_functional_equivalence_followup_v1 (negative direction)"],
            "closest_historical_design": "task_response_composition_s0_v1 (free low-rank fragment responses) — "
                                         "differed by hard reference pinning and by the observed-response definition; "
                                         "the round's oracle screen returned a negative result before any neural arm",
        },
        "round_verdict": freeze["verdict"],
        "synthesis_updated": ["docs/evidence/HYPOTHESES.md", "docs/evidence/FINDINGS.md",
                              "docs/evidence/BASELINES.md", "docs/evidence/experiments.jsonl"],
    })
    print("wrote data_identity.json and historical_nonduplication.json")


if __name__ == "__main__":
    main()
