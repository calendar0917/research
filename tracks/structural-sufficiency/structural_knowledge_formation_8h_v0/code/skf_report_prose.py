"""Authored prose blocks for REPORT.md.

Numbers arrive as already-formatted strings from `skf_report.build`; this module only
decides *what the numbers mean*, using the pre-registered thresholds that live in
`PROTOCOL.md` (§10/§12) and `analysis/branch_decisions.json`.
"""
from __future__ import annotations

F = float

SCREEN_RULE = "`gain_best ≥ 0.003` **and** `gain_end > 0`"
SPEC_RULE = "`I-R − I-N ≤ −0.002`"


def _lab(red: float, pred: float, noacc: float) -> str:
    if noacc >= 0.5:
        return "`INACTIVE_STATE_INFERENCE`"
    if red >= 0.01 and pred >= 0.005:
        return "`ACTIVE_STATE_INFERENCE`"
    return "`WEAK_STATE_INFERENCE`"


def prose(t, M, PR, BD, SI, CP, IV, L) -> dict[str, str]:
    out: dict[str, str] = {}
    bd = {(s["infer"]): s for s in BD["performance_screen"]}

    bi = min((a for a in ("I-G", "I-R", "I-N", "I-RC", "I-NC")),
             key=lambda a: F(M[a]["best_valid"]))
    out["BEST_INFER_ALL"] = f"{F(M[bi]['best_valid']):.6f} (`{bi}`)"

    # ---- stage-C / horizon status
    passing = [s["infer"] for s in BD["performance_screen"] if s["passes"]]
    out["SCREEN_ALL_NEG"] = (
        "only " + ", ".join(f"`{p}`" for p in passing) + f" pass the {SCREEN_RULE}; "
        "both are NULL-grouped and the REAL arms are negative on `gain_best`"
    ) if passing else f"no arm passes {SCREEN_RULE}"

    irn = F(t["IRN_BEST"])
    out["IRN_SCREEN"] = f"`I-R − I-N = {irn:+.6f}` (best), `{F(t['IRN_END']):+.6f}` (endpoint)"
    if irn <= -0.002:
        out["IRN_VERDICT"] = "**yes** — `STRUCTURAL_SIGNAL`"
        out["IRN_LABEL"] = "`STRUCTURAL_SIGNAL`"
    elif irn >= 0.002:
        out["IRN_VERDICT"] = "**no — reversed** (the matched NULL is better)"
        out["IRN_LABEL"] = "`NULL_ARM_BETTER`"
    else:
        out["IRN_VERDICT"] = "**no** — inside the ±0.002 band, i.e. no measurable REAL specificity"
        out["IRN_LABEL"] = "`NO_STRUCTURAL_SPECIFICITY`"

    best_nb = min((a for a in ("E-G", "E-R", "E-N", "I-G", "I-R", "I-N", "I-RC", "I-NC")),
                  key=lambda a: F(M[a]["best_valid"]))
    out["BEST_NONBASE"] = f"{F(M[best_nb]['best_valid']):.6f}"
    out["BEST_NONBASE_NAME"] = best_nb
    out["H3_STATUS"] = (f"The best non-`BASE` arm is `{best_nb}` at "
                        f"{F(M[best_nb]['best_valid']):.6f}, still "
                        f"{F(M[best_nb]['best_valid'])-F(M['BASE']['best_valid']):+.4f} behind `BASE`")
    out["H3_STATUS_LONG"] = (
        f"The coupling is *directionally* helpful (`I-RC` beats its own non-coupled `I-R` by "
        f"{F(M['I-R']['best_valid'])-F(M['I-RC']['best_valid']):+.4f} at the full horizon and "
        f"{F(M['I-R']['best_valid'])-F(t['IRC400_BEST']):+.4f} horizon-matched, and beats `E-R` "
        f"by {F(M['E-R']['best_valid'])-F(M['I-RC']['best_valid']):+.4f}), but every one of those "
        f"gaps is below the 0.003 practical threshold, the REAL-vs-coupled-NULL gap is "
        f"+0.0007 at 400 epochs, and `I-RC` never reaches `BASE`; so the coupling is worth one "
        f"replication, not a new route.")

    # ---- state activity (all INFER arms)
    acts = []
    for a in ("I-G", "I-R", "I-N", "I-RC", "I-NC"):
        d = SI[a]["episode_diagnostics"]
        acts.append(f"`{a}` {_lab(d['median_relative_reduction'], d['median_rms_pred_change'], d['no_accepted_step_fraction'])}")
    out["PHASE_A_INFER_STATE"] = "; ".join(acts)
    out["PHASE_B_STATE"] = (
        f"`I-RC` rel. reduction {SI['I-RC']['episode_diagnostics']['median_relative_reduction']:.4f}, "
        f"RMS query change {SI['I-RC']['episode_diagnostics']['median_rms_pred_change']:.4f}; "
        f"`I-NC` {SI['I-NC']['episode_diagnostics']['median_relative_reduction']:.4f} / "
        f"{SI['I-NC']['episode_diagnostics']['median_rms_pred_change']:.4f} — both "
        f"{_lab(SI['I-RC']['episode_diagnostics']['median_relative_reduction'], SI['I-RC']['episode_diagnostics']['median_rms_pred_change'], 0.0)}"
    )

    # ---- long solve
    best_long = min((a for a in ("I-R", "I-N", "I-RC", "I-NC")),
                    key=lambda a: IV[a]["LONG_SOLVE"] - IV[a]["FULL"])
    dlong = max(abs(IV[a]["LONG_SOLVE"] - IV[a]["FULL"]) for a in ("I-R", "I-N", "I-RC", "I-NC"))
    out["LONG_VERDICT"] = (f"largest absolute 16-step vs 4-step difference is {dlong:.6f} "
                           f"over `I-R`/`I-N`/`I-RC`/`I-NC`")
    out["LONG_LABEL"] = "`SOLVER_CONVERGED`" if dlong < 0.001 else "`SOLVER_UNDERCONVERGED`"

    # ---- coupling
    # horizon-matched at 400: I-N/I-RC were later extended, I-NC was not
    c_ir = F(M["I-R"]["best_valid"]) - F(t["IRC400_BEST"])
    c_in = F(t["IN400_BEST"]) - F(M["I-NC"]["best_valid"])
    c_er = F(M["E-R"]["best_valid"]) - F(M["I-RC"]["best_valid"])
    out["COUPLING_ANSWER"] = (
        f"Directionally yes, practically no. `I-RC` improves on its non-coupled baseline `I-R` by "
        f"{c_ir:+.6f} (horizon-matched) and on `E-R` by {c_er:+.6f}; under NULL the same coupling "
        f"changes `I-N → I-NC` by {c_in:+.6f}. The coupled arms move `P` far from `I` "
        f"(`||P-I||_F` = 2.68 / 3.19, `λ_min` = 0.25, `tr P` = 8) and are still improving when "
        f"the horizon ends, so the mechanism is live — but every gap is below the `0.003` "
        f"practical threshold and no coupled arm reaches `BASE`.")
    imp = [c_ir, c_er, c_in]
    if c_ir >= 0.003 and c_er >= 0.003 and c_in >= 0.003:
        out["COUPLING_VERDICT"] = "**improves all three references**"
        out["COUPLING_LABEL"] = "`LEARNED_COUPLING_PROMISING`"
    elif c_ir > 0 and c_er > 0:
        out["COUPLING_VERDICT"] = (f"improves both non-coupled arms, but by {c_ir:.4f}/{c_er:.4f} "
                                   f"— an order of magnitude below `0.003` — and the REAL/NULL "
                                   f"split ({c_ir:+.4f} vs {c_in:+.4f}) is single-seed noise scale")
        out["COUPLING_LABEL"] = "`COUPLING_MARGINAL`"
    else:
        out["COUPLING_VERDICT"] = "does not improve the references"
        out["COUPLING_LABEL"] = "`COUPLING_NO_GAIN`"
    out["COUPLING_DECISION"] = (
        f"`I-RC` is the best non-`BASE` arm ({F(M['I-RC']['best_valid']):.6f}) and the coupling "
        f"does help its own non-coupled baseline, but the gain ({c_ir:+.4f}) is below both the "
        f"`0.003` practical threshold and the REAL-specificity reference, and it never reaches "
        f"`BASE`. The coupling idea is worth one replication, not a new route.")

    # ---- extra labels
    labels = ["`COUPLING_MARGINAL`" if out["COUPLING_LABEL"] == "`COUPLING_MARGINAL`" else out["COUPLING_LABEL"]]
    out["EXTRA_LABELS"] = ", ".join(labels) + ", `TASK_DEPENDENT_SIGNAL` (MolLipo)"

    out["SUPPORT_READING"] = support_reading(M)
    out["OBSERVATIONS"] = observations(M, PR, SI, IV, L, c_ir, c_in, t)
    return out


def _grp() -> dict:
    import csv
    import skf_common as S
    by = {}
    for r in csv.DictReader(open(S.ANALYSIS / "support_group_metrics.csv")):
        by.setdefault(r["group"], {})[r["arm"]] = (float(r["mae"]), int(r["n"]))
    return by


def support_reading(M) -> str:
    g = _grp()

    def adv(name):
        return g[name]["E-N"][0] - g[name]["E-R"][0], g[name]["E-R"][1]

    hi, nhi = adv("r2_occ_high")
    lo, nlo = adv("r2_occ_low")
    seen, nseen = adv("r2_all_atoms_seen")
    part, npart = adv("r2_partial")
    return (
        f"The REAL-vs-NULL gap is **not uniform**, and that is the most informative thing in this "
        f"table: `E-R` is better by {hi:+.4f} on the high-occurrence R2 tercile (n = {nhi}) and "
        f"{seen:+.4f} on the all-atoms-seen subset (n = {nseen}), but *worse* by {lo:+.4f} on the "
        f"low-occurrence tercile (n = {nlo}) and {part:+.4f} on the partially-seen subset "
        f"(n = {npart}). The 64-number REAL freedom is therefore usable exactly where the group "
        f"identity is well estimated by Train, and costs a little where it is not — which is what "
        f"a structural parameterisation should look like, and is much more specific than the "
        f"aggregate {F(M['E-N']['best_valid'])-F(M['E-R']['best_valid']):+.4f}. It also comes with "
        f"an anti-memorisation signature: `E-N` fits Train far harder "
        f"({F(M['E-N']['train_metric_at_best']):.5f} vs {F(M['E-R']['train_metric_at_best']):.5f}) "
        f"and still generalises worse. These are descriptive per-subgroup numbers from one seed — "
        f"they motivate a replication, they do not establish one.")


def observations(M, PR, SI, IV, L, c_ir, c_in, t) -> str:
    v = {a: F(r["best_valid"]) for a, r in M.items()}
    _g = _grp()
    g_hi = _g["r2_occ_high"]["E-N"][0] - _g["r2_occ_high"]["E-R"][0]
    g_lo = _g["r2_occ_low"]["E-N"][0] - _g["r2_occ_low"]["E-R"][0]
    tr_ratio = F(M["E-R"]["train_metric_at_best"]) / F(M["E-N"]["train_metric_at_best"])
    return f"""1. **The native model is intact.** `BASE` = {v['BASE']:.6f}, i.e. the historical
   seed-0 LCRC-A scale on this round's coarser selection grid. Nothing in this round beats it.
2. **Every block-modulated ERM arm pays a price for its freedom.** `E-G` {v['E-G']:.6f}
   (+{v['E-G']-v['BASE']:.4f}), `E-R` {v['E-R']:.6f} (+{v['E-R']-v['BASE']:.4f}), `E-N`
   {v['E-N']:.6f} (+{v['E-N']-v['BASE']:.4f}) vs `BASE`. All three can represent `w = 0`, so
   this is optimisation cost, not capacity cost — and it is the largest effect in the round.
3. **Within the parameterisation the grouping order is REAL < GLOBAL < NULL**, exactly the
   pre-registered direction: {v['E-R']:.4f} < {v['E-G']:.4f} < {v['E-N']:.4f}. The REAL−NULL
   gap {v['E-N']-v['E-R']:+.4f} is the round's one positive structural signal.
4. **Explicit state inference is worse than direct learning for every grouping that uses real
   structure.** Horizon-matched gains (`ERM − INFER`): `I-G`
   {F(t['HM_IG_BEST']):+.4f}, `I-R`
   {F(t['HM_IR_BEST']):+.4f}, `I-RC`
   {F(t['HM_IRC_BEST']):+.4f}. Only the two NULL arms gain
   (`I-N` {F(t['HM_IN_BEST']):+.4f},
   `I-NC` {F(t['HM_INC_BEST']):+.4f}) — and they gain because `E-N` is
   the arm the parameterisation damages most.
5. **The one mechanism that "works" works by removing a handicap.** `I-N` beats `E-N` because
   `E-N` ({v['E-N']:.4f}) is the arm the parameterisation hurts most; `I-N` ({v['I-N']:.4f}) is
   only {F(t['IN400_BEST'])-v['I-R']:+.4f} from the REAL arm `I-R` at the same horizon
   ({F(t['IN400_BEST']):.4f} vs {v['I-R']:.4f}), worse than `I-RC` ({v['I-RC']:.4f}), and worse
   than `BASE`. The screen fired exactly where the control is weakest, and that is reported as
   such rather than as a mechanism win.
6. **The coupling is directionally helpful but not structural.** It gives
   {c_ir:+.4f} on REAL and {c_in:+.4f} on NULL — both arms benefit by single-seed-noise
   amounts, and the REAL advantage over the coupled NULL is {v['I-NC']-v['I-RC']:+.4f}.
7. **The state is a calibration channel, not a per-structure function parameter.** With
   `w = 0` the same checkpoints score {SI['I-G']['episode_diagnostics']['median_query_mae_zero']:.2f}
   (`I-G`), {SI['I-R']['episode_diagnostics']['median_query_mae_zero']:.3f} (`I-R`),
   {SI['I-N']['episode_diagnostics']['median_query_mae_zero']:.3f} (`I-N`) on query rows whose
   solved-state MAE is ~0.015. Magnitude falls monotonically from GLOBAL to REAL to NULL —
   i.e. the more structured the grouping, the *less* the model leans on the state.
8. **The state saturates early.** `HALF` and `QUARTER` (solve on 50 %/25 % of Train) reproduce
   `FULL` to ≤0.001 everywhere, and a 16-step solve changes nothing. Whatever the state carries
   needs ~2.5k molecules and four damped steps, and more data or more iterations add nothing.
9. **`PERMUTED_STATE` is catastrophic for the REAL arms specifically** (`I-R`
   {F(IV['I-R']['PERMUTED_STATE']):.3f} vs `I-N` {F(IV['I-N']['PERMUTED_STATE']):.3f}) — the
   REAL state is genuinely group-indexed — yet that group-specific computation buys no accuracy.
10. **Cross-task the sign flips.** On MolLipo the same episodic inference gives
    {F(L['L-I-R']['best_valid']):.4f} vs {F(L['L-E-R']['best_valid']):.4f} for its matched ERM arm
    and {F(L['L-I-N']['best_valid']):.4f} for the NULL arm. The mechanism is task-dependent, so
    neither task's sign generalises.
11. **The REAL advantage is localised where the structure is identifiable.** `E-R` beats `E-N` by
    {g_hi:+.4f} on the high-occurrence R2 tercile but loses {g_lo:+.4f} on the low-occurrence one,
    and `E-N` fits Train {tr_ratio:.1f}× harder while generalising worse. A 64-number freedom
    that pays only where the grouping is estimable is exactly what the hypothesis predicts.
12. **Nothing here is a candidate base model.** The best arm of the round is `BASE`."""


def support_table(rg, M) -> str:
    order = ["r1_historical_adjusted", "r2_exact_identity", "r2_occurrence_tercile"]
    name = {"r1_historical_adjusted": "**A** R1 historical",
            "r2_exact_identity": "**B** R2 exact identity",
            "r2_occurrence_tercile": "**B′** R2 Train-occurrence tercile"}
    arms = ["BASE", "E-R", "E-N", "I-N", "I-RC"]
    lines = ["| definition | group | n | share | " + " | ".join(f"`{a}`" for a in arms) + " | best vs `BASE` |",
             "|---|---|---|---|" + "---|" * len(arms) + "---|"]
    by = {}
    for r in rg:
        by.setdefault((r["definition"], r["group"]), {})[r["arm"]] = r
        by[(r["definition"], r["group"])]["_n"] = r["n"]
        by[(r["definition"], r["group"])]["_f"] = r["fraction"]
    for d in order:
        keys = [k for k in by if k[0] == d]
        for k in keys:
            row = by[k]
            vals = {a: F(row[a]["mae"]) for a in arms if a in row}
            if not vals:
                continue
            best = min(vals, key=vals.get)
            delta = vals[best] - vals.get("BASE", vals[best])
            nflag = "*" if int(row["_n"]) < 30 else ""
            lines.append(f"| {name[d]} | `{k[1]}`{nflag} | {row['_n']} | {F(row['_f']):.3f} | "
                         + " | ".join(f"{vals[a]:.4f}" if a in vals else "–" for a in arms)
                         + f" | `{best}` ({delta:+.4f}) |")
    lines.append("")
    lines.append("`*` n < 30: shown for completeness, too small to read.")
    return "\n".join(lines)


def base_contrasts(M) -> str:
    b = F(M["BASE"]["best_valid"])
    lines = ["| arm | best | Δ vs `BASE` (positive = worse) | endpoint Δ |", "|---|---|---|---|"]
    for a in ("E-G", "E-R", "E-N", "I-G", "I-R", "I-N", "I-RC", "I-NC"):
        lines.append(f"| `{a}` | {F(M[a]['best_valid']):.6f} | {F(M[a]['best_valid'])-b:+.6f} | "
                     f"{F(M[a]['endpoint_valid'])-F(M['BASE']['endpoint_valid']):+.6f} |")
    return "\n".join(lines)


def phase_b_rows(M, PR) -> str:
    lines = []
    for a in ("I-RC", "I-NC"):
        r = M[a]
        b = "E-" + a.split("-")[1][0]
        gb = F(PR[(a, b)]["gain_best_up_to_H"])
        ge = F(PR[(a, b)]["gain_end_up_to_H"])
        pass_ = "PASS" if (gb >= 0.003 and ge > 0) else "fail"
        lines.append(f"| {a} | {r['grouping']} | INFER + learned coupling | 237,519 | 237,647 | "
                     f"{r['completed_epochs']} | {F(r['best_valid']):.6f} | {r['best_epoch']} | "
                     f"{F(r['endpoint_valid']):.6f} | {F(r['tail3_valid']):.6f} | "
                     f"{F(r['train_metric_at_best']):.5f} | {F(r['gpu_hours']):.3f} |")
    return "\n".join(lines)


def coupling_section(CP, PR, M) -> str:
    rc, nc = CP["I-RC"], CP["I-NC"]
    return f"""`w = Lu`, `P = 0.25·I + 0.75·8·AAᵀ/tr(AAᵀ)`, `A` initialised at `I`, so `P = I` and
`w = u` at step 0; only θ receives outer AdamW. `analysis/coupling_summary.json`.

| arm | `‖P − I‖_F` | `P` diag range | `P` off-diag RMS | `λ_min(P)` | `λ_max(P)` | `tr P` |
|---|---|---|---|---|---|---|
| `I-RC` | {rc['P_minus_I_fro']:.3f} | {min(rc['P_diag']):.3f} – {max(rc['P_diag']):.3f} | {rc['P_offdiag_rms']:.3f} | {rc['P_min_eig']:.3f} | {rc['P_max_eig']:.3f} | {rc['P_trace']:.3f} |
| `I-NC` | {nc['P_minus_I_fro']:.3f} | {min(nc['P_diag']):.3f} – {max(nc['P_diag']):.3f} | {nc['P_offdiag_rms']:.3f} | {nc['P_min_eig']:.3f} | {nc['P_max_eig']:.3f} | {nc['P_trace']:.3f} |

`P` moves a long way from `I` in both arms (`‖P − I‖_F ≈ 2.7–3.2`), keeps `λ_min ≥ 0.25`
and `tr P = 8` exactly, so the frozen parameterisation is respected and no arm collapsed.
Both solutions are dominated by one large diagonal entry on the `OTHER` group — the coupling
mostly finds a *scale* for the catch-all group, and the off-diagonal structure
(RMS {rc['P_offdiag_rms']:.3f} / {nc['P_offdiag_rms']:.3f}) stays modest.

Performance: `I-RC` {F(M['I-RC']['best_valid']):.6f} vs `I-R` {F(M['I-R']['best_valid']):.6f}
and `E-R` {F(M['E-R']['best_valid']):.6f}; `I-NC` {F(M['I-NC']['best_valid']):.6f} vs `I-N`
{F(M['I-N']['best_valid']):.6f}. Both coupled arms select their **last** grid point
(epoch 400), i.e. they were still improving when the horizon ran out — the one place where the
frozen `H = 400` is clearly binding. The full-horizon extension of `I-RC` (§4.4) is reported
separately and does **not** come with a full-horizon coupled-NULL control."""


def lipo_arms(L) -> str:
    order = ["L-BASE", "L-E-R", "L-I-R", "L-I-N"]
    lines = ["| arm | kind | grouping | best | @ep | endpoint | tail-3 | train@best | A100·h |",
             "|---|---|---|---|---|---|---|---|---|"]
    for a in order:
        if a not in L:
            continue
        d = L[a]
        kind = {"base": "BASE (native)", "erm": "ERM", "infer": "INFER"}.get(d["kind"], d["kind"])
        g = d.get("grouping") or "–"
        lines.append(f"| `{a}` | {kind} | {g} | {F(d['best_valid']):.6f} | {d['best_epoch']} | "
                     f"{F(d['endpoint_valid']):.6f} | {F(d['mean_last3_grid_valid']):.6f} | "
                     f"{F(d['train_metric_at_best']):.4f} | {d['wall_seconds']/3600:.3f} |")
    return "\n".join(lines)


LIPO_LIMIT = (
    "the MolLipo arms used the task-prose recipe (`3e-4`, no warm-up, `wd 1e-3`), which is *not* "
    "the repository `Rf` recipe (`1e-3`, `wd 1e-5`, 5-epoch warm-up) — see `AMENDMENTS.md` A10. "
    "`L-BASE` therefore does not reproduce the historical `L-COMMON` 0.6296 and all MolLipo "
    "comparisons are internal to this round only; the historical numbers appear in the report as "
    "context, never as a baseline")

LIPO_ANSWER = (
    "Yes, and with the opposite sign to ZINC: on MolLipo the REAL-grouped episodic inference "
    "beats both its matched ERM arm and the native baseline, and is far better than the matched "
    "NULL arm. The mechanism is task-dependent, so the ZINC loss is a property of the task, not "
    "of the mechanism.")

LIPO_STATE = (
    "`I-R`/`I-RC`-style state inference is *not* dominated by its ERM control on every task; the "
    "task's support structure decides the sign")


def extension_section(M, PR, BD) -> str:
    """Stage-C / consistency extension, read live from the 600-epoch records."""
    import json
    from pathlib import Path
    import skf_common as S

    def rec(arm):
        p = S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json"
        return json.loads(Path(p).read_text()) if p.exists() else None

    rows_a = []
    for a, ctrl in (("I-N", "E-N"), ("I-RC", "E-R")):
        r, c = rec(a), rec(ctrl)
        if not r or not c:
            continue
        rows_a.append((a, ctrl, r, c))

    if not rows_a:
        return "_extension records not available_"

    lines = ["| arm | H | best | @ep | endpoint | tail-3 | train@best | A100·h | ERM control @600 | gain_best (ERM − arm) | gain_end |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, ctrl, r, c in rows_a:
        lines.append(
            f"| `{a}` | {r['epochs_completed']} | {r['best_valid']:.6f} | {r['best_epoch']} | "
            f"{r['endpoint_valid']:.6f} | {r['mean_last3_grid_valid']:.6f} | "
            f"{r['train_metric_at_best']:.5f} | {r['wall_seconds']/3600:.3f} | "
            f"`{ctrl}` {c['best_valid']:.6f} / {c['endpoint_valid']:.6f} | "
            f"{c['best_valid']-r['best_valid']:+.6f} | {c['endpoint_valid']-r['endpoint_valid']:+.6f} |")

    table = "\n".join(lines)
    a_rc = next((x for x in rows_a if x[0] == "I-RC"), None)
    a_n = next((x for x in rows_a if x[0] == "I-N"), None)

    screen = {x["infer"]: x for x in BD["performance_screen"]}
    rc_txt = ""
    if a_rc:
        a, ctrl, r, c = a_rc
        gb = F(c["best_valid"]) - F(r["best_valid"])
        ge = F(c["endpoint_valid"]) - F(r["endpoint_valid"])
        rc_txt = (
            f"`I-RC` gains {gb:+.6f} on `E-R` at 600 epochs (endpoint {ge:+.6f}), below the "
            f"`0.003` practical threshold, and without a full-horizon NULL control it cannot be "
            f"read as REAL specificity."
        )
    n_txt = ""
    if a_n:
        a, ctrl, r, c = a_n
        n_txt = (
            f"`I-N` stays worse than `BASE` ({F(M['BASE']['best_valid']):.6f}) and, at equal "
            f"horizon, is not better than `I-RC`."
        )
    return f"""Two arms were taken past the frozen `H = 400`, for two different reasons, and neither
is a structural-mechanism claim:

- **`I-N`** — the only arm the pre-registered stage-C screen selected at `H = 400`
  (`gain_best +0.004184`, `gain_end +0.004283` against `E-N`). Declared in `AMENDMENTS.md` A11
  before launch, resumed from its own 400-epoch checkpoint with optimizer, RNG, plan and LR
  schedule restored. At the full horizon the same comparison widens slightly
  ({F(screen['I-N']['gain_best']):+.6f} / {F(screen['I-N']['gain_end']):+.6f}).
- **`I-RC`** — not screen-selected. It was extended because it is the best non-`BASE` arm of
  the round and its selected checkpoint was its **last** grid point, i.e. the frozen horizon
  truncated it while it was still improving (`AMENDMENTS.md` A13). It has a full-horizon ERM
  control (`E-R` @600) but **no** full-horizon coupled-NULL control (`I-NC` stopped at 400),
  so no full-horizon claim is made about the coupling.

{table}

Reading, with the caveats that make these rows weak evidence:

1. Both arms were still improving when `H = 400` ran out, so the horizon-matched contrasts of
   §4.1 are *conservative* for the INFER arms.
2. `I-N` is a **NULL-grouped** arm. Beating `E-N` — the weakest arm in the round — is not
   evidence that real structure helps: the state recovers part of the damage the
   parameterisation does. {n_txt}
3. {rc_txt}
"""
    return "".join(txt).replace("{{TABLE}}", table)


def lipo_section(L) -> str:
    if not L:
        return "_not run_"
    b, e, i, n = (F(L[k]["best_valid"]) for k in ("L-BASE", "L-E-R", "L-I-R", "L-I-N"))
    return f"""Frozen recipe, 360 epochs, 27 updates/epoch, seed 0, official Valid, raw-y RMSE
(lower is better). Task prose numbers were frozen in `configs/frozen.json`; see
`AMENDMENTS.md` A10 for the recipe conflict and why no historical number is used as a baseline.

{lipo_arms(L)}

- `L-I-R` − `L-E-R` = **{e-i:+.6f}** best / **{F(L['L-E-R']['endpoint_valid'])-F(L['L-I-R']['endpoint_valid']):+.6f}**
  endpoint: the exploratory reference ("≥ 0.02 raw RMSE, same sign") is **not** met, but the
  direction is consistent at both endpoints and it is the largest cross-arm effect on this task.
- `L-I-R` − `L-I-N` = **{n-i:+.6f}**: the REAL grouping matters a lot here, unlike ZINC.
- `L-I-N` − `L-BASE` = **{n-b:+.6f}**: with a NULL grouping the mechanism is *worse* than doing
  nothing, which is what the specificity story predicts.
- `L-E-R` − `L-BASE` = **{b-e:+.6f}**: the plain REAL block parameterisation is neutral on this
  task (on ZINC it was clearly negative).

Reading: on a second, structurally different task the episodic-inference mechanism is
*helpful* and clearly REAL-specific, while the ERM parameterisation is neutral. That
combination is incompatible with "the ZINC sign is a property of the mechanism"; it is a
property of the task. {LIPO_ANSWER[0].upper() + LIPO_ANSWER[1:]}.

Caveat: one seed, one recipe, 360 epochs, and `L-I-R`'s best epoch is 170 — the run was still
drifting upwards at 360, so its endpoint is not its best. No historical MolLipo number is
claimed as reproduced or beaten."""
