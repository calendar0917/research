#!/usr/bin/env python3
"""Build the repository-wide experiment index used by docs/evidence.

Read-only: scans Markdown/JSON artefacts, git metadata and file existence.
It never reads labels, never imports model code, never runs training.
"""
from __future__ import annotations
import hashlib, json, os, re, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_overrides import OVERRIDES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "experiments.jsonl"

TRACKS = ["structural-sufficiency", "structure-contribution", "ksvd", "ksdv",
          "structural-query-learning", "reference-delta-learning",
          "tree-statistics-boundary", "gnn-gsn", "gsn-replication",
          "hod-gnn-replication", "wl-subtree-kernel"]

SUPPORT_DIRS = {"archive", "code", "configs", "docs", "notes", "results", "runs",
                "data", "cache", "tests", "src", "studies", "protocols",
                "records", "audit", "analysis", "deliverables", "env", "compat",
                "upstream", "figures", "submission"}

# Review depth is cumulative: implementation > protocol > report > indexed.
DEPTH_RANK = {"INDEXED_ONLY":0, "REPORT_REVIEWED":1, "PROTOCOL_VERIFIED":2,
              "IMPLEMENTATION_VERIFIED":3}
REVIEW = {}
def mark(depth, *paths):
    for p in paths:
        if DEPTH_RANK[depth] >= DEPTH_RANK.get(REVIEW.get(p, "INDEXED_ONLY"), 0):
            REVIEW[p] = depth

mark("IMPLEMENTATION_VERIFIED",
     "tracks/structural-sufficiency/observable_structural_function_interface_8h_v0")
mark("PROTOCOL_VERIFIED",
     "tracks/structural-sufficiency/direct_structural_computation_recurrence_v0",
     "tracks/structural-sufficiency/quadratic_structural_response_pilot_v0",
     "tracks/structural-sufficiency/r2_moment_cross_dataset_pilot_v0",
     "tracks/structural-sufficiency/r2_sentence_replication_v1",
     "tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0",
     "tracks/structural-sufficiency/task_grounded_structure_discovery_v0",
     "tracks/structural-sufficiency/discovered_structure_necessity_audit_v0",
     "tracks/structural-sufficiency/lcrc_pcba_dynamic_v1",
     "tracks/structural-sufficiency/lcrc_pcba_s3_v1",
     "tracks/structural-sufficiency/lcrc_pcba_s3_selective_v1",
     "tracks/structural-sufficiency/lcrc_encoder_boundary_reference_v0",
     "tracks/structural-sufficiency/structural_encoder_bottleneck_v0",
     "tracks/structural-sufficiency/shared_structural_computation_generalization_v0",
     "tracks/structural-sufficiency/structure_preserving_shared_computation_v0",
     "tracks/structural-sufficiency/structural_response_coordinate_screen_v0",
     "tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0",
     "tracks/structural-sufficiency/structural_functional_equivalence_v0",
     "tracks/structural-sufficiency/structural_functional_equivalence_followup_v1",
     "tracks/structural-sufficiency/context_conditioned_structural_computation_v0",
     "tracks/structural-sufficiency/lcrc_pcba_explicit_performance_sprint_v1",
     "tracks/structural-sufficiency/lcrc_pcba_structural_gain_sprint_v1",
     "tracks/structural-sufficiency/lcrc_pcba_no_mp_sprint_v1",
     "tracks/structural-sufficiency/lcrc_pcba_boc_v1",
     "tracks/structural-sufficiency/zinc_dccl_bottleneck_v1",
     "tracks/structural-sufficiency/zinc_performance_search_v1",
     "tracks/structural-sufficiency/lcrc_performance_longrun_v1",
     "tracks/structural-sufficiency/structural_representation_sufficiency_reconstruction_v0",
     "tracks/structural-sufficiency/structural_unit_content_bottleneck_v0",
     "tracks/structural-sufficiency/structural_function_differentiation_v0",
     "tracks/structural-sufficiency/task_response_composition_s0_v1",
     "tracks/structural-sufficiency/word_sentence_port_route_v1",
     "tracks/structural-sufficiency/structural_word_functions_s0_v1",
     "tracks/structural-sufficiency/lcrc_pcba_conditional_s2_v1",
     "tracks/structural-sufficiency/conditional_structure_statistics_pcba_s0_v1",
     "tracks/structural-sufficiency/lcrc_support_joint_function_v0",
     "tracks/structural-sufficiency/lcrc_support_joint_transfer_v1",
     "tracks/structural-sufficiency/rice_chemistry_conditioned_coupling_pilot_v0",
     "tracks/structural-sufficiency/rooted_interaction_cumulant_encoder_pilot_v0",
     "tracks/tree-statistics-boundary",
     "tracks/structural-query-learning/results/sq-pilot-small-v1",
     "tracks/structure-contribution/results/bjoc_performance_mechanism_long_v1",
     "tracks/structure-contribution/results/bjoc_structure_explanation_audit_v1",
     "tracks/structure-contribution/results/bjoc_architecture_breakthrough_v1",
     "tracks/structure-contribution/results/bjoc_junction_sufficiency_audit_v1",
     "tracks/structure-contribution/results/cscl_v0_gpu",
     "tracks/structure-contribution/results/cscl_v1_gpu")

mark("REPORT_REVIEWED",
     "tracks/structural-sufficiency/structural_effect_diagnosis_v0",
     "tracks/structural-sufficiency/structural_state_action_v0",
     "tracks/structural-sufficiency/structural_state_response_learning_v0",
     "tracks/ksvd/results/zinc_cssd_performance_triage_v1",
     "tracks/ksvd/results/zinc_cssd_basis_reuse_v1",
     "tracks/ksvd/results/zinc_cssd_graph_information_sufficiency_v1",
     "tracks/ksvd/results/zinc_local_tuple_dictionary_vs_mlp_seed0_v1",
     "tracks/ksvd/results/zinc_chemistry_dictionary_vs_mlp_seed0_v1")

mark("IMPLEMENTATION_VERIFIED",
     "tracks/structural-sufficiency/direct_structural_computation_recurrence_v0",
     "tracks/structural-sufficiency/quadratic_structural_response_pilot_v0",
     "tracks/structural-sufficiency/r2_sentence_replication_v1",
     "tracks/structural-sufficiency/lcrc_performance_longrun_v1",
     "tracks/structural-sufficiency/zinc_performance_search_v1")

mark("REPORT_REVIEWED",
     "tracks/structural-sufficiency/lcrc_pcba_explicit_performance_sprint_v1",
     "tracks/structural-sufficiency/lcrc_encoder_boundary_reference_v0",
     "tracks/structural-sufficiency/lcrc_pcba_structural_gain_sprint_v1",
     "tracks/structural-sufficiency/lcrc_pcba_no_mp_sprint_v1",
     "tracks/structural-sufficiency/lcrc_pcba_dynamic_v1",
     "tracks/structural-sufficiency/lcrc_pcba_s3_v1",
     "tracks/structural-sufficiency/lcrc_pcba_s3_selective_v1",
     "tracks/structural-sufficiency/lcrc_pcba_boc_v1",
     "tracks/structural-sufficiency/lcrc_pcba_bottleneck_diagnosis_v1",
     "tracks/structural-sufficiency/lcrc_pcba_conditional_s2_v1",
     "tracks/structural-sufficiency/conditional_structure_statistics_pcba_s0_v1",
     "tracks/structural-sufficiency/lcrc_performance_longrun_v1",
     "tracks/structural-sufficiency/lcrc_support_joint_function_v0",
     "tracks/structural-sufficiency/lcrc_support_joint_transfer_v1",
     "tracks/structural-sufficiency/lcrc_pcba_cpc_v1",
     "tracks/structural-sufficiency/lcrc_explanation_fidelity_alignment_v1",
     "tracks/structural-sufficiency/lcrc_explanation_task_relevance_sprint_v1",
     "tracks/structural-sufficiency/lcrc_auto_subgraph_faithfulness_pilot_v1",
     "tracks/structural-sufficiency/lcrc_auto_subgraph_dose_localization_audit_v1",
     "tracks/structural-sufficiency/lcrc_predictive_trace_benchmark_v1",
     "tracks/structural-sufficiency/response_dictionary_task_transfer_s0_v1",
     "tracks/structural-sufficiency/r2_internal_binding_gap_audit_v0",
     "tracks/structural-sufficiency/structural_functional_equivalence_v0",
     "tracks/structural-sufficiency/structural_functional_equivalence_followup_v1",
     "tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0",
     "tracks/structural-sufficiency/structural_function_differentiation_v0",
     "tracks/structural-sufficiency/understandable_structural_knowledge_v0",
     "tracks/structural-sufficiency/structural_knowledge_validity_representation_v1",
     "tracks/structural-sufficiency/structural_knowledge_composition_v0",
     "tracks/structural-sufficiency/structural_representation_sufficiency_reconstruction_v0",
     "tracks/structural-sufficiency/structural_unit_content_bottleneck_v0",
     "tracks/structural-sufficiency/shared_structural_computation_generalization_v0",
     "tracks/structural-sufficiency/structural_role_sharing_route_8h_v0",
     "tracks/structural-sufficiency/structural_word_functions_s0_v1",
     "tracks/structural-sufficiency/word_sentence_port_route_v1",
     "tracks/structural-sufficiency/reuse_driven_structural_program_learning_v0",
     "tracks/structural-sufficiency/observable_structural_functions_8h_v1",
     "tracks/structural-sufficiency/rice_chemistry_conditioned_coupling_pilot_v0",
     "tracks/structural-sufficiency/rooted_interaction_cumulant_encoder_pilot_v0",
     "tracks/structural-sufficiency/zinc_dccl_bottleneck_v1",
     "tracks/structural-sufficiency/zinc_dccl_frozen_transfer_audit_v1",
     "tracks/structural-sufficiency/zinc_performance_search_v1",
     "tracks/structural-sufficiency/zinc_exact_structure_residual_v1",
     "tracks/structural-sufficiency/zinc_explicit_bond_object_v1",
     "tracks/structural-sufficiency/zinc_global_operator_search_v1",
     "tracks/structural-sufficiency/zinc_local_relation_composition_v1",
     "tracks/structural-sufficiency/zinc_native_relation_v1",
     "tracks/structural-sufficiency/zinc_path_binding_sufficiency_audit_v1",
     "tracks/structural-sufficiency/zinc_structural_binding_feasibility_v1",
     "tracks/structural-sufficiency/zinc_bosi_architecture_v0",
     "tracks/structural-sufficiency/zinc_bosi_partner_content_v1",
     "tracks/structural-sufficiency/zinc_induced_pattern_pilot_v1",
     "tracks/structural-sufficiency/zinc_rooted_moment_v1",
     "tracks/structural-sufficiency/zinc_dcc_information_audit_v1",
     "tracks/structural-sufficiency/r2_moment_cross_dataset_pilot_v0",
     "tracks/structural-sufficiency/quadratic_structural_response_pilot_v0",
     "tracks/structural-sufficiency/direct_structural_computation_recurrence_v0",
     "tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0",
     "tracks/structural-sufficiency/task_grounded_structure_discovery_v0",
     "tracks/structural-sufficiency/discovered_structure_necessity_audit_v0",
     "tracks/structural-sufficiency/context_conditioned_structural_computation_v0",
     "tracks/structural-sufficiency/lcrc_pcba_explicit_performance_sprint_v1",
     "tracks/structural-query-learning/results/sq-pilot-small-v1",
     "tracks/tree-statistics-boundary",
     "tracks/structure-contribution/results/bjoc_performance_mechanism_long_v1",
     "tracks/structure-contribution/results/bjoc_structure_explanation_audit_v1",
     "tracks/structure-contribution/results/bjoc_architecture_breakthrough_v1",
     "tracks/structure-contribution/results/bjoc_junction_sufficiency_audit_v1",
     "tracks/structure-contribution/results/cscl_v0_gpu",
     "tracks/structure-contribution/results/cscl_v1_gpu")

# Stable hypothesis IDs. Definitions live in docs/evidence/HYPOTHESES.md.
HYP = {
 "H-001": "更细/更高阶结构分辨率改善样本外预测",
 "H-002": "真实拓扑绑定/对应关系优于边际或词袋控制",
 "H-003": "共享/可复用结构函数改善样本效率或泛化",
 "H-004": "任务驱动的结构发现能识别模型实际使用的结构",
 "H-005": "把发现的重要结构加入显式特征能训练出更强模型",
 "H-006": "加性结构贡献分解能兼顾竞争力与忠实归因",
 "H-007": "上下文条件的结构×环境交互改善预测",
 "H-008": "递归隐状态传播是竞争性预测的必要条件",
 "H-009": "一次性显式结构计算可在匹配容量下匹配递归传播",
 "H-010": "全局注意力/全局混合能提供有效的结构选择",
 "H-011": "低维/低阶结构响应足以完成竞争性预测与解释",
 "H-012": "精确计算分解能给出唯一、局部的结构/化学解释",
 "H-013": "数值精确的加性/账目闭合可以实现",
 "H-014": "精确结构身份/规范化表示具有独立预测价值",
 "H-015": "结构词表覆盖/截断是主要性能瓶颈",
 "H-016": "显式非递归局部统计模型可在部分分子基准上有竞争力",
 "H-017": "标签数量/结构支撑与 DCC-L 在 ZINC 10k 的误差相关，但因果关系未确定",
 "H-018": "Validation 上观察到的结构增益能迁移到 Test",
 "H-019": "全局子结构词袋足以竞争，局部学习聚合增量有限",
 "H-020": "结构解释能实际指导模型改进或发现新机制",
 "H-021": "真实结构语义在参数共享/计算复用中具有可测价值",
 "H-022": "结构替换的环境依赖可以被结构级模型部分预测",
}
MANUAL_HYP = {
 "tracks/structural-sufficiency/observable_structural_function_interface_8h_v0": ["H-002","H-011","H-022"],
 "tracks/structural-sufficiency/direct_structural_computation_recurrence_v0": ["H-002","H-008","H-009","H-018"],
 "tracks/structural-sufficiency/quadratic_structural_response_pilot_v0": ["H-011","H-012","H-013"],
 "tracks/structural-sufficiency/r2_moment_cross_dataset_pilot_v0": ["H-011","H-016"],
 "tracks/structural-sufficiency/r2_sentence_replication_v1": ["H-011","H-016"],
 "tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0": ["H-001","H-008","H-015","H-019"],
 "tracks/structural-sufficiency/task_grounded_structure_discovery_v0": ["H-004","H-005"],
 "tracks/structural-sufficiency/discovered_structure_necessity_audit_v0": ["H-004","H-005"],
 "tracks/structural-sufficiency/lcrc_pcba_dynamic_v1": ["H-008","H-009"],
 "tracks/structural-sufficiency/lcrc_pcba_s3_v1": ["H-001","H-018"],
 "tracks/structural-sufficiency/lcrc_pcba_s3_selective_v1": ["H-001","H-010","H-018"],
 "tracks/structural-sufficiency/lcrc_encoder_boundary_reference_v0": ["H-016","H-019"],
 "tracks/structural-sufficiency/structural_encoder_bottleneck_v0": ["H-001","H-008","H-019"],
 "tracks/structural-sufficiency/shared_structural_computation_generalization_v0": ["H-003","H-015"],
 "tracks/structural-sufficiency/structure_preserving_shared_computation_v0": ["H-003","H-019","H-021"],
 "tracks/structural-sufficiency/structural_effect_diagnosis_v0": ["H-007","H-022"],
 "tracks/structural-sufficiency/structural_state_action_v0": ["H-007","H-022"],
 "tracks/structural-sufficiency/structural_state_response_learning_v0": ["H-007","H-022"],
 "tracks/structural-sufficiency/structural_response_coordinate_screen_v0": ["H-003","H-022"],
 "tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0": ["H-002","H-014"],
 "tracks/structural-sufficiency/structural_functional_equivalence_v0": ["H-003","H-018"],
 "tracks/structural-sufficiency/structural_functional_equivalence_followup_v1": ["H-003"],
 "tracks/structural-sufficiency/context_conditioned_structural_computation_v0": ["H-006","H-007","H-012"],
 "tracks/structural-sufficiency/lcrc_pcba_explicit_performance_sprint_v1": ["H-001","H-005","H-007"],
 "tracks/structural-sufficiency/lcrc_pcba_structural_gain_sprint_v1": ["H-008","H-009"],
 "tracks/structural-sufficiency/lcrc_pcba_no_mp_sprint_v1": ["H-008","H-010"],
 "tracks/structural-sufficiency/lcrc_pcba_boc_v1": ["H-001","H-002","H-018"],
 "tracks/structural-sufficiency/zinc_dccl_bottleneck_v1": ["H-017","H-001"],
 "tracks/structural-sufficiency/zinc_performance_search_v1": ["H-016","H-017"],
 "tracks/structural-sufficiency/lcrc_performance_longrun_v1": ["H-016","H-019"],
 "tracks/structural-sufficiency/lcrc_pcba_conditional_s2_v1": ["H-007"],
 "tracks/structural-sufficiency/conditional_structure_statistics_pcba_s0_v1": ["H-007"],
 "tracks/structural-sufficiency/lcrc_support_joint_function_v0": ["H-003","H-006"],
 "tracks/structural-sufficiency/lcrc_support_joint_transfer_v1": ["H-003","H-018"],
 "tracks/structural-sufficiency/rice_chemistry_conditioned_coupling_pilot_v0": ["H-007"],
 "tracks/structural-sufficiency/rooted_interaction_cumulant_encoder_pilot_v0": ["H-001","H-003","H-016"],
 "tracks/structural-sufficiency/structural_representation_sufficiency_reconstruction_v0": ["H-014","H-015"],
 "tracks/structural-sufficiency/structural_unit_content_bottleneck_v0": ["H-014","H-015"],
 "tracks/structural-sufficiency/structural_function_differentiation_v0": ["H-003","H-016"],
 "tracks/structural-sufficiency/task_response_composition_s0_v1": ["H-006","H-007"],
 "tracks/structural-sufficiency/word_sentence_port_route_v1": ["H-002","H-003","H-014"],
 "tracks/structural-sufficiency/structural_word_functions_s0_v1": ["H-003","H-006"],
 "tracks/structural-sufficiency/structural_role_sharing_route_8h_v0": ["H-003","H-015"],
 "tracks/structural-sufficiency/reuse_driven_structural_program_learning_v0": ["H-003"],
 "tracks/structural-sufficiency/observable_structural_functions_8h_v1": ["H-003"],
 "tracks/structural-sufficiency/zinc_exact_structure_residual_v1": ["H-002","H-014"],
 "tracks/structural-sufficiency/zinc_explicit_bond_object_v1": ["H-002","H-016"],
 "tracks/structural-sufficiency/zinc_global_operator_search_v1": ["H-010","H-018"],
 "tracks/structural-sufficiency/zinc_local_relation_composition_v1": ["H-002","H-008"],
 "tracks/structural-sufficiency/zinc_native_relation_v1": ["H-002"],
 "tracks/structural-sufficiency/zinc_path_binding_sufficiency_audit_v1": ["H-002","H-014"],
 "tracks/structural-sufficiency/zinc_structural_binding_feasibility_v1": ["H-002"],
 "tracks/structural-sufficiency/zinc_bosi_architecture_v0": ["H-002","H-016"],
 "tracks/structural-sufficiency/zinc_bosi_partner_content_v1": ["H-002"],
 "tracks/structural-sufficiency/zinc_induced_pattern_pilot_v1": ["H-001","H-005"],
 "tracks/structural-sufficiency/zinc_rooted_moment_v1": ["H-001"],
 "tracks/structural-sufficiency/zinc_dcc_information_audit_v1": ["H-014","H-015"],
 "tracks/structural-sufficiency/understandable_structural_knowledge_v0": ["H-006","H-012","H-014"],
 "tracks/structural-sufficiency/structural_knowledge_validity_representation_v1": ["H-006","H-012"],
 "tracks/structural-sufficiency/structural_knowledge_composition_v0": ["H-003","H-012"],
 "tracks/structural-sufficiency/lcrc_explanation_fidelity_alignment_v1": ["H-012","H-020"],
 "tracks/structural-sufficiency/lcrc_explanation_task_relevance_sprint_v1": ["H-012","H-020"],
 "tracks/structural-sufficiency/lcrc_auto_subgraph_faithfulness_pilot_v1": ["H-012"],
 "tracks/structural-sufficiency/lcrc_auto_subgraph_dose_localization_audit_v1": ["H-012"],
 "tracks/structural-sufficiency/lcrc_predictive_trace_benchmark_v1": ["H-006","H-012"],
 "tracks/structural-sufficiency/response_dictionary_task_transfer_s0_v1": ["H-003","H-012"],
 "tracks/structural-sufficiency/r2_internal_binding_gap_audit_v0": ["H-002","H-016"],
 "tracks/structural-query-learning/results/sq-pilot-small-v1": ["H-010","H-016"],
 "tracks/tree-statistics-boundary": ["H-001","H-014","H-015","H-016"],
 "tracks/structure-contribution/results/bjoc_performance_mechanism_long_v1": ["H-003","H-016"],
 "tracks/structure-contribution/results/bjoc_structure_explanation_audit_v1": ["H-002","H-012"],
 "tracks/structure-contribution/results/bjoc_architecture_breakthrough_v1": ["H-007","H-010"],
 "tracks/structure-contribution/results/bjoc_junction_sufficiency_audit_v1": ["H-002","H-007"],
 "tracks/structure-contribution/results/cscl_v0_gpu": ["H-006","H-007"],
 "tracks/structure-contribution/results/cscl_v1_gpu": ["H-006"],
}

DATASET_PATTERNS = [
 ("ogbg-mollipo", r"ogbg[_-]?mollipo|MolLipo|Lipophilicity|Lipo\b"),
 ("ogbg-molpcba", r"ogbg[_-]?molpcba|MolPCBA|PCBA"),
 ("ogbg-molesol", r"ogbg[_-]?molesol|MolESOL|ESOL"),
 ("ogbg-molhiv", r"ogbg[_-]?molhiv|MolHIV|HIV\b"),
 ("ZINC", r"\bZINC\b|zinc[-_ ]"),
 ("PCQM4Mv2", r"PCQM4Mv2|PCQM4M|PCQM"),
 ("MUTAG", r"\bMUTAG\b"),
 ("Peptides-func", r"Peptides[-_ ]func"),
 ("Peptides-struct", r"Peptides[-_ ]struct"),
 ("BBBP", r"\bBBBP\b"),
 ("BACE", r"\bBACE\b"),
 ("Tox21", r"\bTox21\b"),
 ("FreeSolv", r"\bFreeSolv\b"),
 ("QM9", r"\bQM9\b"),
 ("IMDB-BINARY", r"IMDB[-_ ]?BINARY|IMDBBINARY"),
 ("IMDB-MULTI", r"IMDB[-_ ]?MULTI"),
 ("COLLAB", r"\bCOLLAB\b"),
 ("NCI1", r"\bNCI1\b"),
 ("PROTEINS", r"\bPROTEINS\b"),
 ("DD", r"\bDD\b"),
 ("REDDIT-BINARY", r"REDDIT[-_ ]?BINARY"),
]
METRIC_RE = re.compile(r"\b(RMSE|MAE|MSE|R2|R²|AUROC|AUPRC|ROC-AUC|AUC|AP|accuracy|Acc|BCE|L1|correlation)\b", re.I)
STATUS_RE = re.compile(r"(final status|final label|final decision|verdict|decision:|status:|结果标签|判定|结论标签|标签：|标签:|一句话结论|bottom line|one-line|one.sentence|answer in one paragraph|直接回答)", re.I)
QUESTION_HEAD_RE = re.compile(r"^#{1,4}\s*(?:[0-9]+[.)]?\s*)?(question|questions|问题|研究问题|科学问题|唯一问题|问：)", re.I)
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")

def sha256(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def read(p):
    try:
        return Path(p).read_text(errors='replace')
    except Exception:
        return ''

def git_dates(path):
    try:
        out = subprocess.run(["git","log","--format=%cs","--",path], cwd=ROOT,
                             capture_output=True, text=True, timeout=30)
        ds = [x.strip() for x in out.stdout.splitlines() if x.strip()]
        if ds:
            return ds[-1], ds[0]
    except Exception:
        pass
    return None, None

def clean(s):
    s = re.sub(r"\*\*|__|`", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def first_paragraph(lines):
    buf=[]
    for l in lines:
        t=l.strip()
        if not t:
            if buf: break
            continue
        if t.startswith("#") or t.startswith("|") or t.startswith("- **") or t.startswith("* **") or t.startswith(">"):
            if buf: break
            continue
        buf.append(t)
        if len(" ".join(buf))>600: break
    return clean(" ".join(buf))[:900]

ANSWER_MARKERS = [
    "一句话结论", "一句话判读", "一句话", "bottom line", "answer in one paragraph",
    "result in one paragraph", "one-line result", "one-sentence answer",
    "直接回答", "结论先行", "结论（先行）", "结论摘要", "一页结论", "首页结论",
    "verdict", "decision:", "final label", "最终判定", "主判定", "总体标签",
]
LABEL_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(final status|final label|final decision|verdict|decision|status|"
    r"结果标签|判定|结论标签|标签|总体标签|主判定|最终判定|outcome)\b", re.I)

def find_answer(lines):
    """Return the first concrete conclusion sentence/paragraph, not metadata."""
    for i,l in enumerate(lines):
        c=clean(l)
        low=c.lower()
        if not c or c.startswith("#") or c.startswith("|"): continue
        hit=any(m in low for m in [x.lower() for x in ANSWER_MARKERS])
        if not hit: continue
        # drop the marker itself if the line is just a heading-like label
        after=re.sub(r"^.*?(?:一句话结论|一句话判读|bottom line\.?|answer in one paragraph\.?|"
                     r"result in one paragraph\.?|one-line result\.?|one-sentence answer\.?|"
                     r"直接回答|结论先行|结论（先行）|结论摘要|一页结论|首页结论|"
                     r"verdict[:：]?|decision[:：]?|final label[:：]?|最终判定[:：]?|主判定[:：]?|"
                     r"总体标签[:：]?)", "", c, flags=re.I).strip(" :：.-")
        if len(after)>=25:
            return after[:900]
        # otherwise collect the next non-empty, non-table paragraph
        buf=[]
        for x in lines[i+1:i+8]:
            t=clean(x)
            if not t or t.startswith("|") or t.startswith("#"): 
                if buf: break
                continue
            buf.append(t)
            if len(" ".join(buf))>500: break
        if buf:
            return " ".join(buf)[:900]
    return ""

def extract(md):
    lines=md.splitlines()
    title=next((clean(l.lstrip('# ').strip()) for l in lines if l.startswith('# ')), "")
    front=[]; started=False
    for l in lines:
        if l.startswith('# '):
            started=True; continue
        if started and l.startswith('## '): break
        if started: front.append(l)
        if len(front)>=80: break
    summary=find_answer(lines) or first_paragraph(front)
    status=[]
    for l in lines[:180]:
        c=clean(l)
        if not c or c.startswith('#') or c.startswith('|'): continue
        if LABEL_RE.match(c) and len(c)<700:
            status.append(c)
    q=""
    for i,l in enumerate(lines):
        if QUESTION_HEAD_RE.match(l.strip()):
            rest=[]
            for x in lines[i+1:i+8]:
                if x.startswith('#') and rest: break
                if x.strip(): rest.append(x)
            q=first_paragraph(rest)
            break
    seen=set(); st=[]
    for x in status:
        if x not in seen:
            seen.add(x); st.append(x)
    return title, summary, q, st[:6]

def detect_datasets(text):
    found=[]
    for name,pat in DATASET_PATTERNS:
        if re.search(pat,text,re.I): found.append(name)
    return found

def detect_test(text):
    """Coarse exposure tag; only explicit statements are promoted to a status."""
    if re.search(r"test_accessed\s*[=:]\s*true|EXPOSED_TEST|DEVELOPMENT_TEST|"
                 r"EXPOSED_PUBLIC_TEST|PUBLIC_TEST|test_policy\s*[:=]\s*always|"
                 r"official test.{0,40}(?:scored|evaluated|read once|one-shot|exposed)", text, re.I):
        return "DEVELOPMENT_TEST"
    if re.search(r"(?:official|public)\s+test.{0,80}(?:never|not|未)(?:\s|\w){0,20}(?:read|load|construct|access|score|touch)|"
                 r"test_accessed\s*[=:]\s*false|test_never_used\s*[=:]\s*true|"
                 r"official test\s*(?:labels?)?\s*(?:were|was|is)?\s*(?:never|not)\s*(?:read|loaded|constructed)|"
                 r"未(?:读取|加载|构造|访问|评分).{0,20}(?:official\s*)?test", text, re.I):
        return "NOT_READ"
    if re.search(r"official test|test split|test set", text, re.I):
        return "TEST_MENTIONED_UNCLEAR"
    return "NOT_MENTIONED"

def detect_params(text):
    vals=[]
    for m in re.finditer(r"([0-9][0-9,]{2,})\s*(?:params|parameters|参数)", text, re.I):
        v=m.group(1).replace(',','')
        if v.isdigit() and int(v)>=1000: vals.append(int(v))
    return sorted(set(vals))[:10]

def detect_seeds(text):
    vals=set()
    for m in re.finditer(r"(?:seed|种子)s?\s*[=:：]?\s*\{?((?:[0-9]+(?:\s*[,/、]\s*[0-9]+)*))", text, re.I):
        for x in re.findall(r"\d+",m.group(1)): vals.add(int(x))
    for m in re.finditer(r"(\d+)\s*(?:个)?\s*(?:random\s+)?seeds?", text, re.I):
        n=int(m.group(1))
        if 0<n<=20: vals.add(f"{n}-seed")
    ints=sorted([x for x in vals if isinstance(x,int)])
    strs=sorted([x for x in vals if isinstance(x,str)])
    return ints[:12] + strs[:4]

def main():
    records=[]
    seen=set()
    for track in TRACKS:
        tp=ROOT/"tracks"/track
        if not tp.is_dir(): continue
        cands=[]
        # track-level round (some tracks keep REPORT.md at the track root)
        if (tp/"REPORT.md").exists() or (tp/"PROTOCOL.md").exists():
            cands.append(tp)
        # top-level rounds
        for d in sorted(tp.iterdir()):
            if not d.is_dir() or d.name in SUPPORT_DIRS: continue
            cands.append(d)
        # results/* rounds
        rp=tp/"results"
        if rp.is_dir():
            for d in sorted(rp.iterdir()):
                if d.is_dir() and d.name not in SUPPORT_DIRS:
                    cands.append(d)
        # canonical ksvd results: all top-level dirs (some have no report)
        if track == "ksvd":
            rp=tp/"results"
            if rp.is_dir():
                for d in sorted(rp.iterdir()):
                    if d.is_dir(): cands.append(d)
        for d in cands:
            # attach nested results/analysis REPORT to parent round
            rep=d/"REPORT.md"
            if not rep.exists() and (d/"results"/"REPORT.md").exists():
                rep=d/"results"/"REPORT.md"
            if not rep.exists() and (d/"analysis"/"REPORT.md").exists():
                rep=d/"analysis"/"REPORT.md"
            prot=d/"PROTOCOL.md"
            dec=d/"DECISION.md"
            # skip obvious non-round support dirs from ksvd result trees
            if track=="ksvd" and not any((d/x).exists() for x in ["REPORT.md","PROTOCOL.md","DECISION.md","decision.json","final_decision.json","summary.json","SUMMARY.json","curves","runs","configs","code"]):
                # cache-only directories: still index, but mark artifact-only
                pass
            rel=str(d.relative_to(ROOT))
            if rel in seen: continue
            seen.add(rel)
            md=read(rep) if rep.exists() else ""
            title,summary,q,status=extract(md) if md else (d.name,"","",[])
            text=md
            # add protocol front matter for question/status if report missing
            if not md and prot.exists():
                text=read(prot)
                title,summary,q,status=extract(text)
            errata=any((d/x).exists() for x in ["ERRATA.md","ERRATUM.md","errata.md"])
            has_runs=(d/"runs").is_dir() or (d/"run_manifest.json").exists() or (d/"results").is_dir()
            first,last=git_dates(rel)
            rec={
              "schema_version":"1.0",
              "experiment_id": (track if rel == f"tracks/{track}" else
                                (d.name if track not in ("ksvd","structure-contribution") else f"{track}/{d.name}")),
              "track": track,
              "path": rel,
              "record_type": "experiment_round" if (rep.exists() or prot.exists() or dec.exists() or
                  (d/"decision.json").exists() or (d/"final_decision.json").exists()) else "artifact_only",
              "title": title or d.name,
              "research_question": q or None,
              "parent_experiment": None,
              "hypothesis_ids": MANUAL_HYP.get(rel,[]),
              "hypothesis_mapping": "manual" if rel in MANUAL_HYP else "not_mapped",
              "mechanism_summary": None,
              "datasets": detect_datasets(text),
              "splits": None,
              "metrics": sorted(set(m.group(1) for m in METRIC_RE.finditer(text)))[:12],
              "seed_count": detect_seeds(text) or None,
              "parameters": detect_params(text) or None,
              "control_type": None,
              "main_observation": summary or None,
              "performance_results": None,
              "positive_evidence": None,
              "negative_evidence": None,
              "limitations": None,
              "stop_decision": status or None,
              "later_corrections": ("ERRATA present" if errata else None),
              "test_exposure": detect_test(text),
              "evidence_sources": [str(Path(rel)/f) for f in ["REPORT.md","PROTOCOL.md","DECISION.md","ERRATA.md","ERRATUM.md","configs"] if (d/f).exists()],
              "has_report": bool(md),
              "has_protocol": prot.exists(),
              "has_decision": dec.exists(),
              "has_errata": errata,
              "has_run_artifacts": has_runs,
              "review_depth": REVIEW.get(rel,"INDEXED_ONLY"),
              "review_note": None,
              "extraction": "automatic_front_matter",
              "first_commit_date": first,
              "last_commit_date": last,
              "report_sha256": sha256(rep) if rep.exists() else None,
            }
            ov = OVERRIDES.get(rel, {})
            if ov:
                for k, v in ov.items():
                    if v is not None:
                        rec[k] = v
                rec["extraction"] = "manual_source_checked"
                if ov.get("review_depth"):
                    rec["review_depth"] = ov["review_depth"]
            records.append(rec)
    # sort by track then path
    records.sort(key=lambda r:(r["track"],r["path"]))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with open(OUT,'w') as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
    print("wrote",len(records),"records to",OUT.relative_to(ROOT))
    c=Counter(r["review_depth"] for r in records)
    print("review depth",dict(c))
    print("tracks",dict(Counter(r["track"] for r in records)))
    print("with report",sum(r["has_report"] for r in records),"no report",sum(not r["has_report"] for r in records))
    print("with protocol",sum(r["has_protocol"] for r in records),"errata",sum(r["has_errata"] for r in records))
    print("test",dict(Counter(r["test_exposure"] for r in records)))
    print("dates",min((r["first_commit_date"] for r in records if r["first_commit_date"]),default=None),max((r["last_commit_date"] for r in records if r["last_commit_date"]),default=None))

if __name__=="__main__":
    main()
