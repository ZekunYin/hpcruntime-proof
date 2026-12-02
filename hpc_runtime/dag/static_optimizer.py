"""Post-Orchestration Cross-Task Joint Static Optimizer.

Runs AFTER Stage 1 DAG Orchestration has determined:
  - Pilot resource pool grouping & per-task core/rank quota
  - Critical-path membership & DAG-level slack `dag_slack_sec`
  - Per-node error budget `eps_i` and cross-task data channels
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from .ir import AgenticDAG, NodeKind, TaskNode, TaskVariant
from ..store.knowledge_store import KnowledgeStore


@dataclass
class TaskStaticConfig:
    node_id: str
    is_critical_path: bool
    dag_slack_sec: float
    allocated_eps: float
    selected_variant_id: str
    precision_tier: int
    output_dtype: str
    scale_factor_cv: float
    scale_factor_cs: float
    ranks: int
    decomp_px_py_pz: Tuple[int, int, int]
    omp_threads: int
    predicted_sec: float
    uncertainty_sec: float
    seed_plan_path: Optional[str] = None
    extra_cli_args: List[str] = field(default_factory=list)


def factorize_3d_minimal_halo(ranks: int, nx: int, ny: int, nz: int) -> Tuple[int, int, int]:
    """求解乘积等于 ranks 且跨进程 Halo 通信表面积最小的三维分解 (PX, PY, PZ)."""
    best: Tuple[int, int, int] = (ranks, 1, 1)
    best_area = float("inf")
    for px in range(1, ranks + 1):
        if ranks % px != 0:
            continue
        rem = ranks // px
        for py in range(1, rem + 1):
            if rem % py != 0:
                continue
            pz = rem // py
            sx, sy, sz = nx / px, ny / py, nz / pz
            comm_area = (px - 1) * sy * sz + (py - 1) * sx * sz + (pz - 1) * sx * sy
            if comm_area < best_area:
                best_area = comm_area
                best = (px, py, pz)
    return best


def compute_dimensionless_scales(workload: Dict[str, Any], target_tier: int) -> Tuple[float, float]:
    """按算例物理量级（如 MPa 拉梅模量 72000 > FP16 上限 65504）自动计算无量纲缩放因子 (Cv, Cs)."""
    max_modulus = float(workload.get("max_modulus", 1.0))
    max_vel = float(workload.get("max_velocity", 1.0))
    if target_tier >= 2 and max_modulus > 30000.0:
        # 缩放到 [1e-1, 1e2] 安全指数甜点区，消除 FP16 上溢风险
        cs = 1.0 / (2.0 ** math.ceil(math.log2(max_modulus / 512.0)))
    else:
        cs = 1.0
    cv = 1.0 if max_vel == 0.0 else (1.0 / max(1e-6, max_vel)) if max_vel < 1e-4 else 1.0
    return round(cv, 8), round(cs, 8)


class JointStaticOptimizer:
    """对已编排 DAG 执行跨任务精度、三维分区、线程份额与上下游格式的联合静态寻优."""

    def __init__(
        self,
        platform_profile: Dict[str, Any],
        knowledge_store: KnowledgeStore,
        seed_out_dir: str,
    ) -> None:
        self.profile = platform_profile
        self.store = knowledge_store
        self.seed_out_dir = os.path.abspath(seed_out_dir)
        os.makedirs(self.seed_out_dir, exist_ok=True)

    def optimize_single_node(
        self,
        dag: AgenticDAG,
        node: TaskNode,
        is_critical_path: bool,
        dag_slack_sec: float,
        allocated_eps: float,
        max_pool_cores: int,
        max_pool_ranks: int,
        enable_static_opt: bool = True,
        force_tier_ceiling: Optional[int] = None,
    ) -> TaskStaticConfig:
        nx = int(node.workload.get("nx", 48))
        ny = int(node.workload.get("ny", 48))
        nz = int(node.workload.get("nz", 48))
        wsig = self.store.make_workload_sig(node.workload)

        if not enable_static_opt:
            # 未开启静态优化基线：默认 Gear 0 原精度、粗糙一维切分 (P, 1, 1)
            base_var = node.variants[0]
            ranks = max(1, min(node.max_ranks, max_pool_ranks)) if node.use_mpi else 1
            decomp = (ranks, 1, 1)
            threads = max(1, min(node.min_threads, max_pool_cores // ranks))
            pred_s, unc_s = self.store.predict_task_time_sec(
                node.est_base_sec, node.workload, base_var.variant_id,
                base_var.speedup_vs_gear0, ranks, decomp, threads, self.profile,
            )
            return self._finalize_config(
                node=node,
                variant=base_var,
                is_critical=is_critical_path,
                dag_slack=dag_slack_sec,
                allocated_eps=allocated_eps,
                ranks=ranks,
                decomp=decomp,
                threads=threads,
                pred_s=pred_s,
                unc_s=unc_s,
                downstream_half_ok=False,
            )

        # 检查下游是否全部为 AI_TASK（若是且容忍半精度，上游可直接输出 BF16/FP16 免二次转换）
        succ_edges = dag.successors(node.node_id)
        downstream_half_ok = bool(succ_edges) and all(
            dag.nodes[e.dst].kind == NodeKind.AI_TASK or e.preferred_dtype in ("fp16", "bf16")
            for e in succ_edges
        )

        # 1. 约束过滤候选精度档位：
        #    - 非关键路径且松弛度充裕 (dag_slack_sec > 0.25s) 的分支不白耗误差预算，锁定 Gear 0 保高精度！
        #    - 关键路径在 allocated_eps 与历史黑名单约束下筛选全部合规变体
        feasible_variants: List[TaskVariant] = []
        for v in node.variants:
            if force_tier_ceiling is not None and v.precision_tier > force_tier_ceiling:
                continue
            if not is_critical_path and dag_slack_sec > 0.25 and v.precision_tier > 0:
                continue
            if v.rel_error_bound > allocated_eps + 1e-12 and v.precision_tier > 0:
                continue
            if v.precision_tier > 0 and self.store.is_variant_blacklisted(wsig, v.variant_id, allocated_eps):
                continue
            feasible_variants.append(v)

        if not feasible_variants:
            feasible_variants = [node.variants[0]]

        # 2. 联合搜索 (精度变体 x MPI 进程数与三维最小截面分解 x OpenMP 线程份额)
        cand_ranks = [1]
        if node.use_mpi:
            cand_ranks = sorted(
                set(
                    r for r in range(node.min_ranks, min(node.max_ranks, max_pool_ranks) + 1)
                    if r == 1 or r % 2 == 0
                )
            )
            if not cand_ranks:
                cand_ranks = [max(1, min(node.min_ranks, max_pool_ranks))]

        best_score = float("inf")
        best_tuple: Optional[Tuple[TaskVariant, int, Tuple[int, int, int], int, float, float]] = None

        for var in feasible_variants:
            for r in cand_ranks:
                decomp = factorize_3d_minimal_halo(r, nx, ny, nz) if r > 1 else (1, 1, 1)
                max_t_for_r = max(1, min(node.max_threads, max_pool_cores // r))
                cand_threads = sorted(set([node.min_threads, max(1, max_t_for_r // 2), max_t_for_r]))
                for th in cand_threads:
                    if th < node.min_threads or r * th > max_pool_cores:
                        continue
                    pred_s, unc_s = self.store.predict_task_time_sec(
                        node.est_base_sec, node.workload, var.variant_id,
                        var.speedup_vs_gear0, r, decomp, th, self.profile,
                    )
                    # 非关键路径倾向更少核心占用以留给并发关键路径任务
                    core_cost_weight = 0.02 if is_critical_path else 0.12
                    score = pred_s + 0.25 * unc_s + core_cost_weight * (r * th * 0.05)
                    if score < best_score:
                        best_score = score
                        best_tuple = (var, r, decomp, th, pred_s, unc_s)

        assert best_tuple is not None
        var, r, decomp, th, pred_s, unc_s = best_tuple
        return self._finalize_config(
            node=node,
            variant=var,
            is_critical=is_critical_path,
            dag_slack=dag_slack_sec,
            allocated_eps=allocated_eps,
            ranks=r,
            decomp=decomp,
            threads=th,
            pred_s=pred_s,
            unc_s=unc_s,
            downstream_half_ok=downstream_half_ok,
        )

    def _finalize_config(
        self,
        node: TaskNode,
        variant: TaskVariant,
        is_critical: bool,
        dag_slack: float,
        allocated_eps: float,
        ranks: int,
        decomp: Tuple[int, int, int],
        threads: int,
        pred_s: float,
        unc_s: float,
        downstream_half_ok: bool,
    ) -> TaskStaticConfig:
        cv, cs = compute_dimensionless_scales(node.workload, variant.precision_tier)
        out_dtype = "bf16" if (downstream_half_ok and allocated_eps >= 1e-3) else variant.output_dtype

        seed_path: Optional[str] = None
        if node.use_runtime_agent:
            seed_path = os.path.join(self.seed_out_dir, f"rt_seed_plan_{node.node_id}.json")
            scripted_trials = node.metadata.get("scripted_trials", [])
            seed_payload = {
                "task_id": node.node_id,
                "platform_id": self.profile.get("platform_id", "generic_linux_omp"),
                "num_ranks": ranks,
                "epoch_stride": int(node.metadata.get("epoch_stride", 8)),
                "error_tol": allocated_eps if allocated_eps > 0 else 5e-3,
                "init_gemm_mode": variant.init_gemm_mode,
                "init_mpi_fp16": int(node.metadata.get("init_mpi_fp16", 0)),
                "init_omp_threads": threads,
                "init_aux_gear": variant.init_aux_gear,
                "user_knob0_name": node.metadata.get("user_knob0_name", "stencil_aux_gear"),
                "max_aux_gear": variant.max_aux_gear,
                "scripted_trials": scripted_trials,
            }
            with open(seed_path, "w", encoding="utf-8") as f:
                json.dump(seed_payload, f, indent=2, ensure_ascii=False)

        extra_args = list(variant.extra_args)
        if node.kind == NodeKind.HPC_SIM:
            extra_args.extend(
                [
                    "--decomp", f"{decomp[0]}x{decomp[1]}x{decomp[2]}",
                    "--scale-cs", f"{cs}",
                    "--out-dtype", out_dtype,
                ]
            )

        return TaskStaticConfig(
            node_id=node.node_id,
            is_critical_path=is_critical,
            dag_slack_sec=round(dag_slack, 4),
            allocated_eps=allocated_eps,
            selected_variant_id=variant.variant_id,
            precision_tier=variant.precision_tier,
            output_dtype=out_dtype,
            scale_factor_cv=cv,
            scale_factor_cs=cs,
            ranks=ranks,
            decomp_px_py_pz=decomp,
            omp_threads=threads,
            predicted_sec=round(pred_s, 4),
            uncertainty_sec=round(unc_s, 4),
            seed_plan_path=seed_path,
            extra_cli_args=extra_args,
        )
