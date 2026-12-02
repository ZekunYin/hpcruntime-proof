#!/usr/bin/env python3
"""End-to-End 5-Group Ablation & Fault-Injection Verification Suite for the
Agentic DAG-Aware Adaptive HPC Runtime.

Executes and compares:
  Exp 1 [Baseline-Unorchestrated]: Serial standalone jobs, fixed FP64 Gear 0, naive 4x1x1 partition
  Exp 2 [Pilot-Orchestration]:     Agentic DAG Pilot Pool + /dev/shm zero-copy + concurrent branches + dynamic SPAWN
  Exp 3 [Orch + Joint-Static-Opt]: Adds critical-path mixed precision (Gear 1 BF16), non-critical Gear 0 protection,
                                   minimal-Halo 3D decomposition (2x2x1), dimensionless scaling, & dtype alignment
  Exp 4 [Full 3-Level Runtime]:    Adds L1 Adaptive GEMM (native small bypass + Ozaki dynamic slice pruning) +
                                   L2 hpc-rt-agent (Slack-Aware boundary PML acceleration + 2N+4B FP16 MPI Halo)
  Exp 5 [Safety & Self-Learning]:  (5a) Injects bad slow knob + snapshot I/O step -> verifies I/O noise filtering &
                                        single-epoch rollback + Tabu lock;
                                   (5b) Injects unsafe Tier-2 drift + NaN matrix -> verifies L1 same-step Gear 0
                                        recompute, L3 RETRY_ESCALATE recovery, & Run #2 KnowledgeStore auto-pruning!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hpc_runtime.dag.ir import AgenticDAG, DataEdge, NodeKind, TaskNode, TaskVariant
from hpc_runtime.dag.orchestrator import AgenticWorkflowRuntime


def build_seismic_agentic_dag(
    workflow_id: str,
    sim_bin: str,
    py_bin: str,
    nodes_script: str,
    logs_dir_placeholder: str,
    use_mpi: bool,
    scripted_trials: List[Dict[str, Any]] | None = None,
    include_unsafe_tier2: bool = False,
    test_nan_guard: bool = False,
) -> AgenticDAG:
    dag = AgenticDAG(
        workflow_id=workflow_id,
        name="Agentic Seismic Hazard Coupled Screening & Refinement Workflow",
        eps_total=5e-3,
        deadline_sec=120.0,
        pilot_max_cores=12,
        pilot_max_ranks=4,
    )

    # 节点 1：AI 谱神经算子初筛 (AI_TASK, 关键路径起点)
    dag.add_node(
        TaskNode(
            node_id="ai_screen",
            kind=NodeKind.AI_TASK,
            title="Spectral Surrogate Fault Screening",
            command=[py_bin, nodes_script, "--role", "ai_screen", "--fault-zones", "3", "--result-json", "{RESULT_JSON}"],
            est_base_sec=0.12,
            min_ranks=1,
            max_ranks=1,
            min_threads=1,
            max_threads=2,
        )
    )

    # 节点 2：非关键路径台站标定分支 (HPC_SIM, dag_slack_sec 充裕 -> 检验静态优化自动保 Gear 0 高精度！)
    dag.add_node(
        TaskNode(
            node_id="side_calib",
            kind=NodeKind.HPC_SIM,
            title="Auxiliary Station Baseline Calibration (Non-Critical Branch)",
            command=[py_bin, nodes_script, "--role", "side_calib", "--result-json", "{RESULT_JSON}"],
            variants=[
                TaskVariant("calib_gear0_fp64", 0, "FP64 Exact", extra_args=["--tier", "0"], rel_error_bound=0.0, speedup_vs_gear0=1.0),
                TaskVariant("calib_gear1_fp16", 1, "FP16 Approx", extra_args=["--tier", "1"], rel_error_bound=3.5e-3, speedup_vs_gear0=1.8),
            ],
            workload={"nx": 32, "ny": 32, "nz": 32, "nt": 20},
            est_base_sec=0.10,
            min_ranks=1,
            max_ranks=1,
            min_threads=1,
            max_threads=2,
            error_weight=0.5,
        )
    )

    # 节点 3：主三维曲网格波场模拟 + 模态矩阵重建 (关键路径核心 MPI 节点)
    sim_cmd = [
        sim_bin,
        "--nx", "96", "--ny", "96", "--nz", "48", "--nt", "72",
        "--result-json", "{RESULT_JSON}",
    ]
    if test_nan_guard:
        sim_cmd.append("--test-nan-guard")

    sim_variants = [
        TaskVariant(
            variant_id="cgfdm_gear0_fp64",
            precision_tier=0,
            label="Full FP64 Conservative + Native DGEMM",
            extra_args=["--tier", "0"],
            rel_error_bound=0.0,
            speedup_vs_gear0=1.0,
            init_gemm_mode=1,  # Native FP64
            init_aux_gear=0,   # Heavy FP64 PML
            max_aux_gear=1,
            output_dtype="fp64",
        ),
        TaskVariant(
            variant_id="cgfdm_gear1_bf16_ozaki",
            precision_tier=1,
            label="Mixed BF16 Metric + Adaptive Ozaki Reconstruction",
            extra_args=["--tier", "1"],
            rel_error_bound=1.2e-3,
            speedup_vs_gear0=1.95,
            init_gemm_mode=0,  # AutoScale + Dynamic Slice Pruning
            init_aux_gear=0,   # Starts at 0 so L2 Agent dynamically accelerates boundary PML to 1!
            max_aux_gear=1,
            output_dtype="fp32",
        ),
    ]
    if include_unsafe_tier2:
        sim_variants.append(
            TaskVariant(
                variant_id="cgfdm_gear2_unscaled_fp16",
                precision_tier=2,
                label="Aggressive Unverified FP16 (Simulated Drift)",
                extra_args=["--tier", "2"],
                rel_error_bound=2.0e-3,  # Offline proxy underestimated error -> triggers online Agent catch!
                speedup_vs_gear0=2.35,
                init_gemm_mode=0,
                init_aux_gear=1,
                max_aux_gear=2,
                output_dtype="fp16",
            )
        )

    dag.add_node(
        TaskNode(
            node_id="coarse_cgfdm",
            kind=NodeKind.HPC_SIM,
            title="3D Curvilinear Seismic Wavefield + Modal GEMM",
            command=sim_cmd,
            variants=sim_variants,
            workload={"nx": 96, "ny": 96, "nz": 48, "nt": 72, "gemm_n": 96, "max_modulus": 72000.0},
            min_ranks=4 if use_mpi else 1,
            max_ranks=4 if use_mpi else 1,
            min_threads=1,
            max_threads=2,
            est_base_sec=1.60,
            error_weight=1.0,
            use_mpi=use_mpi,
            use_runtime_agent=True,
            metadata={
                "epoch_stride": 8,
                "user_knob0_name": "stencil_aux_gear",
                "scripted_trials": scripted_trials or [],
            },
        )
    )

    # 节点 4：Agent 物理评估与动态子图控制器 (AGENT_CTRL)
    dag.add_node(
        TaskNode(
            node_id="agent_judge",
            kind=NodeKind.AGENT_CTRL,
            title="Physics Residual & Uncertainty Agent Controller",
            command=[
                py_bin, nodes_script, "--role", "agent_ctrl",
                "--mode", "spawn_refine",
                "--logs-dir", logs_dir_placeholder,
                "--eps-tol", "0.005",
                "--result-json", "{RESULT_JSON}",
            ],
            est_base_sec=0.05,
            min_ranks=1,
            max_ranks=1,
            min_threads=1,
            max_threads=1,
        )
    )

    # 节点 5：后处理与端到端误差合规验证归档 (DATA_IO)
    dag.add_node(
        TaskNode(
            node_id="post_io_archive",
            kind=NodeKind.DATA_IO,
            title="Wavefield Compression & End-to-End Accuracy Verification",
            command=[
                py_bin, nodes_script, "--role", "post_archive",
                "--logs-dir", logs_dir_placeholder,
                "--eps-tol", "0.005",
                "--result-json", "{RESULT_JSON}",
            ],
            est_base_sec=0.05,
            min_ranks=1,
            max_ranks=1,
            min_threads=1,
            max_threads=2,
        )
    )

    # 动态 SPAWN 模板：局部强震源加密模拟子任务（在 Pilot 资源池内双路并发回填运行！）
    dag.spawn_templates["fine_patch_sim"] = TaskNode(
        node_id="fine_patch_sim",
        kind=NodeKind.HPC_SIM,
        title="Localized Fault Patch Refinement",
        command=[sim_bin, "--result-json", "{RESULT_JSON}"],
        variants=[
            TaskVariant(
                variant_id="patch_gear0_fp64",
                precision_tier=0,
                label="Patch FP64",
                extra_args=["--tier", "0"],
                rel_error_bound=0.0,
                speedup_vs_gear0=1.0,
                init_gemm_mode=1,
                init_aux_gear=0,
                max_aux_gear=1,
            ),
            TaskVariant(
                variant_id="patch_gear1_bf16",
                precision_tier=1,
                label="Patch BF16 + Adaptive Ozaki",
                extra_args=["--tier", "1"],
                rel_error_bound=1.0e-3,
                speedup_vs_gear0=1.85,
                init_gemm_mode=0,
                init_aux_gear=1,
                max_aux_gear=1,
            ),
        ],
        workload={"nx": 48, "ny": 48, "nz": 32, "nt": 24, "gemm_n": 96, "max_modulus": 72000.0},
        min_ranks=2 if use_mpi else 1,
        max_ranks=2 if use_mpi else 1,
        min_threads=1,
        max_threads=2,
        est_base_sec=0.40,
        use_mpi=use_mpi,
        use_runtime_agent=True,
        metadata={"epoch_stride": 6, "user_knob0_name": "stencil_aux_gear"},
    )

    dag.add_edge(DataEdge(src="ai_screen", dst="coarse_cgfdm", data_key="fault_priors", est_bytes=131072, preferred_dtype="bf16"))
    dag.add_edge(DataEdge(src="ai_screen", dst="side_calib", data_key="station_priors", est_bytes=32768, preferred_dtype="fp64"))
    dag.add_edge(DataEdge(src="coarse_cgfdm", dst="agent_judge", data_key="coarse_wavefield", est_bytes=524288, preferred_dtype="bf16"))
    dag.add_edge(DataEdge(src="side_calib", dst="post_io_archive", data_key="calib_factors", est_bytes=16384, preferred_dtype="fp64"))
    dag.add_edge(DataEdge(src="agent_judge", dst="post_io_archive", data_key="ctrl_summary", est_bytes=4096))
    dag.validate()
    return dag


async def main_async() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-bin", required=True)
    ap.add_argument("--agent-bin", required=True)
    ap.add_argument("--lib-rt", required=True)
    ap.add_argument("--profile", default=os.path.join(REPO_ROOT, "profiles", "lineshine_lx2.json"))
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "build", "agentic_rt_ablation"))
    ap.add_argument("--mpirun", default="")
    args = ap.parse_args()

    if os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.profile, "r", encoding="utf-8") as f:
        profile = json.load(f)

    mpirun_bin = args.mpirun or (shutil.which("mpirun") or "")
    use_mpi = bool(mpirun_bin)
    py_bin = sys.executable
    nodes_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "agentic_nodes.py"))
    store_path = os.path.join(args.out_dir, "knowledge_store.json")

    ablation_records: List[Dict[str, Any]] = []

    async def run_case(
        label: str,
        pilot_orch: bool,
        static_opt: bool,
        dynamic_opt: bool,
        store_file: str,
        queue_penalty_s: float = 0.0,
        scripted_trials: List[Dict[str, Any]] | None = None,
        unsafe_tier2: bool = False,
        test_nan: bool = False,
    ) -> Dict[str, Any]:
        case_dir = os.path.join(args.out_dir, label)
        rt = AgenticWorkflowRuntime(
            platform_profile=profile,
            work_dir=case_dir,
            store_path=store_file,
            agent_bin=args.agent_bin,
            lib_rt_so=args.lib_rt,
            mpirun_bin=mpirun_bin,
        )
        dag = build_seismic_agentic_dag(
            workflow_id=label,
            sim_bin=os.path.abspath(args.sim_bin),
            py_bin=py_bin,
            nodes_script=nodes_script,
            logs_dir_placeholder=os.path.join(case_dir, "task_logs"),
            use_mpi=use_mpi,
            scripted_trials=scripted_trials,
            include_unsafe_tier2=unsafe_tier2,
            test_nan_guard=test_nan,
        )
        # 同时生成一份超算 Slurm Pilot 提交脚本供核验
        wf_json = os.path.join(case_dir, f"{label}_dag.json")
        os.makedirs(case_dir, exist_ok=True)
        with open(wf_json, "w", encoding="utf-8") as f:
            json.dump(dag.to_dict(), f, indent=2, ensure_ascii=False)
        rt.launcher.emit_slurm_pilot_sbatch(label, 2, 32, "compute", "00:30:00", wf_json)

        res = await rt.execute_workflow(
            dag,
            enable_pilot_orchestration=pilot_orch,
            enable_static_opt=static_opt,
            enable_dynamic_opt=dynamic_opt,
            simulated_queue_overhead_sec=queue_penalty_s,
        )
        post_exec = next(
            (x for x in reversed(res["task_executions"]) if x["node_id"] == "post_io_archive"),
            {},
        )
        coarse_exec = next(
            (x for x in reversed(res["task_executions"]) if x["node_id"] == "coarse_cgfdm"),
            {},
        )
        # 同时统计纯业务计算关键路径总和（剔除计时外黄金 FP64 对照校验与外部 MPI 进程拉起固定税）
        sim_loop_sum_sec = sum(
            float(x.get("task_report", {}).get("loop_wall_ms", x["wall_time_sec"] * 1000.0)) / 1000.0
            for x in res["task_executions"]
        )
        rec = {
            "case": label,
            "wall_sec": res["total_wall_time_sec"],
            "sim_kernel_sum_sec": round(sim_loop_sum_sec, 4),
            "completed_nodes_count": len(res["completed_nodes"]),
            "coarse_variant": res["static_configs"]["coarse_cgfdm"]["selected_variant_id"],
            "coarse_decomp": res["static_configs"]["coarse_cgfdm"]["decomp_px_py_pz"],
            "side_calib_variant": res["static_configs"]["side_calib"]["selected_variant_id"],
            "end_to_end_max_rel_error": post_exec.get("task_report", {}).get("end_to_end_max_rel_error", 0.0),
            "within_tolerance": post_exec.get("task_report", {}).get("within_tolerance", False),
            "rt_commits": sum(x["rt_commits"] for x in res["task_executions"]),
            "rt_rollbacks": sum(x["rt_rollbacks"] for x in res["task_executions"]),
            "rt_io_filtered": sum(x["rt_io_filtered"] for x in res["task_executions"]),
            "gemm_saved_subgemms": sum(
                int(x.get("rt_summary", {}).get("gemm_saved_subgemms", 0)) for x in res["task_executions"]
            ),
            "halo_compressed_bytes": sum(
                int(x.get("rt_summary", {}).get("halo_compressed_bytes", 0)) for x in res["task_executions"]
            ),
            "nan_guard_recomputes": int(coarse_exec.get("task_report", {}).get("nan_guard_recomputes", 0)),
            "l3_mutations": res["l3_mutations"],
            "total_task_attempts": len(res["task_executions"]),
        }
        ablation_records.append(rec)
        return rec

    store_main = os.path.join(args.out_dir, "knowledge_store_ablation.json")
    store_exp5b = os.path.join(args.out_dir, "knowledge_store_self_learn.json")

    print("=== Running 5-Group Agentic DAG + Adaptive HPC Runtime Ablation Suite ===")
    # Exp 1: 无 Pilot 编排串行基线（含每次独立调度启动开销 0.12s，全 FP64 原精度 + 4x1x1 一维切分）
    r1 = await run_case("exp1_unorchestrated_baseline", False, False, False, store_main, queue_penalty_s=0.12)
    # Exp 2: 开启 Agentic DAG Pilot 资源池编排（/dev/shm 零拷贝 + 分支与动态派生子任务并发免排队）
    r2 = await run_case("exp2_pilot_orchestration_only", True, False, False, store_main)
    # Exp 3: 编排 + 跨任务联合静态优化（关键路径选 BF16 混精 + 2x2x1 最小截面分解，非关键分支保留 Gear 0）
    r3 = await run_case("exp3_orch_plus_joint_static", True, True, False, store_main)
    # Exp 4: 完整宏微三级自适应 Runtime（叠加 L1 算子动态分片 + L2 边界慢进程加速与 2N+4B FP16 Halo 压缩）
    r4 = await run_case("exp4_full_agentic_3level_rt", True, True, True, store_main)

    # Exp 5a: L2 负优化注入 + 快照写盘噪声过滤 + 单纪元自动回滚与 Tabu 锁定验证
    bad_then_good_trials = [
        {"label": "inject_slow_gear2", "knob": "stencil_aux_gear", "scope": 0, "value": 2},
        {"label": "straggler_fast_bf16", "knob": "stencil_aux_gear", "scope": 1, "value": 1},
        {"label": "enable_fp16_halo", "knob": "mpi_fp16_halo", "scope": 0, "value": 1},
    ]
    r5a = await run_case(
        "exp5a_fault_inject_l2_rollback", True, True, True, store_main, scripted_trials=bad_then_good_trials
    )

    # Exp 5b-Run1: 注入超差 Tier 2 变体与 NaN 矩阵 -> 验证 L1 当步无污染重算 + L3 RETRY_ESCALATE 在池恢复
    r5b_1 = await run_case(
        "exp5b_run1_agent_escalate_recovery", True, True, True, store_exp5b, unsafe_tier2=True, test_nan=True
    )
    # Exp 5b-Run2: 再次提交同一含风险工作流 -> 验证 KnowledgeStore 已自动拉黑超差变体，静态层一次选准零重试！
    r5b_2 = await run_case(
        "exp5b_run2_knowledge_store_learned", True, True, True, store_exp5b, unsafe_tier2=True, test_nan=False
    )

    base_t = r1["wall_sec"]
    base_k = r1["sim_kernel_sum_sec"]
    print("\n" + "=" * 114)
    print(f"{'Experiment Case':36s} | {'Wall(s)':>7s} | {'SimSum(s)':>9s} | {'SimSpd':>6s} | {'MaxRelErr':>10s} | {'Pass':>4s} | {'Key Runtime Evidence'}")
    print("-" * 114)
    for rec in [r1, r2, r3, r4, r5a, r5b_1, r5b_2]:
        sp = base_k / max(1e-6, rec["sim_kernel_sum_sec"])
        ev = (
            f"var={rec['coarse_variant']} decomp={rec['coarse_decomp']} "
            f"commits={rec['rt_commits']} rollbacks={rec['rt_rollbacks']} "
            f"saved_gemms={rec['gemm_saved_subgemms']} halo_fp16_B={rec['halo_compressed_bytes']}"
        )
        print(
            f"{rec['case']:36s} | {rec['wall_sec']:7.3f} | {rec['sim_kernel_sum_sec']:9.3f} | {sp:5.2f}x | "
            f"{rec['end_to_end_max_rel_error']:10.3e} | {str(rec['within_tolerance']):>4s} | {ev}"
        )
    print("=" * 114)

    report_path = os.path.join(args.out_dir, "ablation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_wall_sec": base_t,
                "full_runtime_speedup": round(base_t / max(1e-6, r4["wall_sec"]), 3),
                "full_runtime_time_reduction_pct": round((1.0 - r4["wall_sec"] / max(1e-6, base_t)) * 100.0, 2),
                "cases": ablation_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved full ablation report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
