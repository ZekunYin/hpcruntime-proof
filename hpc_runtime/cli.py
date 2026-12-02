"""Unified CLI Entry Point (`python3 -m hpc_runtime.cli`).

Supports both:
  1. `dag-plan` / `dag-run`: Full Agentic DAG orchestration + joint static optimization + 3-level runtime
  2. `run`: Single-binary convenience wrapper (auto-wraps as a 1-node degenerate AgenticDAG)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict

from .dag.ir import AgenticDAG, NodeKind, TaskNode, TaskVariant
from .dag.orchestrator import AgenticWorkflowRuntime


def load_profile(profile_path: str) -> Dict[str, Any]:
    if profile_path and os.path.isfile(profile_path):
        with open(profile_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "platform_id": "generic_linux_omp",
        "display_name": "Generic Linux Multi-Core / MPI Cluster",
        "interconnect": {"node_bw_gbps": 100.0},
    }


def default_build_paths(repo_root: str) -> tuple[str, str]:
    build_rt = os.path.join(repo_root, "build", "hpc_rt")
    return (
        os.path.join(build_rt, "hpc-rt-agent"),
        os.path.join(build_rt, "libhpc_rt.so"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic DAG-Aware Adaptive HPC Runtime CLI")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_plan = sub.add_parser("dag-plan", help="Orchestrate Agentic DAG, run static optimization, and emit Slurm Pilot script")
    p_plan.add_argument("--workflow", required=True, help="Path to AgenticDAG JSON file")
    p_plan.add_argument("--profile", default="", help="Hardware profile JSON")
    p_plan.add_argument("--work-dir", default="build/rt_plan_out", help="Output working directory")
    p_plan.add_argument("--store", default="build/rt_knowledge_store.json", help="KnowledgeStore JSON path")
    p_plan.add_argument("--nodes", type=int, default=2, help="Slurm Pilot allocation node count")
    p_plan.add_argument("--cores-per-node", type=int, default=32, help="Cores per node in Pilot allocation")

    p_run = sub.add_parser("dag-run", help="Execute full Agentic DAG closed-loop workflow")
    p_run.add_argument("--workflow", required=True, help="Path to AgenticDAG JSON file")
    p_run.add_argument("--profile", default="", help="Hardware profile JSON")
    p_run.add_argument("--work-dir", default="build/rt_run_out", help="Execution working directory")
    p_run.add_argument("--store", default="build/rt_knowledge_store.json", help="KnowledgeStore JSON path")
    p_run.add_argument("--mpirun", default=None, help="Explicit mpirun binary path")
    p_run.add_argument("--no-pilot", action="store_true", help="Disable Pilot resource pool orchestration")
    p_run.add_argument("--no-static-opt", action="store_true", help="Disable post-orchestration static optimization")
    p_run.add_argument("--no-dynamic-opt", action="store_true", help="Disable in-flight dynamic optimization")

    p_single = sub.add_parser("run", help="Run a single HPC/MPI command wrapped as a 1-node DAG")
    p_single.add_argument("-np", "--ranks", type=int, default=1, help="MPI rank count")
    p_single.add_argument("--tol", type=float, default=5e-3, help="Error tolerance")
    p_single.add_argument("--profile", default="", help="Hardware profile JSON")
    p_single.add_argument("--work-dir", default="build/rt_single_out", help="Working directory")
    p_single.add_argument("--store", default="build/rt_knowledge_store.json", help="KnowledgeStore JSON path")
    p_single.add_argument("--mpirun", default=None, help="Explicit mpirun binary path")
    p_single.add_argument("cmd", nargs=argparse.REMAINDER, help="Application command and arguments")

    args = parser.parse_args()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    agent_bin, lib_rt_so = default_build_paths(repo_root)
    profile = load_profile(args.profile)

    if args.subcmd == "dag-plan":
        dag = AgenticDAG.from_json_file(args.workflow)
        rt = AgenticWorkflowRuntime(profile, args.work_dir, args.store, agent_bin, lib_rt_so)
        orch_plan = rt.orchestrate_dag(dag, enable_pilot_shm=True)
        static_cfgs = rt.optimize_static_configs(dag, orch_plan, enable_static_opt=True)
        sbatch = rt.launcher.emit_slurm_pilot_sbatch(
            dag.workflow_id, args.nodes, args.cores_per_node, "compute", "01:00:00",
            os.path.abspath(args.workflow),
        )
        print(f"[DAG Orchestrated] Critical Path: {' -> '.join(orch_plan.critical_path_nodes)}")
        for nid, sc in static_cfgs.items():
            print(
                f"  - {nid:22s}: CP={str(sc.is_critical_path):5s} slack={sc.dag_slack_sec:.3f}s "
                f"eps={sc.allocated_eps:.4g} -> variant={sc.selected_variant_id} "
                f"ranks={sc.ranks} decomp={sc.decomp_px_py_pz} threads={sc.omp_threads}"
            )
        print(f"[Slurm Pilot Script] {sbatch}")
        return 0

    if args.subcmd == "dag-run":
        dag = AgenticDAG.from_json_file(args.workflow)
        rt = AgenticWorkflowRuntime(
            profile, args.work_dir, args.store, agent_bin, lib_rt_so, mpirun_bin=args.mpirun
        )
        res = asyncio.run(
            rt.execute_workflow(
                dag,
                enable_pilot_orchestration=not args.no_pilot,
                enable_static_opt=not args.no_static_opt,
                enable_dynamic_opt=not args.no_dynamic_opt,
            )
        )
        print(
            f"[Workflow Done] id={res['workflow_id']} wall={res['total_wall_time_sec']:.3f}s "
            f"completed={len(res['completed_nodes'])} mutations={len(res['l3_mutations'])}"
        )
        return 0

    if args.subcmd == "run":
        cmd_list = [c for c in args.cmd if c != "--"]
        if not cmd_list:
            print("Error: missing application command for `run`.", file=sys.stderr)
            return 1
        dag = AgenticDAG(
            workflow_id="single_app_job",
            name="Single Application Runtime Escort",
            eps_total=args.tol,
            pilot_max_cores=max(4, args.ranks * 2),
            pilot_max_ranks=max(1, args.ranks),
        )
        dag.add_node(
            TaskNode(
                node_id="app_main",
                kind=NodeKind.HPC_SIM,
                title="Primary Scientific Application",
                command=cmd_list,
                variants=[
                    TaskVariant("gear0_default", 0, "Default Precision", rel_error_bound=0.0, speedup_vs_gear0=1.0)
                ],
                min_ranks=args.ranks,
                max_ranks=args.ranks,
                use_mpi=(args.ranks > 1),
                use_runtime_agent=True,
            )
        )
        rt = AgenticWorkflowRuntime(
            profile, args.work_dir, args.store, agent_bin, lib_rt_so, mpirun_bin=args.mpirun
        )
        res = asyncio.run(rt.execute_workflow(dag))
        print(f"[Single Run Done] wall={res['total_wall_time_sec']:.3f}s")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
