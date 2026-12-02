"""Heterogeneous AI, Side-Branch Calibration, Agent Controller, and Post-IO Nodes
for the End-to-End Agentic Seismic Workflow Benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List


def run_ai_surrogate(out_json: str, fault_zones: int) -> None:
    """AI_TASK 节点：快速谱神经算子初筛各候选断层区波场不确定度."""
    t0 = time.perf_counter()
    zones: List[Dict[str, Any]] = []
    for z in range(fault_zones):
        # 模拟矩阵张量前向推理计算
        acc = 0.0
        for k in range(18000):
            acc += math.tanh(0.001 * (k + z * 13))
        uncertainty = 0.28 - 0.09 * z
        zones.append({"zone_id": z, "uncertainty": round(uncertainty, 4), "score": round(acc, 3)})
    elapsed = time.perf_counter() - t0
    stage_out = os.environ.get("HPC_RT_STAGE_OUT", "")
    payload = {
        "node_role": "ai_surrogate_screen",
        "zones": zones,
        "high_uncertainty_zones": [z["zone_id"] for z in zones if z["uncertainty"] > 0.15],
        "rel_error": 0.0,
        "elapsed_sec": round(elapsed, 4),
    }
    if stage_out:
        with open(stage_out, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_side_calibration(out_json: str, tier: int) -> None:
    """非关键路径辅助台站基线标定节点（验证静态优化器对高松弛分支保留高精度 Gear 0）."""
    t0 = time.perf_counter()
    s = 0.0
    iters = 90000 if tier == 0 else 45000
    for i in range(1, iters):
        s += math.sin(i * 1e-4) * math.cos(i * 1e-4)
    rel_err = 0.0 if tier == 0 else 3.2e-3
    payload = {
        "node_role": "side_station_calibration",
        "applied_tier": tier,
        "checksum": round(s, 6),
        "rel_error": rel_err,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_agent_controller(out_json: str, mode: str, logs_dir: str, eps_tol: float) -> None:
    """AGENT_CTRL 智能体控制节点：检查上游模拟精度与不确定度，动态发出 SPAWN 或 RETRY_ESCALATE."""
    # 查找最近一次 coarse_cgfdm 的运行结果
    latest_sim: Dict[str, Any] = {}
    if os.path.isdir(logs_dir):
        cand_files = sorted(
            [fn for fn in os.listdir(logs_dir) if fn.startswith("coarse_cgfdm_") and fn.endswith(".result.json")]
        )
        if cand_files:
            with open(os.path.join(logs_dir, cand_files[-1]), "r", encoding="utf-8") as f:
                latest_sim = json.load(f)

    obs_err = float(latest_sim.get("rel_error", 0.0))

    if obs_err > eps_tol:
        # 发现激进精度档位导致物理误差超限 -> 触发 RETRY_ESCALATE 自动升回安全档免排队重跑！
        mutation = {
            "op": "RETRY_ESCALATE",
            "retry_target_node": "coarse_cgfdm",
            "escalate_to_tier": 1,
            "reason": f"Observed rel_error={obs_err:.4e} > tol={eps_tol:.4e}; escalating precision tier.",
        }
    elif mode == "spawn_refine":
        # 误差合规且存在高梯度断层子区 -> 动态 SPAWN 2 个局部加密子任务并汇入 post_io_archive
        mutation = {
            "op": "SPAWN",
            "spawn_template_id": "fine_patch_sim",
            "spawn_params_list": [
                {"nx": 48, "ny": 48, "nz": 32, "nt": 24},
                {"nx": 48, "ny": 48, "nz": 32, "nt": 24},
            ],
            "spawn_join_target": "post_io_archive",
            "reason": "Surrogate & coarse PGV identified 2 high-gradient fault patches for local refinement.",
        }
    else:
        mutation = {
            "op": "BRANCH",
            "branch_tag": "fast_archive",
            "reason": "Wavefield error and gradient smoothly converged.",
        }

    payload = {
        "node_role": "agent_physics_controller",
        "observed_upstream_error": obs_err,
        "rel_error": 0.0,
        "agent_mutation": mutation,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_post_archive(out_json: str, logs_dir: str, eps_tol: float) -> None:
    """DATA_IO 归档汇总节点：核验所有已完成波场模拟（含动态 SPAWN 子任务）端到端精度合规性."""
    max_sim_err = 0.0
    sim_reports: Dict[str, Any] = {}
    if os.path.isdir(logs_dir):
        # 取每个模拟节点最后一次成功 attempt 的误差（覆盖 RETRY_ESCALATE 修正后的结果）
        grouped: Dict[str, str] = {}
        for fn in sorted(os.listdir(logs_dir)):
            if fn.endswith(".result.json") and ("cgfdm" in fn or "fine_patch" in fn):
                prefix = fn.split("_a")[0]
                grouped[prefix] = os.path.join(logs_dir, fn)
        for k, fpath in grouped.items():
            with open(fpath, "r", encoding="utf-8") as f:
                rep = json.load(f)
            sim_reports[k] = rep
            max_sim_err = max(max_sim_err, float(rep.get("rel_error", 0.0)))

    payload = {
        "node_role": "post_io_archive",
        "verified_simulations": len(sim_reports),
        "end_to_end_max_rel_error": max_sim_err,
        "within_tolerance": bool(max_sim_err <= eps_tol),
        "rel_error": max_sim_err,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True, choices=["ai_screen", "side_calib", "agent_ctrl", "post_archive"])
    p.add_argument("--result-json", required=True)
    p.add_argument("--fault-zones", type=int, default=3)
    p.add_argument("--tier", type=int, default=0)
    p.add_argument("--mode", default="spawn_refine")
    p.add_argument("--logs-dir", default="")
    p.add_argument("--eps-tol", type=float, default=5e-3)
    args = p.parse_args()

    if args.role == "ai_screen":
        run_ai_surrogate(args.result_json, args.fault_zones)
    elif args.role == "side_calib":
        run_side_calibration(args.result_json, args.tier)
    elif args.role == "agent_ctrl":
        run_agent_controller(args.result_json, args.mode, args.logs_dir, args.eps_tol)
    elif args.role == "post_archive":
        run_post_archive(args.result_json, args.logs_dir, args.eps_tol)


if __name__ == "__main__":
    main()
