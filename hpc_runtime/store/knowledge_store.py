"""Hierarchical Knowledge Store & Calibrated Performance/Accuracy Predictor.

Stores linked records of (Input Fingerprint -> Effective Static/Dynamic Actions -> Performance & Error)
and provides an explainable base model + historical residual calibration:
    T_hat(x, c, h) = T_base(x, c, h) + g_hist(x, c, h)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TaskExecutionRecord:
    workflow_id: str
    task_id: str
    node_kind: str
    platform_id: str
    workload_sig: str
    variant_id: str
    precision_tier: int
    ranks: int
    px: int
    py: int
    pz: int
    omp_threads: int
    wall_time_sec: float
    predicted_sec: float
    max_metric_val: float
    error_tol: float
    passed_accuracy: bool
    rollbacks_triggered: int
    commits_triggered: int
    gemm_saved_subgemms: int
    halo_compressed_bytes: int


class KnowledgeStore:
    """持久化沉淀单任务与多任务工作流实测记录，支持跨批次配置剪枝与残差校准."""

    def __init__(self, store_path: str) -> None:
        self.store_path = os.path.abspath(store_path)
        os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
        self.records: List[TaskExecutionRecord] = []
        self._load()

    def _load(self) -> None:
        if not os.path.isfile(self.store_path):
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for item in raw.get("task_records", []):
                self.records.append(TaskExecutionRecord(**item))
        except (OSError, json.JSONDecodeError, TypeError):
            self.records = []

    def save(self) -> None:
        payload = {
            "version": 1,
            "num_records": len(self.records),
            "task_records": [asdict(r) for r in self.records],
        }
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def append_record(self, rec: TaskExecutionRecord) -> None:
        self.records.append(rec)
        self.save()

    @staticmethod
    def make_workload_sig(workload: Dict[str, Any]) -> str:
        nx = int(workload.get("nx", 0))
        ny = int(workload.get("ny", 0))
        nz = int(workload.get("nz", 0))
        nt = int(workload.get("nt", 0))
        gemm_n = int(workload.get("gemm_n", 0))
        return f"g{nx}x{ny}x{nz}_nt{nt}_m{gemm_n}"

    def is_variant_blacklisted(self, workload_sig: str, variant_id: str, error_tol: float) -> bool:
        """若同一负载指纹下该精度变体曾在相近或更宽误差阈值下数值验证失败，自动在静态选配期拉黑."""
        for r in reversed(self.records):
            if r.workload_sig == workload_sig and r.variant_id == variant_id:
                if not r.passed_accuracy and r.error_tol >= error_tol * 0.95:
                    return True
        return False

    def predict_task_time_sec(
        self,
        est_base_sec: float,
        workload: Dict[str, Any],
        variant_id: str,
        speedup_vs_gear0: float,
        ranks: int,
        decomp: Tuple[int, int, int],
        omp_threads: int,
        platform_profile: Dict[str, Any],
    ) -> Tuple[float, float]:
        """返回 (预测耗时 T_hat, 不确定度余量 U)."""
        px, py, pz = decomp
        nx = max(1, int(workload.get("nx", 48)))
        ny = max(1, int(workload.get("ny", 48)))
        nz = max(1, int(workload.get("nz", 48)))

        # 1. 可解释基础项 T_base(x, c, h)：并行计算缩放 + 三维子域边界面积通信开销 + 线程带宽饱和惩罚
        total_workers = max(1, ranks * omp_threads)
        parallel_eff = 1.0 / (1.0 + 0.06 * math.log2(max(1, total_workers)))
        comp_sec = (est_base_sec / max(0.1, speedup_vs_gear0)) / (total_workers * parallel_eff)

        # 三维分解截面比（扁平网格切错方向会显著增大 Halo 表面积/体积比）
        sub_x, sub_y, sub_z = nx / max(1, px), ny / max(1, py), nz / max(1, pz)
        comm_faces = (
            ((px - 1) * sub_y * sub_z)
            + ((py - 1) * sub_x * sub_z)
            + ((pz - 1) * sub_x * sub_y)
        )
        vol = float(nx * ny * nz)
        surf_to_vol = comm_faces / max(1.0, vol)
        node_bw = float(platform_profile.get("interconnect", {}).get("node_bw_gbps", 100.0))
        comm_sec = est_base_sec * 0.35 * surf_to_vol * (100.0 / max(10.0, node_bw))

        t_base = max(0.005, comp_sec + comm_sec)

        # 2. 历史残差校准项 g_hist(x, c, h)
        wsig = self.make_workload_sig(workload)
        matched_residuals: List[float] = []
        for r in self.records:
            if (
                r.workload_sig == wsig
                and r.variant_id == variant_id
                and r.ranks == ranks
                and r.omp_threads == omp_threads
                and r.passed_accuracy
            ):
                matched_residuals.append(r.wall_time_sec - r.predicted_sec)

        if matched_residuals:
            g_hist = sum(matched_residuals[-3:]) / len(matched_residuals[-3:])
            uncertainty = 0.03 * t_base
            return max(0.005, t_base + 0.7 * g_hist), uncertainty

        # 冷启动超出历史样本覆盖范围时保留较高不确定度余量
        return t_base, 0.15 * t_base
