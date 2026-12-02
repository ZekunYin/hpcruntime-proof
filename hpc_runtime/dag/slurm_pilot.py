"""Slurm Pilot Allocation Generator & In-Pool Task Step Launcher.

Supports two execution backends with a single unified interface:
  1. Cluster Slurm Pilot Mode: generates a single `pilot_job.sbatch` allocation script that uses
     `srun --overlap` to dispatch DAG sub-tasks inside the allocated node pool with zero re-queuing.
  2. Live Node Pool Mode: directly spawns `hpc-rt-agent` + `mpirun` (or standalone process) inside
     the currently allocated multi-core server (e.g., `p2`) with async concurrency & core budgeting.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from .ir import TaskNode
from .static_optimizer import TaskStaticConfig


class SlurmPilotLauncher:
    def __init__(
        self,
        work_dir: str,
        agent_bin: str,
        lib_rt_so: str,
        mpirun_bin: str = "mpirun",
    ) -> None:
        self.work_dir = os.path.abspath(work_dir)
        self.agent_bin = os.path.abspath(agent_bin)
        self.lib_rt_so = os.path.abspath(lib_rt_so)
        self.mpirun_bin = mpirun_bin
        self.logs_dir = os.path.join(self.work_dir, "task_logs")
        os.makedirs(self.logs_dir, exist_ok=True)

    def emit_slurm_pilot_sbatch(
        self,
        workflow_id: str,
        nodes_count: int,
        cores_per_node: int,
        partition: str,
        walltime: str,
        workflow_json_path: str,
    ) -> str:
        """生成超算集群单次申请联合资源池（Pilot-Job）的 Slurm sbatch 脚本."""
        sbatch_path = os.path.join(self.work_dir, f"pilot_{workflow_id}.sbatch")
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=hpc_rt_{workflow_id}",
            f"#SBATCH --nodes={nodes_count}",
            f"#SBATCH --cpus-per-task={cores_per_node}",
            f"#SBATCH --partition={partition}",
            f"#SBATCH --time={walltime}",
            f"#SBATCH --output={self.logs_dir}/pilot_%j.out",
            "",
            "# 联合资源池模式：Slurm 仅做一次物理节点授权，内部由 HPC Runtime Pilot 引擎通过",
            "# srun --overlap / mpirun 免排队秒级并发拉起模拟、AI 推理与 Agent 评估节点",
            "export HPC_RT_PILOT_MODE=SLURM_ALLOC",
            f"python3 -m hpc_runtime.cli dag-run --workflow {workflow_json_path} --work-dir {self.work_dir}",
            "",
        ]
        with open(sbatch_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        os.chmod(sbatch_path, 0o755)
        return sbatch_path

    async def run_task_in_pilot_pool(
        self,
        node: TaskNode,
        cfg: TaskStaticConfig,
        attempt_id: int,
        round_id: int,
        extra_env: Dict[str, str],
        enable_dynamic_agent: bool = True,
    ) -> Dict[str, Any]:
        """在已持有的资源池内异步拉起单个 DAG 节点（可选挂载 L2 hpc-rt-agent 动态护航）."""
        tag = f"{node.node_id}_a{attempt_id}_r{round_id}"
        stdout_path = os.path.join(self.logs_dir, f"{tag}.stdout.log")
        stderr_path = os.path.join(self.logs_dir, f"{tag}.stderr.log")
        trace_path = os.path.join(self.logs_dir, f"{tag}.rt_trace.jsonl")
        result_json_path = os.path.join(self.logs_dir, f"{tag}.result.json")

        env = os.environ.copy()
        env.update(extra_env)
        env["OMP_NUM_THREADS"] = str(cfg.omp_threads)
        # 抑制混合 MPI+OpenMP 下空闲线程忙等自旋，消除多任务同驻节点时的 OS 时间片抢占护航抖动
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        env.setdefault("GOMP_SPINCOUNT", "0")
        env.setdefault("MPIR_CVAR_NEMESIS_POLLS_BEFORE_YIELD", "0")
        env["HPC_RT_TOL"] = str(cfg.allocated_eps if cfg.allocated_eps > 0 else 5e-3)
        env["HPC_RT_RESULT_JSON"] = result_json_path
        env["HPC_RT_ATTEMPT_ID"] = str(attempt_id)
        env["HPC_RT_ROUND_ID"] = str(round_id)

        agent_proc: Optional[asyncio.subprocess.Process] = None
        shm_name = f"/hpc_rt_{os.getpid()}_{tag}"[:60]
        ready_file = os.path.join(self.logs_dir, f"{tag}.agent_ready")

        use_agent = (
            enable_dynamic_agent
            and node.use_runtime_agent
            and cfg.seed_plan_path is not None
            and os.path.isfile(self.agent_bin)
        )

        if use_agent:
            if os.path.exists(ready_file):
                os.remove(ready_file)
            agent_cmd = [
                self.agent_bin,
                "--shm", shm_name,
                "--ranks", str(cfg.ranks),
                "--plan", str(cfg.seed_plan_path),
                "--trace", trace_path,
                "--ready-file", ready_file,
                "--timeout", "90",
            ]
            agent_proc = await asyncio.create_subprocess_exec(
                *agent_cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            for _ in range(100):
                if os.path.exists(ready_file):
                    break
                await asyncio.sleep(0.01)
            env["HPC_RT_SHM_NAME"] = shm_name
        else:
            env.pop("HPC_RT_SHM_NAME", None)

        # 组装命令：替换模板占位符并追加静态优化选定的参数
        resolved_cmd: List[str] = []
        for tok in node.command:
            tok_r = (
                tok.replace("{RESULT_JSON}", result_json_path)
                   .replace("{WORK_DIR}", self.work_dir)
                   .replace("{TASK_ID}", node.node_id)
            )
            resolved_cmd.append(tok_r)
        resolved_cmd.extend(cfg.extra_cli_args)

        if node.use_mpi and cfg.ranks >= 1 and self.mpirun_bin:
            full_cmd = [self.mpirun_bin, "-np", str(cfg.ranks)] + resolved_cmd
        else:
            env["HPC_RT_RANK"] = "0"
            env["HPC_RT_LOCAL_RANK"] = "0"
            env["HPC_RT_WORLD_SIZE"] = "1"
            full_cmd = resolved_cmd

        t0 = time.perf_counter()
        with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
            proc = await asyncio.create_subprocess_exec(
                *full_cmd,
                env=env,
                stdout=out_f,
                stderr=err_f,
            )
            rc = await proc.wait()
        wall_sec = time.perf_counter() - t0

        if agent_proc is not None:
            try:
                await asyncio.wait_for(agent_proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                agent_proc.terminate()
                await agent_proc.wait()

        # 解析任务自身输出摘要与 hpc-rt-agent 追踪事件
        task_report: Dict[str, Any] = {}
        if os.path.isfile(result_json_path):
            try:
                with open(result_json_path, "r", encoding="utf-8") as f:
                    task_report = json.load(f)
            except (OSError, json.JSONDecodeError):
                pass

        rt_events: List[Dict[str, Any]] = []
        if os.path.isfile(trace_path):
            with open(trace_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rt_events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

        commits = sum(1 for e in rt_events if str(e.get("decision", "")).startswith("COMMIT:"))
        rollbacks = sum(1 for e in rt_events if str(e.get("decision", "")).startswith("ROLLBACK_"))
        io_filtered = sum(1 for e in rt_events if e.get("decision") == "FILTERED_IO_STEP_NOISE")
        summary_ev = next((e for e in reversed(rt_events) if e.get("event") == "SUMMARY"), {})

        return {
            "node_id": node.node_id,
            "attempt_id": attempt_id,
            "round_id": round_id,
            "return_code": rc,
            "wall_time_sec": round(wall_sec, 4),
            "stdout_path": stdout_path,
            "stderr_path": stderr_path,
            "trace_path": trace_path if os.path.isfile(trace_path) else None,
            "task_report": task_report,
            "rt_commits": commits,
            "rt_rollbacks": rollbacks,
            "rt_io_filtered": io_filtered,
            "rt_summary": summary_ev,
            "rt_events": rt_events,
        }
