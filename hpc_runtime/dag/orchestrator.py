"""Five-Stage Agentic Workflow Orchestrator & L3 Dynamic Scheduler.

Implements the exact full-lifecycle pipeline:
  Stage 1: Receive AgenticDAG -> Pilot grouping, Critical-Path/Slack analysis, DataPlane binding,
           and Global Error Budget decomposition (`OrchestratedPlan`)
  Stage 2: Cross-Task Joint Static Optimization (`JointStaticOptimizer` -> `TaskStaticConfig`)
  Stage 3: Pilot Pool Submission / Initialization (`SlurmPilotLauncher`)
  Stage 4: Three-Timescale In-Flight Execution (L3 Graph Mutation & Backfill/Backpressure +
           L2 `hpc-rt-agent` + L1 `libhpc_rt.so`)
  Stage 5: Hierarchical Trajectory Archival into `KnowledgeStore`
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, asdict
import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from .data_plane import ChannelKind, WorkflowDataPlane
from .ir import (
    AgentMutationCommand,
    AgenticDAG,
    DataEdge,
    MutationOp,
    NodeKind,
    TaskNode,
)
from .slurm_pilot import SlurmPilotLauncher
from .static_optimizer import JointStaticOptimizer, TaskStaticConfig
from ..store.knowledge_store import KnowledgeStore, TaskExecutionRecord


@dataclass
class OrchestratedNodePlan:
    node_id: str
    pilot_group_id: str
    est_start_sec: float
    est_finish_sec: float
    latest_finish_sec: float
    dag_slack_sec: float
    is_critical_path: bool
    allocated_eps: float


@dataclass
class OrchestratedEdgePlan:
    src: str
    dst: str
    data_key: str
    channel: ChannelKind
    est_transfer_sec: float
    condition_tag: Optional[str] = None


@dataclass
class OrchestratedPlan:
    workflow_id: str
    makespan_est_sec: float
    critical_path_nodes: List[str]
    node_plans: Dict[str, OrchestratedNodePlan]
    edge_plans: List[OrchestratedEdgePlan]


class AgenticWorkflowRuntime:
    """统一承载“编排 -> 联合静态优化 -> Pilot 提交 -> 宏微三级动态调优 -> 知识库回流”."""

    def __init__(
        self,
        platform_profile: Dict[str, Any],
        work_dir: str,
        store_path: str,
        agent_bin: str,
        lib_rt_so: str,
        mpirun_bin: Optional[str] = None,
    ) -> None:
        self.profile = platform_profile
        self.work_dir = os.path.abspath(work_dir)
        os.makedirs(self.work_dir, exist_ok=True)
        self.store = KnowledgeStore(store_path)
        self.static_opt = JointStaticOptimizer(
            platform_profile=platform_profile,
            knowledge_store=self.store,
            seed_out_dir=os.path.join(self.work_dir, "seed_plans"),
        )
        resolved_mpirun = mpirun_bin if mpirun_bin is not None else (shutil.which("mpirun") or "")
        self.launcher = SlurmPilotLauncher(
            work_dir=self.work_dir,
            agent_bin=agent_bin,
            lib_rt_so=lib_rt_so,
            mpirun_bin=resolved_mpirun,
        )

    # =========================================================================
    # 阶段一：DAG 编排与调度规划（关键路径、数据通道与误差预算分配）
    # =========================================================================
    def orchestrate_dag(self, dag: AgenticDAG, enable_pilot_shm: bool = True) -> OrchestratedPlan:
        topo = dag.topological_order()

        # 1. 为每条数据边选定数据通道（Pilot 池内优先走 /dev/shm 零磁盘落盘；未编排基线走普通文件）
        edge_plans: List[OrchestratedEdgePlan] = []
        edge_cost_map: Dict[Tuple[str, str], float] = {}
        for e in dag.edges:
            is_sink = len(dag.successors(e.dst)) == 0 and dag.nodes[e.dst].kind == NodeKind.DATA_IO
            ch = (
                WorkflowDataPlane.select_optimal_channel(
                    e.est_bytes, same_pilot_pool=True, is_persistent=is_sink
                )
                if enable_pilot_shm
                else ChannelKind.PARALLEL_FILE
            )
            t_xfer = WorkflowDataPlane.estimate_transfer_sec(ch, e.est_bytes)
            edge_plans.append(
                OrchestratedEdgePlan(
                    src=e.src,
                    dst=e.dst,
                    data_key=e.data_key,
                    channel=ch,
                    est_transfer_sec=round(t_xfer, 5),
                    condition_tag=e.condition_tag,
                )
            )
            edge_cost_map[(e.src, e.dst)] = t_xfer

        # 2. 前向传递求 EST/EFT，后向传递求 LFT 与任务级松弛度 dag_slack_sec
        est: Dict[str, float] = {nid: 0.0 for nid in topo}
        eft: Dict[str, float] = {}
        for nid in topo:
            preds = dag.predecessors(nid)
            if preds:
                est[nid] = max(
                    eft[p.src] + edge_cost_map.get((p.src, nid), 0.0) for p in preds
                )
            eft[nid] = est[nid] + dag.nodes[nid].est_base_sec

        makespan = max(eft.values()) if eft else 0.0
        lft: Dict[str, float] = {nid: makespan for nid in topo}
        for nid in reversed(topo):
            succs = dag.successors(nid)
            if succs:
                lft[nid] = min(
                    lft[s.dst] - dag.nodes[s.dst].est_base_sec - edge_cost_map.get((nid, s.dst), 0.0)
                    for s in succs
                )

        slack: Dict[str, float] = {nid: max(0.0, lft[nid] - eft[nid]) for nid in topo}
        cp_nodes = [nid for nid in topo if slack[nid] <= 1e-4]

        # 3. 拆分端到端全局误差预算 eps_total：
        #    仅给关键路径上的可降精数值节点分配误差预算；非关键分支且松弛充裕节点置 0 保高精度
        cp_tunable = [
            nid for nid in cp_nodes
            if dag.nodes[nid].kind == NodeKind.HPC_SIM and len(dag.nodes[nid].variants) > 1
        ]
        total_weight = sum(dag.nodes[nid].error_weight for nid in cp_tunable) or 1.0

        node_plans: Dict[str, OrchestratedNodePlan] = {}
        for nid in topo:
            is_cp = nid in cp_nodes
            if nid in cp_tunable:
                eps_i = dag.eps_total * (dag.nodes[nid].error_weight / total_weight)
            elif dag.nodes[nid].kind == NodeKind.HPC_SIM and slack[nid] <= 0.20:
                eps_i = dag.eps_total * 0.5
            else:
                eps_i = 0.0

            node_plans[nid] = OrchestratedNodePlan(
                node_id=nid,
                pilot_group_id="pilot_pool_0" if enable_pilot_shm else f"standalone_job_{nid}",
                est_start_sec=round(est[nid], 4),
                est_finish_sec=round(eft[nid], 4),
                latest_finish_sec=round(lft[nid], 4),
                dag_slack_sec=round(slack[nid], 4),
                is_critical_path=is_cp,
                allocated_eps=round(eps_i, 6),
            )

        return OrchestratedPlan(
            workflow_id=dag.workflow_id,
            makespan_est_sec=round(makespan, 4),
            critical_path_nodes=cp_nodes,
            node_plans=node_plans,
            edge_plans=edge_plans,
        )

    # =========================================================================
    # 阶段二：编排后跨任务联合静态优化
    # =========================================================================
    def optimize_static_configs(
        self,
        dag: AgenticDAG,
        orch_plan: OrchestratedPlan,
        enable_static_opt: bool = True,
    ) -> Dict[str, TaskStaticConfig]:
        configs: Dict[str, TaskStaticConfig] = {}
        for nid, nplan in orch_plan.node_plans.items():
            node = dag.nodes[nid]
            configs[nid] = self.static_opt.optimize_single_node(
                dag=dag,
                node=node,
                is_critical_path=nplan.is_critical_path,
                dag_slack_sec=nplan.dag_slack_sec,
                allocated_eps=nplan.allocated_eps,
                max_pool_cores=dag.pilot_max_cores,
                max_pool_ranks=dag.pilot_max_ranks,
                enable_static_opt=enable_static_opt,
            )
        return configs

    # =========================================================================
    # 阶段三 ~ 五：Pilot 资源池并发执行 + L3/L2/L1 三级动态优化 + 知识库归档
    # =========================================================================
    async def execute_workflow(
        self,
        dag_input: AgenticDAG,
        enable_pilot_orchestration: bool = True,
        enable_static_opt: bool = True,
        enable_dynamic_opt: bool = True,
        simulated_queue_overhead_sec: float = 0.0,
    ) -> Dict[str, Any]:
        dag = copy.deepcopy(dag_input)
        t_workflow_start = time.perf_counter()

        # 阶段 1 & 2：先编排，再做跨任务联合静态优化
        orch_plan = self.orchestrate_dag(dag, enable_pilot_shm=enable_pilot_orchestration)
        static_configs = self.optimize_static_configs(
            dag, orch_plan, enable_static_opt=enable_static_opt
        )

        data_plane = WorkflowDataPlane(dag.workflow_id, self.work_dir)
        edge_channel_map: Dict[Tuple[str, str], ChannelKind] = {
            (ep.src, ep.dst): ep.channel for ep in orch_plan.edge_plans
        }

        # L3 运行时状态跟踪
        completed_nodes: Set[str] = set()
        skipped_nodes: Set[str] = set()
        running_tasks: Dict[str, asyncio.Task[Dict[str, Any]]] = {}
        attempt_counts: Dict[str, int] = {nid: 0 for nid in dag.nodes}
        round_counts: Dict[str, int] = {nid: 0 for nid in dag.nodes}
        active_branch_tags: Dict[str, Optional[str]] = {}
        cores_in_use = 0
        max_pool_cores = dag.pilot_max_cores if enable_pilot_orchestration else 1

        execution_history: List[Dict[str, Any]] = []
        l3_mutation_log: List[Dict[str, Any]] = []

        def node_needed_cores(nid: str) -> int:
            cfg = static_configs[nid]
            return max(1, cfg.ranks * cfg.omp_threads)

        def is_node_ready(nid: str) -> bool:
            if nid in completed_nodes or nid in skipped_nodes or nid in running_tasks:
                return False
            preds = dag.predecessors(nid)
            if not preds:
                return True
            active_preds = 0
            for e in preds:
                if e.src in skipped_nodes:
                    continue
                if e.src not in completed_nodes:
                    return False
                if e.condition_tag is not None:
                    chosen = active_branch_tags.get(e.src)
                    if chosen != e.condition_tag:
                        continue
                active_preds += 1
            if preds and active_preds == 0:
                skipped_nodes.add(nid)
                return False
            return True

        try:
            while len(completed_nodes) + len(skipped_nodes) < len(dag.nodes):
                # 找出所有依赖已就绪节点；按“关键路径优先 + 松弛度最小回填（Backfill）”排序
                ready_list: List[str] = []
                progressed_skip = True
                while progressed_skip:
                    progressed_skip = False
                    for nid in list(dag.nodes.keys()):
                        before_skip = len(skipped_nodes)
                        if is_node_ready(nid):
                            ready_list.append(nid)
                        elif len(skipped_nodes) > before_skip:
                            progressed_skip = True

                ready_list.sort(
                    key=lambda nid: (
                        0 if static_configs[nid].is_critical_path else 1,
                        static_configs[nid].dag_slack_sec,
                    )
                )

                # L3 数据面反压感知：若未消费数据包积压，优先调度下游消费者并临时扩容其线程份额
                crowded = data_plane.check_backpressure()

                dispatched_any = False
                for nid in ready_list:
                    node = dag.nodes[nid]
                    cfg = static_configs[nid]

                    if enable_dynamic_opt and crowded and node.kind in (NodeKind.AI_TASK, NodeKind.DATA_IO):
                        boosted = min(node.max_threads, cfg.omp_threads * 2)
                        if boosted > cfg.omp_threads:
                            l3_mutation_log.append(
                                {
                                    "event": "BACKPRESSURE_BOOST",
                                    "node_id": nid,
                                    "old_threads": cfg.omp_threads,
                                    "new_threads": boosted,
                                }
                            )
                            cfg.omp_threads = boosted

                    need_c = node_needed_cores(nid) if enable_pilot_orchestration else 1
                    if cores_in_use == 0 or (cores_in_use + need_c <= max_pool_cores):
                        if not enable_pilot_orchestration and simulated_queue_overhead_sec > 0.0:
                            await asyncio.sleep(simulated_queue_overhead_sec)

                        attempt_counts[nid] = attempt_counts.get(nid, 0) + 1
                        cores_in_use += need_c

                        # 组装上下游数据平面路径环境变量
                        task_env: Dict[str, str] = {}
                        for pred_e in dag.predecessors(nid):
                            if pred_e.src in completed_nodes:
                                pkt = data_plane.consume_artifact(pred_e.src, pred_e.data_key)
                                if pkt is not None:
                                    env_k = f"HPC_RT_IN_{pred_e.src.upper()}_{pred_e.data_key.upper()}"
                                    task_env[env_k] = pkt.uri
                                    task_env["HPC_RT_LAST_INPUT_URI"] = pkt.uri

                        out_ch = ChannelKind.SHM_BUFFER if enable_pilot_orchestration else ChannelKind.PARALLEL_FILE
                        for succ_e in dag.successors(nid):
                            out_ch = edge_channel_map.get((nid, succ_e.dst), out_ch)
                        stage_out = data_plane.stage_path_for_task(nid, "state", out_ch)
                        task_env["HPC_RT_STAGE_OUT"] = stage_out

                        coro = self.launcher.run_task_in_pilot_pool(
                            node=node,
                            cfg=cfg,
                            attempt_id=attempt_counts[nid],
                            round_id=round_counts.get(nid, 0),
                            extra_env=task_env,
                            enable_dynamic_agent=enable_dynamic_opt,
                        )
                        running_tasks[nid] = asyncio.create_task(coro)
                        dispatched_any = True
                        if not enable_pilot_orchestration:
                            # 无 Pilot 编排模式：串行单作业逐个排队执行
                            break

                if not running_tasks:
                    if not dispatched_any:
                        break
                    continue

                done_futures, _ = await asyncio.wait(
                    running_tasks.values(), return_when=asyncio.FIRST_COMPLETED
                )

                for fut in done_futures:
                    finished_nid = next(k for k, v in running_tasks.items() if v is fut)
                    del running_tasks[finished_nid]
                    res = fut.result()
                    execution_history.append(res)

                    done_node = dag.nodes[finished_nid]
                    done_cfg = static_configs[finished_nid]
                    freed_c = node_needed_cores(finished_nid) if enable_pilot_orchestration else 1
                    cores_in_use = max(0, cores_in_use - freed_c)

                    # 发布输出载荷至数据平面
                    stage_out_file = data_plane.stage_path_for_task(
                        finished_nid,
                        "state",
                        ChannelKind.SHM_BUFFER if enable_pilot_orchestration else ChannelKind.PARALLEL_FILE,
                    )
                    payload_src = (
                        stage_out_file
                        if os.path.isfile(stage_out_file)
                        else json.dumps(res.get("task_report", {}))
                    )
                    data_plane.publish_artifact(
                        producer_task=finished_nid,
                        attempt_id=res["attempt_id"],
                        round_id=res["round_id"],
                        data_key="state",
                        channel=ChannelKind.SHM_BUFFER if enable_pilot_orchestration else ChannelKind.PARALLEL_FILE,
                        dtype=done_cfg.output_dtype,
                        file_or_payload=payload_src,
                    )

                    # 归档单任务执行记录至历史知识库（支撑后续模型校准与坏变体自动剪枝）
                    rep = res.get("task_report", {})
                    obs_err = float(rep.get("rel_error", 0.0))
                    tol_check = done_cfg.allocated_eps if done_cfg.allocated_eps > 0 else dag.eps_total
                    passed_acc = (res["return_code"] == 0) and (obs_err <= tol_check + 1e-12)
                    rt_sum = res.get("rt_summary", {})

                    self.store.append_record(
                        TaskExecutionRecord(
                            workflow_id=dag.workflow_id,
                            task_id=finished_nid,
                            node_kind=done_node.kind.value,
                            platform_id=self.profile.get("platform_id", "generic_linux_omp"),
                            workload_sig=self.store.make_workload_sig(done_node.workload),
                            variant_id=done_cfg.selected_variant_id,
                            precision_tier=done_cfg.precision_tier,
                            ranks=done_cfg.ranks,
                            px=done_cfg.decomp_px_py_pz[0],
                            py=done_cfg.decomp_px_py_pz[1],
                            pz=done_cfg.decomp_px_py_pz[2],
                            omp_threads=done_cfg.omp_threads,
                            wall_time_sec=res["wall_time_sec"],
                            predicted_sec=done_cfg.predicted_sec,
                            max_metric_val=obs_err,
                            error_tol=tol_check,
                            passed_accuracy=passed_acc,
                            rollbacks_triggered=res["rt_rollbacks"],
                            commits_triggered=res["rt_commits"],
                            gemm_saved_subgemms=int(rt_sum.get("gemm_saved_subgemms", 0)),
                            halo_compressed_bytes=int(rt_sum.get("halo_compressed_bytes", 0)),
                        )
                    )

                    # =========================================================
                    # L3 宏观动态环：解析并兑现 AGENT_CTRL 返回的动态图变异指令！
                    # =========================================================
                    mut_dict = rep.get("agent_mutation")
                    if done_node.kind == NodeKind.AGENT_CTRL and isinstance(mut_dict, dict):
                        mut = AgentMutationCommand.from_dict(mut_dict)
                        l3_mutation_log.append(
                            {"agent_node": finished_nid, "mutation": asdict(mut)}
                        )

                        if mut.op == MutationOp.BRANCH:
                            active_branch_tags[finished_nid] = mut.branch_tag
                            completed_nodes.add(finished_nid)

                        elif mut.op == MutationOp.RETRY_ESCALATE and mut.retry_target_node in dag.nodes:
                            tgt = mut.retry_target_node
                            if attempt_counts.get(tgt, 0) < 2:
                                # 降级恢复：将该节点静态配置升回保守高精度档位 (Gear <= escalate_to_tier) 免排队重跑！
                                completed_nodes.discard(tgt)
                                completed_nodes.discard(finished_nid)
                                nplan = orch_plan.node_plans[tgt]
                                static_configs[tgt] = self.static_opt.optimize_single_node(
                                    dag=dag,
                                    node=dag.nodes[tgt],
                                    is_critical_path=True,
                                    dag_slack_sec=0.0,
                                    allocated_eps=nplan.allocated_eps,
                                    max_pool_cores=dag.pilot_max_cores,
                                    max_pool_ranks=dag.pilot_max_ranks,
                                    enable_static_opt=enable_static_opt,
                                    force_tier_ceiling=mut.escalate_to_tier,
                                )
                                continue
                            completed_nodes.add(finished_nid)

                        elif (
                            mut.op == MutationOp.SPAWN
                            and mut.spawn_template_id in dag.spawn_templates
                            and mut.spawn_params_list
                        ):
                            tmpl = dag.spawn_templates[mut.spawn_template_id]
                            for idx, sp_params in enumerate(mut.spawn_params_list):
                                child_id = f"{mut.spawn_template_id}_dyn_{idx}"
                                if child_id in dag.nodes:
                                    continue
                                child_node = copy.deepcopy(tmpl)
                                child_node.node_id = child_id
                                child_node.title = f"{tmpl.title} [Dynamic #{idx}]"
                                for pk, pv in sp_params.items():
                                    child_node.workload[pk] = pv
                                    child_node.command.extend([f"--{pk.replace('_', '-')}", str(pv)])
                                dag.add_node(child_node)
                                dag.add_edge(DataEdge(src=finished_nid, dst=child_id, data_key="spawn_seed"))
                                if mut.spawn_join_target and mut.spawn_join_target in dag.nodes:
                                    dag.add_edge(
                                        DataEdge(src=child_id, dst=mut.spawn_join_target, data_key="spawn_out")
                                    )
                                attempt_counts[child_id] = 0
                                round_counts[child_id] = 0
                                # 即时增量静态选配（Pilot 资源池内零排队直接派发！）
                                static_configs[child_id] = self.static_opt.optimize_single_node(
                                    dag=dag,
                                    node=child_node,
                                    is_critical_path=True,
                                    dag_slack_sec=0.0,
                                    allocated_eps=dag.eps_total * 0.6,
                                    max_pool_cores=dag.pilot_max_cores,
                                    max_pool_ranks=dag.pilot_max_ranks,
                                    enable_static_opt=enable_static_opt,
                                )
                            completed_nodes.add(finished_nid)

                        elif mut.op == MutationOp.STOP:
                            completed_nodes.add(finished_nid)
                            for rem_id in dag.nodes:
                                if rem_id not in completed_nodes:
                                    skipped_nodes.add(rem_id)
                        else:
                            completed_nodes.add(finished_nid)
                    else:
                        completed_nodes.add(finished_nid)

            total_wall_sec = time.perf_counter() - t_workflow_start
            dp_summary = data_plane.summary()
        finally:
            data_plane.cleanup_shm()

        summary = {
            "workflow_id": dag.workflow_id,
            "modes": {
                "pilot_orchestration": enable_pilot_orchestration,
                "joint_static_opt": enable_static_opt,
                "three_level_dynamic_opt": enable_dynamic_opt,
            },
            "total_wall_time_sec": round(total_wall_sec, 4),
            "orchestrated_plan": asdict(orch_plan),
            "static_configs": {k: asdict(v) for k, v in static_configs.items()},
            "completed_nodes": sorted(completed_nodes),
            "skipped_nodes": sorted(skipped_nodes),
            "l3_mutations": l3_mutation_log,
            "data_plane": dp_summary,
            "task_executions": execution_history,
        }
        out_summary_path = os.path.join(self.work_dir, f"workflow_summary_{dag.workflow_id}.json")
        with open(out_summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary
