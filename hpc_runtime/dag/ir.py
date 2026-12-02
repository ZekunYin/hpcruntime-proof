"""Agentic DAG Intermediate Representation (IR) and Graph Mutation Primitives."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
import json
from typing import Any, Dict, List, Optional, Set


class NodeKind(str, Enum):
    HPC_SIM = "HPC_SIM"        # MPI / OpenMP / 异构加速数值模拟与矩阵求解任务
    AI_TASK = "AI_TASK"        # 代理模型初筛、超分推理或神经预条件任务
    DATA_IO = "DATA_IO"        # 前后处理、网格转换与任务3.1压缩归档任务
    AGENT_CTRL = "AGENT_CTRL"  # 本地可执行智能体评估与动态控制流决策节点


class MutationOp(str, Enum):
    CONTINUE = "CONTINUE"              # 正常放行下游边
    BRANCH = "BRANCH"                  # 按条件标签激活指定分支并裁剪其余分支
    SPAWN = "SPAWN"                    # 按模板动态扇出 K 个新子任务节点进入资源池
    LOOP_CONTINUE = "LOOP_CONTINUE"    # 物理-AI 多轮耦合继续下一轮（受 max_rounds 约束）
    RETRY_ESCALATE = "RETRY_ESCALATE"  # 数值超限自动升回高精度保守档位重跑
    STOP = "STOP"                      # 满足收敛判据提前终止后续非必要阶段


@dataclass
class TaskVariant:
    """来自任务 3.2 离线验证的多档混合精度可执行变体描述."""

    variant_id: str
    precision_tier: int          # 0=高精度基准档(Gear 0), 1=均衡混精档(Gear 1), 2=激进高吞吐档(Gear 2)
    label: str
    extra_args: List[str] = field(default_factory=list)
    rel_error_bound: float = 0.0
    speedup_vs_gear0: float = 1.0
    mem_gb_est: float = 0.2
    init_gemm_mode: int = 0      # 0=AutoScale, 1=NativeFP64, 2=FastMed, 3=ExactHigh
    init_aux_gear: int = 0
    max_aux_gear: int = 2
    output_dtype: str = "fp64"


@dataclass
class TaskNode:
    node_id: str
    kind: NodeKind
    title: str
    command: List[str]
    variants: List[TaskVariant] = field(default_factory=list)
    workload: Dict[str, Any] = field(default_factory=dict)
    min_ranks: int = 1
    max_ranks: int = 4
    min_threads: int = 1
    max_threads: int = 4
    est_base_sec: float = 1.0
    error_weight: float = 1.0
    use_mpi: bool = False
    use_runtime_agent: bool = False
    max_rounds: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_variant(self, variant_id: str) -> TaskVariant:
        for v in self.variants:
            if v.variant_id == variant_id:
                return v
        return self.variants[0]


@dataclass
class DataEdge:
    src: str
    dst: str
    data_key: str = "state"
    est_bytes: int = 65536
    preferred_dtype: str = "fp32"
    condition_tag: Optional[str] = None  # 若非空，需上游 AGENT_CTRL 返回匹配 BRANCH 标签才激活


@dataclass
class AgentMutationCommand:
    """AGENT_CTRL 节点运行结束后写出的结构化控制指令."""

    op: MutationOp = MutationOp.CONTINUE
    branch_tag: Optional[str] = None
    spawn_template_id: Optional[str] = None
    spawn_params_list: List[Dict[str, Any]] = field(default_factory=list)
    spawn_join_target: Optional[str] = None
    retry_target_node: Optional[str] = None
    escalate_to_tier: int = 0
    reason: str = ""

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AgentMutationCommand":
        return AgentMutationCommand(
            op=MutationOp(d.get("op", "CONTINUE")),
            branch_tag=d.get("branch_tag"),
            spawn_template_id=d.get("spawn_template_id"),
            spawn_params_list=list(d.get("spawn_params_list", [])),
            spawn_join_target=d.get("spawn_join_target"),
            retry_target_node=d.get("retry_target_node"),
            escalate_to_tier=int(d.get("escalate_to_tier", 0)),
            reason=str(d.get("reason", "")),
        )


@dataclass
class AgenticDAG:
    workflow_id: str
    name: str
    eps_total: float = 5e-3
    deadline_sec: float = 300.0
    pilot_max_cores: int = 8
    pilot_max_ranks: int = 4
    nodes: Dict[str, TaskNode] = field(default_factory=dict)
    edges: List[DataEdge] = field(default_factory=list)
    spawn_templates: Dict[str, TaskNode] = field(default_factory=dict)

    def add_node(self, node: TaskNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"Duplicate node_id in AgenticDAG: {node.node_id}")
        if not node.variants:
            node.variants.append(
                TaskVariant(
                    variant_id="gear0_default",
                    precision_tier=0,
                    label="Default Conservative (Gear 0)",
                    rel_error_bound=0.0,
                    speedup_vs_gear0=1.0,
                )
            )
        self.nodes[node.node_id] = node

    def add_edge(self, edge: DataEdge) -> None:
        self.edges.append(edge)

    def predecessors(self, node_id: str) -> List[DataEdge]:
        return [e for e in self.edges if e.dst == node_id]

    def successors(self, node_id: str) -> List[DataEdge]:
        return [e for e in self.edges if e.src == node_id]

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("AgenticDAG must contain at least one node.")
        for e in self.edges:
            if e.src not in self.nodes:
                raise ValueError(f"Edge source '{e.src}' does not exist in DAG.")
            if e.dst not in self.nodes:
                raise ValueError(f"Edge target '{e.dst}' does not exist in DAG.")

        # 静态 DAG 无环校验（Kahn 拓扑排序）
        in_deg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        for e in self.edges:
            in_deg[e.dst] += 1
        ready = [nid for nid, d in in_deg.items() if d == 0]
        visited = 0
        while ready:
            cur = ready.pop(0)
            visited += 1
            for e in self.successors(cur):
                in_deg[e.dst] -= 1
                if in_deg[e.dst] == 0:
                    ready.append(e.dst)
        if visited != len(self.nodes):
            raise ValueError("Static cycle detected in AgenticDAG; use LOOP_CONTINUE for bounded iteration.")

    def topological_order(self) -> List[str]:
        self.validate()
        in_deg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        for e in self.edges:
            in_deg[e.dst] += 1
        ready = sorted([nid for nid, d in in_deg.items() if d == 0])
        order: List[str] = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for e in self.successors(cur):
                in_deg[e.dst] -= 1
                if in_deg[e.dst] == 0:
                    ready.append(e.dst)
                    ready.sort()
        return order

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def _parse_node(raw: Dict[str, Any]) -> TaskNode:
        variants = [TaskVariant(**v) for v in raw.get("variants", [])]
        return TaskNode(
            node_id=raw["node_id"],
            kind=NodeKind(raw["kind"]),
            title=raw.get("title", raw["node_id"]),
            command=list(raw["command"]),
            variants=variants,
            workload=dict(raw.get("workload", {})),
            min_ranks=int(raw.get("min_ranks", 1)),
            max_ranks=int(raw.get("max_ranks", 4)),
            min_threads=int(raw.get("min_threads", 1)),
            max_threads=int(raw.get("max_threads", 4)),
            est_base_sec=float(raw.get("est_base_sec", 1.0)),
            error_weight=float(raw.get("error_weight", 1.0)),
            use_mpi=bool(raw.get("use_mpi", False)),
            use_runtime_agent=bool(raw.get("use_runtime_agent", False)),
            max_rounds=int(raw.get("max_rounds", 1)),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def from_json_file(cls, path: str) -> "AgenticDAG":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        dag = cls(
            workflow_id=raw["workflow_id"],
            name=raw.get("name", raw["workflow_id"]),
            eps_total=float(raw.get("eps_total", 5e-3)),
            deadline_sec=float(raw.get("deadline_sec", 300.0)),
            pilot_max_cores=int(raw.get("pilot_max_cores", 8)),
            pilot_max_ranks=int(raw.get("pilot_max_ranks", 4)),
        )
        raw_nodes = raw.get("nodes", [])
        node_iter = raw_nodes.values() if isinstance(raw_nodes, dict) else raw_nodes
        for n_raw in node_iter:
            dag.add_node(cls._parse_node(n_raw))
        for e_raw in raw.get("edges", []):
            dag.add_edge(DataEdge(**e_raw))
        for tid, t_raw in raw.get("spawn_templates", {}).items():
            dag.spawn_templates[tid] = cls._parse_node(t_raw)
        dag.validate()
        return dag
