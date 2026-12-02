# hpcruntime-proof: Agentic-DAG Adaptive HPC Runtime Prototype

面向 **Agentic 科学任务流图（DAG）** 的全生命周期用户态自适应 HPC Runtime 验证原型（C++17 + Python，100% 普通用户态免 `root` 部署），打通 **“Agentic DAG 接入 -> Pilot 资源池编排与关键路径规划 -> 跨任务联合静态优化 -> 宏微三级动态调优 -> 历史知识库自学习”** 五阶段闭环。

---

## 核心架构

1. **阶段一：DAG 编排与 Pilot 资源池规划（`hpc_runtime/dag/`）**
   - 动态有向图 IR（`ir.py`）：原生支持 `HPC_SIM`、`AI_TASK`、`DATA_IO`、`AGENT_CTRL` 四类节点及运行期动态图变异（`BRANCH`、`SPAWN`、`LOOP_CONTINUE`、`RETRY_ESCALATE`）。
   - 执行域合并与关键路径松弛度（`orchestrator.py`、`slurm_pilot.py`）：将上下游微任务合并入单一 Pilot 资源池消除重复排队开销，计算各任务松弛度 `dag_slack_sec`，绑定多通道反压数据面（`data_plane.py`）。
2. **阶段二：跨任务联合静态优化（`hpc_runtime/dag/static_optimizer.py`）**
   - 全局误差预算拆解：关键路径节点优先选配高收益混合精度档位，非关键高松弛分支保留 `FP64` 保守档（零端到端耗时惩罚白赚精度）。
   - 拓扑与种子参数生成：自动计算最小 Halo 通信截面的三维网格分解 `PX × PY × PZ`，上下游张量精度对齐，输出 `rt_seed_plan.json`。
3. **阶段三 & 四：宏微三级动态自适应执行（`hpc_runtime/src/` & `hpc_runtime/include/`）**
   - **L3 宏观图级动态环（`orchestrator.py`）**：根据智能体控制器输出在 Pilot 池内零排队动态派生（`SPAWN`）局部加密子模拟，或在物理残差超限时自动升档重跑（`RETRY_ESCALATE`）。
   - **L2 节点级系统慢环（`hpc_rt_agent.cpp`）**：基于 `/dev/shm` 每 Rank `256B`（`4 × 64B` Cache-Line 物理隔离 + `SeqLock` 顺序锁）控制槽无锁采集遥测；内置写盘步（`HAS_IO_STEP`）噪声剔除、计算/通信耗时解耦评估与 **五状态单纪元防劣化回滚状态机**（`WARMUP -> MONITOR -> CANARY -> EVALUATE -> COMMIT/ROLLBACK` + Tabu 冷却表）。
   - **L1 进程内算子快环（`libhpc_rt.cpp`）**：4 函数轻量旋钮 SDK（`hpc_rt.h`）、`hpc_rt_adaptive_gemm` 微架构感知矩阵路由（小矩阵 `< 50ns` 原生直通防倒挂、Ozaki/CRT 尾数分片动态裁剪）、写回持久状态前 `NaN/Inf` 当步 `Gear 0` 重算保护，以及 `PMPI` `2N + 4B` 尾魔数自描述 `FP16` Halo 通信压缩。
4. **阶段五：分层历史知识库（`hpc_runtime/store/knowledge_store.py`）**
   - 自动归档任务级与工作流级运行轨迹，在线校准静态预测残差，并对真实运行触发超差重跑的变体自动写入黑名单。

---

## 目录结构

```text
hpcruntime-proof/
├── Makefile                        # 顶层构建与测试入口
├── hpc_runtime/                    # 自适应 HPC Runtime 核心实现
│   ├── include/
│   │   ├── hpc_rt.h                # 4函数旋钮注册 SDK 与自适应 GEMM 接口
│   │   ├── hpc_rt_shm.h            # /dev/shm 256B (4x64B) 无锁控制槽与 SeqLock 协议
│   │   └── hpc_rt_hal.h            # 薄层硬件抽象 (平台探测、绑核、异步探针)
│   ├── src/
│   │   ├── libhpc_rt.cpp           # L1 算子快环动态路由 + PMPI 自描述通信拦截库
│   │   └── hpc_rt_agent.cpp        # L2 节点级五状态防劣化控制守护进程
│   ├── dag/
│   │   ├── ir.py                   # Agentic DAG 图表示与动态图变异原语
│   │   ├── data_plane.py           # 多通道数据面与反压队列抽象
│   │   ├── static_optimizer.py     # 跨任务联合静态优化器 (误差分配 + PX*PY*PZ 分解)
│   │   ├── slurm_pilot.py          # Slurm Pilot 脚本生成与本地多核资源池调度器
│   │   └── orchestrator.py         # L3 宏观 DAG 编排与三级闭环总控器
│   ├── store/
│   │   └── knowledge_store.py      # 历史轨迹归档、残差校准与超差黑名单知识库
│   └── cli.py                      # 命令行入口 (dag-plan / dag-run)
├── include/                        # 混合精度基础类型 (FP16/BF16/df64) 与数值重建头文件
├── src/reconstruct/                # Ozaki-I & Ozaki-II (CRT) 高精度矩阵乘重建算子实现
├── profiles/                       # 国产超智融合平台硬件画像参数 (灵晟 / 曙光 BW1000 / 鹏城云脑3)
├── benchmarks/
│   ├── agentic_rt_demo/            # 三维曲网格地震模拟 (MPI) + Agent 动态加密五组消融基准
│   └── gemm_reconstruct_bench/     # 矩阵乘数值重建精度与性能微基准
└── results/
    └── p2_ablation_report.json     # 双路 Xeon 8375C + MPICH 实测五组消融完整数据
```

---

## 快速编译与验证

### 1. 编译原型（支持单机 OpenMP 或集群真实 MPI + PMPI 模式）

```bash
# 模式 A：单机 OpenMP 模式（无需安装 MPI 即可编译体验完整闭环）
make runtime

# 模式 B：集群真实 MPI + PMPI 拦截模式（推荐，需 MPICH / OpenMPI）
make runtime USE_MPI=1 MPICXX=mpicxx CXX=g++
# 若使用 Conda MPICH 环境可指定底层编译器：
# make runtime USE_MPI=1 MPICXX="mpicxx -cxx=/usr/bin/g++" CXX=/usr/bin/g++
```

### 2. 单工作流 CLI 静态规划与动态执行体验

```bash
# (1) 查看 Agentic DAG 关键路径松弛度、联合静态精度选型、PX×PY×PZ 分解与生成的 Slurm Pilot 脚本
python3 -m hpc_runtime.cli dag-plan \
  --workflow benchmarks/agentic_rt_demo/example_seismic_dag.json \
  --profile profiles/lineshine_lx2.json \
  --work-dir build/plan_out

# (2) 端到端运行该 Agentic DAG（含 L3 动态 SPAWN 子模拟 + L2 故障注入单纪元自动回滚）
python3 -m hpc_runtime.cli dag-run \
  --workflow benchmarks/agentic_rt_demo/example_seismic_dag.json \
  --profile profiles/lineshine_lx2.json \
  --work-dir build/manual_try \
  --mpirun mpirun
```

### 3. 一键复现五组对照消融与故障自愈测试套件

```bash
python3 benchmarks/agentic_rt_demo/run_ablation_suite.py \
  --sim-bin build/hpc_rt/mpi_cgfdm_rt_node \
  --agent-bin build/hpc_rt/hpc-rt-agent \
  --lib-rt build/hpc_rt/libhpc_rt.so \
  --mpirun mpirun \
  --out-dir build/ablation_out
```

---

## 实测消融结果摘要（双路 Xeon Platinum 8375C + MPICH，容忍度 `5.0e-3`）

完整原始数据见 [`results/p2_ablation_report.json`](results/p2_ablation_report.json)：

| 实验组 | 端到端耗时 | 相对加速比 | 端到端最大相对误差 | 关键验证结论 |
| :--- | :---: | :---: | :---: | :--- |
| `exp1_unorchestrated_baseline` | `21.530s` | `1.00x` | `0.00e+00` | 独立排队 + `4×1×1` 条带分区 + 全程 `FP64` 基线 |
| `exp2_pilot_orchestration_only` | `19.207s` | `1.12x` | `0.00e+00` | Pilot 资源池并发调度与动态 `SPAWN` 免除排队间隙 |
| `exp3_orch_plus_joint_static` | `8.907s` | `2.42x` | `4.32e-05` | 关键路径混精 + `2×2×1` 最小截面分解；非关键分支保留 `FP64` |
| `exp4_full_agentic_3level_rt` | **`8.836s`** | **`2.44x` (`-59.0%`)** | **`3.53e-05`** | 叠加 L1/L2 动态护航（省去 `1,008` 次子矩阵乘，自动回滚节点内负收益软件半精度打包） |
| `exp5a_fault_inject_l2_rollback` | `9.390s` | `2.29x` | `1.60e-04` | 过滤第 26 步快照写盘噪声，对负收益劣化档位在 **1 个纪元内自动回滚** |
| `exp5b_run1 -> exp5b_run2` | `25.548s -> 13.881s` | 自学习收敛 | `3.53e-05` | 首轮拦截 `NaN` 当步重算并触发 `RETRY_ESCALATE`；次轮知识库自动拉黑超差档实现 **0 重试直通** |
