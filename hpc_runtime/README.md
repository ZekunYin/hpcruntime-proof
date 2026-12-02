# Adaptive HPC Runtime (`hpc_runtime/`)

面向 **Agentic 科学任务流图（DAG）** 的全生命周期自适应 HPC 运行时原型工程，贯通：
1. **阶段一（DAG 编排与联合资源池规划）**：执行域合并（Pilot Grouping）、关键路径与任务级松弛度（`dag_slack_sec`）计算、多通道数据面绑定（`/dev/shm` 零拷贝、内存态 KV 反压队列、持久化分块文件）及全局误差预算拆解；
2. **阶段二（跨任务联合静态优化）**：关键路径混合精度档位选型、非关键分支高精度保护、无量纲缩放因子 `(Cv, Cs)` 计算、上下游张量精度对齐、最小 Halo 通信截面三维分解 `PX×PY×PZ` 与 `rt_seed_plan.json` 生成；
3. **阶段三 & 四（Pilot 资源池提交与宏微三级动态调优）**：
   - **L3 宏观图级动态环（`orchestrator.py`）**：支持 `BRANCH`、`SPAWN`（资源池内零排队动态扇出加密子任务）、`LOOP_CONTINUE`、`RETRY_ESCALATE`（超差自动升档免排队重跑）及数据面反压动态扩容；
   - **L2 节点级系统慢环（`hpc-rt-agent`）**：通过 `/dev/shm` 每 Rank `256B`（`4×64B` Cache-Line 物理隔离 + `SeqLock`）控制槽轮询遥测，执行 Slack-Aware 边界慢进程加速、`2N+4B` 尾魔数自描述 `FP16` MPI Halo 压缩、计算/I/O 核隔离，以及剔除写盘噪声、隔离计算与通信评估的**五状态单纪元防劣化回滚机**；
   - **L1 进程内算子快环（`libhpc_rt.so`）**：`hpc_rt_adaptive_gemm` 小矩阵 `<50ns` 原生直通防倒挂、大矩阵按尾数动态范围裁剪 Ozaki/CRT 分片数 `S`，以及写回持久状态前的 `NaN/Inf` 当步原地 `Gear 0` 重算保护；
4. **阶段五（分层历史知识库 `store/knowledge_store.py`）**：自动归档每次任务与工作流轨迹，在线校准性能预测残差并自动拉黑真实算例超差变体。

## 构建方式

```bash
# 1. 单机 OpenMP 模式编译
make -C hpc_runtime all

# 2. 集群真实 MPI + PMPI 拦截模式编译（如 p2 节点 MPICH / OpenMPI）
make -C hpc_runtime all USE_MPI=1 MPICXX="mpicxx -cxx=/usr/bin/g++" CXX=/usr/bin/g++
```

## 快速运行与五组对照消融验证

```bash
# 运行完整五组对照消融 + 故障注入回滚与知识库自学习测试套件
python3 benchmarks/agentic_rt_demo/run_ablation_suite.py \
  --sim-bin build/hpc_rt/mpi_cgfdm_rt_node \
  --agent-bin build/hpc_rt/hpc-rt-agent \
  --lib-rt build/hpc_rt/libhpc_rt.so \
  --mpirun mpirun \
  --out-dir build/p2_agentic_rt_ablation

# 对单个 Agentic DAG 工作流输出编排方案与 Slurm Pilot 作业脚本
python3 -m hpc_runtime.cli dag-plan \
  --workflow build/p2_agentic_rt_ablation/exp4_full_agentic_3level_rt/exp4_full_agentic_3level_rt_dag.json \
  --profile profiles/lineshine_lx2.json
```
