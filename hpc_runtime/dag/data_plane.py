"""Multi-Path Data Plane with Versioned Publish/Consume and Backpressure Control."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional


class ChannelKind(str, Enum):
    SHM_BUFFER = "SHM_BUFFER"            # 同节点 /dev/shm 内存文件零磁盘落地直传
    MEMORY_KV_QUEUE = "MEMORY_KV_QUEUE"  # 跨组件内存态张量流（SmartRedis/Redis 语义 + 容量反压）
    PARALLEL_FILE = "PARALLEL_FILE"      # 大体量持久化 / 任务3.1 分块存储引用


@dataclass
class DataPacketMeta:
    workflow_id: str
    producer_task: str
    attempt_id: int
    round_id: int
    data_key: str
    channel: ChannelKind
    dtype: str
    byte_size: int
    uri: str
    sha1_prefix: str
    published_at: float
    consumed: bool = False


class WorkflowDataPlane:
    """统一管理 SCI <-> AI <-> Agent 跨任务数据对象生命周期与反压信号."""

    def __init__(
        self,
        workflow_id: str,
        work_dir: str,
        max_unconsumed_packets: int = 6,
        max_in_flight_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.workflow_id = workflow_id
        self.work_dir = os.path.abspath(work_dir)
        self.file_stage_dir = os.path.join(self.work_dir, "data_stage")
        os.makedirs(self.file_stage_dir, exist_ok=True)

        shm_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else self.work_dir
        self.shm_stage_dir = os.path.join(shm_root, f"hpc_rt_dp_{workflow_id}_{os.getpid()}")
        os.makedirs(self.shm_stage_dir, exist_ok=True)

        self.max_unconsumed_packets = max_unconsumed_packets
        self.max_in_flight_bytes = max_in_flight_bytes
        self._kv_store: Dict[str, bytes] = {}
        self._registry: Dict[str, DataPacketMeta] = {}
        self.backpressure_events: int = 0

    @staticmethod
    def select_optimal_channel(est_bytes: int, same_pilot_pool: bool, is_persistent: bool) -> ChannelKind:
        if is_persistent or est_bytes >= 64 * 1024 * 1024:
            return ChannelKind.PARALLEL_FILE
        if same_pilot_pool and est_bytes <= 16 * 1024 * 1024:
            return ChannelKind.SHM_BUFFER
        return ChannelKind.MEMORY_KV_QUEUE

    @staticmethod
    def estimate_transfer_sec(channel: ChannelKind, est_bytes: int) -> float:
        mb = est_bytes / (1024.0 * 1024.0)
        if channel == ChannelKind.SHM_BUFFER:
            return 0.0002 + mb / 18000.0  # ~18 GB/s memory copy
        if channel == ChannelKind.MEMORY_KV_QUEUE:
            return 0.0010 + mb / 3500.0   # serialize + loopback/socket
        return 0.0050 + mb / 800.0        # filesystem flush + metadata

    def check_backpressure(self) -> bool:
        unconsumed = [m for m in self._registry.values() if not m.consumed]
        in_flight_b = sum(m.byte_size for m in unconsumed)
        crowded = (
            len(unconsumed) >= self.max_unconsumed_packets
            or in_flight_b >= self.max_in_flight_bytes
        )
        if crowded:
            self.backpressure_events += 1
        return crowded

    def stage_path_for_task(self, task_id: str, data_key: str, channel: ChannelKind) -> str:
        fname = f"{task_id}__{data_key}.json"
        if channel == ChannelKind.SHM_BUFFER:
            return os.path.join(self.shm_stage_dir, fname)
        return os.path.join(self.file_stage_dir, fname)

    def publish_artifact(
        self,
        producer_task: str,
        attempt_id: int,
        round_id: int,
        data_key: str,
        channel: ChannelKind,
        dtype: str,
        file_or_payload: str,
    ) -> DataPacketMeta:
        if os.path.isfile(file_or_payload):
            with open(file_or_payload, "rb") as f:
                raw = f.read()
            uri = file_or_payload
        else:
            raw = file_or_payload.encode("utf-8")
            uri = f"mem://{producer_task}/{data_key}/r{round_id}"
            self._kv_store[uri] = raw

        digest = hashlib.sha1(raw).hexdigest()[:12]
        meta = DataPacketMeta(
            workflow_id=self.workflow_id,
            producer_task=producer_task,
            attempt_id=attempt_id,
            round_id=round_id,
            data_key=data_key,
            channel=channel,
            dtype=dtype,
            byte_size=len(raw),
            uri=uri,
            sha1_prefix=digest,
            published_at=time.time(),
            consumed=False,
        )
        reg_key = f"{producer_task}:{data_key}"
        self._registry[reg_key] = meta
        return meta

    def consume_artifact(self, producer_task: str, data_key: str) -> Optional[DataPacketMeta]:
        reg_key = f"{producer_task}:{data_key}"
        meta = self._registry.get(reg_key)
        if meta is not None:
            meta.consumed = True
        return meta

    def cleanup_shm(self) -> None:
        if os.path.isdir(self.shm_stage_dir) and self.shm_stage_dir.startswith("/dev/shm/"):
            for fn in os.listdir(self.shm_stage_dir):
                try:
                    os.remove(os.path.join(self.shm_stage_dir, fn))
                except OSError:
                    pass
            try:
                os.rmdir(self.shm_stage_dir)
            except OSError:
                pass

    def summary(self) -> Dict[str, Any]:
        return {
            "total_packets": len(self._registry),
            "total_bytes": sum(m.byte_size for m in self._registry.values()),
            "backpressure_events": self.backpressure_events,
            "packets": [asdict(m) for m in self._registry.values()],
        }
