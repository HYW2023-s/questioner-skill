"""工作流日志：每次出题任务自动创建专属目录，记录 LangGraph 完整调度链路。"""
import json, os, time
from datetime import datetime
from pathlib import Path

WORKFLOW_LOGS_DIR = Path(__file__).parent / "logs" / "workflows"
WORKFLOW_LOGS_DIR.mkdir(parents=True, exist_ok=True)


class WorkflowLogger:
    """记录单次出题任务的完整工作流。"""

    def __init__(self, task_name: str, user_request: str = ""):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.task_id = f"{ts}_{task_name[:20].replace(' ','_')}"[:60]
        self.dir = WORKFLOW_LOGS_DIR / self.task_id
        self.dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.dir / "workflow.jsonl"
        self.steps = []
        self.start_time = time.time()

        # 元信息
        self.meta = {
            "task_id": self.task_id,
            "started_at": datetime.now().isoformat(),
            "user_request": user_request[:500],
            "steps": [],
        }

    def log_step(self, agent: str, action: str, data: dict = None, duration: float = None):
        """记录一个工作流步骤。"""
        step = {
            "step": len(self.steps) + 1,
            "agent": agent,
            "action": action,
            "timestamp": datetime.now().isoformat(),
            "duration": round(duration, 2) if duration else None,
            "data": data or {},
        }
        self.steps.append(step)
        self.meta["steps"].append({
            "step": step["step"], "agent": agent, "action": action,
            "duration": step["duration"],
        })

        # 实时写入
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(step, ensure_ascii=False, default=str) + "\n")

    def finish(self, summary: dict = None):
        """标记工作流完成，写入汇总。"""
        elapsed = time.time() - self.start_time
        self.meta["completed_at"] = datetime.now().isoformat()
        self.meta["total_duration"] = round(elapsed, 1)
        self.meta["total_steps"] = len(self.steps)
        if summary:
            self.meta["summary"] = summary

        # 写入汇总文件
        summary_file = self.dir / "summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2, default=str)

        # 写入可读的流程报告
        report_file = self.dir / "report.md"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(f"# 工作流报告: {self.task_id}\n\n")
            f.write(f"- 开始: {self.meta['started_at']}\n")
            f.write(f"- 耗时: {elapsed:.1f}s\n")
            f.write(f"- 总步骤: {len(self.steps)}\n")
            if summary:
                f.write(f"- 结果: {json.dumps(summary, ensure_ascii=False)}\n")
            f.write(f"\n## 调度链路\n\n")
            for s in self.steps:
                dur = f" ({s['duration']}s)" if s.get("duration") else ""
                f.write(f"{s['step']}. **{s['agent']}** → {s['action']}{dur}\n")
                if s.get("data"):
                    for k, v in s["data"].items():
                        v_str = str(v)[:200]
                        f.write(f"   - {k}: {v_str}\n")

        print(f"📋 工作流日志: {self.dir}")

    @property
    def agent_bind(self):
        """生成 agent 绑定的上下文信息（用于 LangGraph 的 __Aenter__/__Aexit__ 等）。"""
        return self


def get_workflow_log(current_task: str = None) -> WorkflowLogger | None:
    """获取当前线程的 workflow logger，由 run_pipeline 设置。"""
    import threading
    return getattr(threading.current_thread(), "_workflow_log", None)


def set_workflow_log(log: WorkflowLogger):
    import threading
    threading.current_thread()._workflow_log = log
