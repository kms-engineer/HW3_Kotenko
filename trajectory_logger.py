"""Логування траєкторії виконання у JSON (з ДЗ1), розширене для MAS полем agent_name.

У ДЗ1 логер жив у пам'яті одного запуску. У MAS кроки пишуть різні агенти, а виконання може перерватися (падіння
процесу, очікування людини) і продовжитися в іншому процесі. Тому запис кроку — це звичайний dict, який вузол
графа повертає в канал стану `trajectory`: checkpointer зберігає його разом зі станом, і після відновлення
траєкторія повна. TrajectoryLogger збирає ці кроки в запуск і пише trajectory.json.
"""

import json
from datetime import datetime, timezone

MAX_FIELD_LEN = 500  # обрізаємо довгі поля, щоб лог не розростався


def make_step(agent_name: str, node_name: str, input_data, output_data, tool_calls: list | None = None,
              duration_ms: int = 0) -> dict:
    """Запис одного кроку: хто (agent_name), у якому вузлі (node_name), що отримав і що повернув."""
    return {
        "agent_name": agent_name,
        "node_name": node_name,
        "input": _short(input_data),
        "output": _short(output_data),
        "tool_calls": tool_calls or [],
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "duration_ms": duration_ms,
    }


class TrajectoryLogger:
    """Збирає кроки одного запуску MAS: агент, вузол, вхід, вихід, tool calls, час."""

    def __init__(self, query: str = "", thread_id: str = ""):
        self.query = query
        self.thread_id = thread_id
        self.steps: list[dict] = []

    def log_step(self, agent_name: str, node_name: str, input_data, output_data, tool_calls: list | None = None,
                 duration_ms: int = 0) -> dict:
        return self.add(make_step(agent_name, node_name, input_data, output_data, tool_calls, duration_ms))

    def add(self, step: dict) -> dict:
        """Додати готовий запис (напр. зі стану графа); номер кроку — наскрізний у межах запуску."""
        step = {"step_number": len(self.steps) + 1, **step}
        self.steps.append(step)
        return step

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "thread_id": self.thread_id,
            "agents_used": list(dict.fromkeys(s["agent_name"] for s in self.steps)),  # у порядку появи
            "total_steps": len(self.steps),
            "total_time_ms": sum(s["duration_ms"] for s in self.steps),
            "trajectory": self.steps,
        }

    def save(self, filepath: str) -> None:
        save_runs(filepath, [self])


def from_state(query: str, thread_id: str, steps: list[dict]) -> TrajectoryLogger:
    """Запуск із кроків, накопичених у каналі стану `trajectory`."""
    logger = TrajectoryLogger(query, thread_id)
    for step in steps:
        logger.add(step)
    return logger


def save_runs(filepath: str, loggers: list[TrajectoryLogger]) -> None:
    """Записати траєкторії кількох запусків MAS в один JSON."""
    runs = [logger.to_dict() for logger in loggers]
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({"total_runs": len(runs), "runs": runs}, f, ensure_ascii=False, indent=2)


def _short(data) -> str:
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    return text[:MAX_FIELD_LEN]
