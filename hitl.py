"""Завдання 4. Human-in-the-Loop: approval gate з interrupt() перед ризиковим MCP-tool (продовження ДЗ2 у MAS).

Потік: billing (executor) просить refund_booking або update_ticket_status → вузол approval_gate → interrupt()
зупиняє граф, стан лежить у SqliteSaver → людина відповідає Command(resume={...}):
- approve — tool виконується як є;
- edit    — людина змінює аргументи (суму, статус), tool виконується вже з ними;
- reject  — tool НЕ виконується, агент отримує ToolMessage з причиною і повідомляє про відмову.

Запуск демо трьох сценаріїв:  python hitl.py
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from langchain_core.messages import ToolMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from guardrails import RISKY_TOOLS, output_guardrail
from trajectory_logger import make_step


class HumanDecision(BaseModel):
    """Відповідь людини — значення Command(resume=...). Валідуємо: це вхід ззовні графа (з ДЗ2)."""

    action: Literal["approve", "reject", "edit"]
    reason: str = Field(default="", description="Причина відмови (для reject)")
    args: dict = Field(default_factory=dict, description='Аргументи, які треба змінити (для edit)')


def make_approval_gate(execute: Callable[..., list[ToolMessage]],
                       describe: Callable[[Mapping[str, Any]], str]):
    """Вузол approval_gate. execute — виконавець tools MAS (з tool guardrail), describe — довідка для людини.

    При resume LangGraph перезапускає вузол з початку, а interrupt() повертає відповідь людини. Тому у вузлі немає
    викликів LLM, а все, що має побічні ефекти (виконання tool), стоїть ПІСЛЯ interrupt() — інакше воно б
    повторилося. Executor billing-агента вимикає паралельні tool calls, тож ризиковий виклик у повідомленні один;
    якщо модель усе ж поверне кілька, виконавець ризиковий не виконає: дозвіл approved=True дає лише цей вузол.
    """
    def approval_gate(state) -> dict:
        ai = state["step_messages"][-1] if state["step_messages"] else None
        calls = getattr(ai, "tool_calls", None) or []
        if not calls or calls[0]["name"] not in RISKY_TOOLS:
            return {"pending_approval": False}  # підтверджувати нічого
        call, agent = calls[0], state["current_agent"]

        decision = HumanDecision.model_validate(interrupt({
            "message": "Підтвердити ризикову дію",
            "tool": call["name"],
            "args": call["args"],
            "agent_name": agent,
            "context": describe(call),  # поточний стан об'єкта дії: людина бачить, що саме зміниться
            "options": "approve — виконати; reject — відхилити (reason); edit — змінити аргументи (args) і виконати",
        }))

        t0 = time.monotonic()
        messages: list = []
        if decision.action == "reject":
            result = ToolMessage(
                f"Оператор ВІДХИЛИВ {call['name']}: {decision.reason or 'причину не вказано'}. "
                "Дію НЕ виконано, не повторюй її.",
                tool_call_id=call["id"], name=call["name"], status="error")
            status = "rejected"
        else:
            if decision.action == "edit":
                call = {**call, "args": {**call["args"], **decision.args}}
                # Той самий id повідомлення → add_messages замінює tool call на змінений. content очищаємо: там
                # блок function_call зі СТАРИМИ аргументами, і LLM побачила б його, а не те, що реально виконано
                messages.append(ai.model_copy(update={"content": "", "tool_calls": [call]}))  # type: ignore[union-attr]
            # tool guardrail і перевірка результату — як для будь-якого виклику; approved — рішення людини
            [result] = execute(agent, [call], approved=True)
            status = str(result.status)
        log = make_step(agent, "approval_gate",
                        {"decision": decision.action, "reason": decision.reason, "edited_args": decision.args},
                        output_guardrail(str(result.content))[0],
                        [{"name": call["name"], "args": call["args"], "status": status}], _ms(t0))
        return {"pending_approval": False, "step_messages": [*messages, result], "trajectory": [log]}

    return approval_gate


def ask_human(payload: dict) -> dict:
    """CLI-підтвердження (з ДЗ2). Виконати можна лише явним approve/edit — будь-яка інша відповідь означає відмову."""
    print(f"\n⚠️  {payload['message']}: {payload['tool']}({json.dumps(payload['args'], ensure_ascii=False)})"
          f"\n   агент: {payload['agent_name']}\n   зараз: {payload['context']}")
    answer = input("approve / reject / edit? ").strip().lower()
    if answer in ("a", "approve"):
        return {"action": "approve"}
    while answer in ("e", "edit"):  # невалідний JSON — питаємо ще раз, а не падаємо
        try:
            args = json.loads(input('Змінені аргументи JSON, напр. {"amount": 5000}: '))
        except json.JSONDecodeError as e:
            print(f"   Не JSON ({e.msg}), спробуйте ще раз")
            continue
        if isinstance(args, dict):
            return {"action": "edit", "args": args}
        print('   Потрібен JSON-об\'єкт з аргументами, напр. {"new_status": "resolved"}')
    return {"action": "reject", "reason": input("Причина відмови: ").strip()}


def scripted(decision: dict) -> Callable[[dict], dict]:
    """Рішення людини для демо й тестів: перша ризикова дія — за сценарієм, будь-яка наступна — reject.
    Людина погоджувала одну конкретну дію, тож її відповідь не можна переносити на інші виклики агента."""
    answers = iter([decision])
    return lambda payload: next(answers, {"action": "reject", "reason": "оператор погоджував лише одну дію"})


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


# ── Демо: три сценарії на ризикових MCP-tools ────────────────────
SCENARIOS = [
    {"name": "approve", "check": ("booking", "BK-7F3A21"),
     "query": "Клієнту двічі списали оплату за бронювання BK-7F3A21. Поверни зайве списання.",
     "decision": {"action": "approve"}},
    {"name": "edit", "check": ("booking", "BK-A1B2C3"),
     "query": "Клієнт скасував бронювання BK-A1B2C3. Поверни йому сплачені кошти.",
     "decision": {"action": "edit", "args": {"amount": 11050,
                                             "reason": "пізнє скасування: утримано вартість першої ночі 3500 грн"}}},
    {"name": "reject", "check": ("ticket", "TKT-002"),
     "query": "Закрий тікет TKT-002, клієнтка більше не відповідає.",
     "decision": {"action": "reject", "reason": "лист-підтвердження ще не доставлено, проблему не розв'язано"}},
]


def main() -> None:
    # імпорт тут, а не вгорі: mas_langgraph сам імпортує цей модуль (make_approval_gate)
    from mas_langgraph import all_tools, build_app, read_resource, run

    app, run_id = build_app(), time.strftime("%H%M%S")

    def snapshot(kind: str, key: str) -> str:
        """Стан об'єкта прямо з MCP-сервера — доказ, що дія виконана (або ні)."""
        if kind == "ticket":
            return f"статус тікета {key}: {json.loads(read_resource(f'ticket://{key}'))['status']}"
        b = json.loads(str(all_tools()["get_booking"].invoke({"booking_code": key})))
        return f"{key}: сплачено {b['paid_total']:g}, повернуто {b['refunded_total']:g} грн"

    for s in SCENARIOS:
        print(f"\n{'═' * 100}\nСценарій {s['name'].upper()}: {s['query']}")
        print(f"до:    {snapshot(*s['check'])}")
        result = run(app, s["query"], f"hitl-{s['name']}-{run_id}", decide=scripted(s["decision"]))
        for i in result["interrupts"]:
            request = i["request"]
            print(f"⏸  interrupt: {request['agent_name']} → {request['tool']}"
                  f"({json.dumps(request['args'], ensure_ascii=False)})")
            print(f"   людина бачить: {request['context'][:160]}…")
            print(f"▶  Command(resume={json.dumps(i['decision'], ensure_ascii=False)})")
        if not result["interrupts"]:
            print("(!) агент не викликав ризиковий tool — interrupt не знадобився")
        print(f"після: {snapshot(*s['check'])}")
        print(f"tools виконано: {result['tools_called']}")
        print(f"відповідь: {result['answer']}")


if __name__ == "__main__":
    main()
