"""Завдання 5. Observability: LangSmith tracing усього MAS.

LangGraph трасується сам, щойно задано змінні оточення: кожен app.invoke() стає trace, вузли графа (supervisor,
billing, approval_gate…) — вкладеними span-ами, а всередині них видно виклики LLM з токенами. Цей модуль:
- читає .env і вмикає tracing (його імпортує mas_langgraph.py до створення графа);
- trace_report() дістає trace з LangSmith API (доказ, що він справді там) і друкує ієрархію вузлів, handoff між агентами, час і токени —
  те саме, що видно в dashboard, але текстом.

Запуск:  python observability.py            # один cross-agent запит → звіт по його trace
         python observability.py --share    # те саме + публічне посилання на trace (робить trace видимим за URL)
"""

import asyncio
import os
import sys
import time

from dotenv import find_dotenv, load_dotenv
from langsmith.types import RunSelectField

load_dotenv(find_dotenv(usecwd=True))  # OPENAI_API_KEY, LANGSMITH_* з .env
PROJECT = os.environ.setdefault("LANGSMITH_PROJECT", "hw3-mas-booking-support")
if os.getenv("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TRACING", "true")  # є ключ — tracing увімкнено за замовчуванням

TRACE_QUERY = ("Не можу увійти в акаунт після зміни пароля, сайт показує помилку A-101. І ще мені не повернули "
               "подвійне списання за бронювання BK-7F3A21 — перевірте, будь ласка.")


def tracing_enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


SELECTS: list[RunSelectField] = ["ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "END_TIME", "PARENT_RUN_IDS", "DOTTED_ORDER",
           "PROMPT_TOKENS", "COMPLETION_TOKENS"]  # API повертає лише перелічені поля


async def fetch_trace(trace_id: str, share: bool, attempts: int = 10) -> tuple[list, str, str | None]:
    """Дістає з LangSmith усі run-и одного trace, посилання на нього і (за бажанням) публічне посилання."""
    from langsmith import Client

    client = Client()
    [project] = [p async for p in client.sessions.list_v2(name=PROJECT)]
    runs: list = []
    for _ in range(attempts):  # trace індексується не миттєво — чекаємо, доки кореневий run буде завершено
        runs = [r async for r in client.traces.list_runs(trace_id, project_id=str(project.id), selects=SELECTS)]
        if any(not r.parent_run_ids and r.status != "pending" for r in runs):
            break
        await asyncio.sleep(3)
    else:
        raise RuntimeError(f"trace {trace_id} не з'явився в LangSmith за {attempts * 3} с")
    url = str((await client.runs.get_url(trace_id, project_id=str(project.id), trace_id=trace_id)).url)
    public = None
    if share:
        token = (await client.runs.share.create(trace_id, session_id=str(project.id), trace_id=trace_id)).share_token
        public = f"{url.split('/o/')[0]}/public/{token}/r"
    return runs, url, public


def trace_report(trace_id, share: bool = False) -> dict:
    """Друкує дерево одного trace: вузли графа → виклики LLM і tools, з часом і токенами. Повертає підсумок."""
    runs, url, public = asyncio.run(fetch_trace(str(trace_id), share))
    children: dict = {}
    for run in sorted(runs, key=lambda r: r.dotted_order or ""):  # dotted_order — порядок виконання в дереві
        children.setdefault((run.parent_run_ids or [None])[-1], []).append(run)  # останній предок = батько
    [root] = children[None]

    def seconds(run) -> float:
        return (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else 0.0

    def show(run, depth: int) -> None:
        # службові обгортки LangChain (RunnableSequence, парсери) пропускаємо: лишаються вузли графа, LLM і tools
        visible = depth <= 1 or run.run_type == "llm" or (run.run_type == "tool" and depth == 2)
        if visible:
            tokens = f"  токени: {run.prompt_tokens} → {run.completion_tokens}" if run.run_type == "llm" else ""
            print(f"{'  ' * depth}{'└─ ' if depth else ''}{run.name} [{run.run_type}] {seconds(run):.2f} с{tokens}")
        for child in children.get(run.id, []):
            show(child, depth + 1 if visible else depth)

    show(root, 0)
    llm = [r for r in runs if r.run_type == "llm"]
    nodes = [r.name for r in children.get(root.id, [])]
    summary = {"trace_id": str(root.id), "url": url, "nodes": nodes, "seconds": round(seconds(root), 2),
               "runs": len(runs), "llm_calls": len(llm),
               "input_tokens": sum(r.prompt_tokens or 0 for r in llm),
               "output_tokens": sum(r.completion_tokens or 0 for r in llm)}
    print(f"вузли графа: {' → '.join(nodes)}")
    print(f"разом: {summary['seconds']} с, run-ів у trace: {len(runs)}, викликів LLM: {len(llm)}, "
          f"токени: {summary['input_tokens']} вхідних + {summary['output_tokens']} вихідних")
    print(f"trace у LangSmith (потрібен вхід в акаунт): {url}")
    if public:
        summary["public_url"] = public
        print(f"публічне посилання: {public}")
    return summary


def main() -> None:
    from langchain_core.tracers.context import collect_runs
    from langchain_core.tracers.langchain import wait_for_all_tracers

    from mas_langgraph import build_app, run

    if not tracing_enabled():
        sys.exit("Tracing вимкнено: задайте LANGSMITH_TRACING=true і LANGSMITH_API_KEY у .env")
    print(f"LangSmith project: {PROJECT}\nЗапит: {TRACE_QUERY}\n")
    with collect_runs() as collected:  # збирає кореневі run-и (trace) усіх викликів графа в цьому блоці
        result = run(build_app(), TRACE_QUERY, f"trace-{time.strftime('%Y%m%d-%H%M%S')}")
    wait_for_all_tracers()  # дочекатися, поки trace буде надіслано в LangSmith
    # колектор бачить і вкладені виклики LLM як окремі записи — trace відповідає лише кореневому run-у графа
    for root in (r for r in collected.traced_runs if r.name == "booking_support_mas"):
        trace_report(root.id, share="--share" in sys.argv)
    print(f"\nМаршрут за траєкторією: {' → '.join(result['agents_used'])}; tools: {result['tools_called']}")
    print(f"Відповідь: {result['answer']}")


if __name__ == "__main__":
    main()
