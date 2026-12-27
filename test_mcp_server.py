"""Завдання 3. Unit tests MCP-сервера: tools, resources, prompts — через API самого FastMCP, без LLM і мережі.

Запуск:  pytest test_mcp_server.py -v      або      python test_mcp_server.py
"""

import copy
import json
import sys

import pytest

import mcp_server
from mcp_server import mcp

# Усі тести асинхронні: маркер запускає корутини через pytest-asyncio і без pytest.ini (той лише фіксує scope циклу)
pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def fresh_data():
    """Tools змінюють дані сервера (статус тікета, повернення) — після кожного тесту повертаємо початковий стан."""
    saved = copy.deepcopy((mcp_server.TICKETS, mcp_server.BOOKINGS))
    yield
    for table, snapshot in zip((mcp_server.TICKETS, mcp_server.BOOKINGS), saved):
        table.clear()
        table.update(snapshot)


async def call(name: str, args: dict) -> dict:
    """Виклик MCP-tool; повертає розібраний JSON з першого текстового блоку відповіді."""
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)  # type: ignore[union-attr]  # tools сервера повертають лише текст


async def test_list_tools_registered_with_docs():
    tools = {t.name: t for t in await mcp.list_tools()}
    assert set(tools) == {"get_booking", "get_customer", "search_tickets", "update_ticket_status", "refund_booking"}
    for tool in tools.values():  # LLM читає опис і схему — вони мають бути в кожного tool
        assert tool.description and "Args:" in tool.description and "Returns:" in tool.description
        assert tool.inputSchema["properties"]
    assert tools["refund_booking"].inputSchema["required"] == ["booking_code", "amount", "reason"]


async def test_get_booking_shows_double_charge():
    data = await call("get_booking", {"booking_code": "bk-7f3a21 "})  # регістр і пробіли нормалізуються
    assert data["id"] == "BK-7F3A21" and data["hotel_id"] == "KYV-001"
    assert (data["total_due"], data["paid_total"], data["overpaid"]) == (8000, 16000, 8000)
    assert len(data["payments"]) == 2 and data["refundable_balance"] == 16000


@pytest.mark.parametrize("code, fragment", [("BK-000000", "не знайдено"), ("12345", "формат"), ("", "формат")],
                         ids=["unknown-code", "bad-format", "empty"])
async def test_get_booking_errors(code, fragment):
    data = await call("get_booking", {"booking_code": code})
    assert fragment in data["error"]


async def test_get_customer_links_bookings_and_tickets():
    data = await call("get_customer", {"customer_id": "C-100"})
    assert data["name"] == "Іван Петренко" and data["tier"] == "gold"
    assert data["bookings"] == ["BK-7F3A21"] and data["open_tickets"] == ["TKT-001"]  # TKT-004 уже resolved
    assert "не знайдено" in (await call("get_customer", {"customer_id": "C-999"}))["error"]


async def test_search_tickets_by_id_text_and_filters():
    by_id = await call("search_tickets", {"query": "TKT-002"})
    assert by_id["tickets"][0]["id"] == "TKT-002" and "history" not in by_id["tickets"][0]
    by_text = await call("search_tickets", {"query": "помилка E-402 оплата", "status": "resolved"})
    assert by_text["tickets"][0]["id"] == "TKT-003" and "3-D Secure" in by_text["tickets"][0]["resolution"]
    by_filter = await call("search_tickets", {"category": "billing", "customer_id": "c-100"})
    assert [t["id"] for t in by_filter["tickets"]] == ["TKT-001"]
    assert (await call("search_tickets", {"limit": 2}))["count"] == 5  # count — усі знайдені, tickets — до limit


async def test_search_tickets_empty_and_invalid():
    assert await call("search_tickets", {"query": "телепортація"}) == {"count": 0, "tickets": []}
    assert "невідомий статус" in (await call("search_tickets", {"status": "BOGUS"}))["error"]
    assert "limit" in (await call("search_tickets", {"limit": 50}))["error"]


async def test_update_ticket_status_valid_writes_audit():
    data = await call("update_ticket_status", {"ticket_id": "TKT-001", "new_status": "resolved",
                                               "reason": "зайве списання повернуто"})
    assert (data["updated"], data["old_status"], data["new_status"]) == ("TKT-001", "open", "resolved")
    assert mcp_server.TICKETS["TKT-001"]["status"] == "resolved"
    assert mcp_server.TICKETS["TKT-001"]["history"][-1]["reason"] == "зайве списання повернуто"


@pytest.mark.parametrize("args, fragment", [
    ({"ticket_id": "TKT-001", "new_status": "BOGUS"}, "невідомий статус"),
    ({"ticket_id": "TKT-999", "new_status": "closed", "reason": "тест причини"}, "не знайдено"),
    ({"ticket_id": "TKT-001", "new_status": "open"}, "уже має статус"),
    ({"ticket_id": "TKT-001", "new_status": "closed"}, "потрібна причина"),
], ids=["bad-status", "unknown-ticket", "same-status", "no-reason"])
async def test_update_ticket_status_errors_change_nothing(args, fragment):
    data = await call("update_ticket_status", args)
    assert fragment in data["error"]
    assert mcp_server.TICKETS["TKT-001"]["status"] == "open" and not mcp_server.TICKETS["TKT-001"]["history"]


async def test_refund_booking_valid_updates_balance():
    data = await call("refund_booking", {"booking_code": "BK-7F3A21", "amount": 8000,
                                         "reason": "подвійне списання PAY-9002"})
    assert data["refund_id"] == "RF-0001" and data["refunded_total"] == 8000 and data["refundable_balance"] == 8000
    after = await call("get_booking", {"booking_code": "BK-7F3A21"})
    assert after["overpaid"] == 0 and after["refunds"][0]["amount"] == 8000


@pytest.mark.parametrize("args, fragment", [
    ({"booking_code": "BK-7F3A21", "amount": 99999, "reason": "повернути все"}, "більша за доступну"),
    ({"booking_code": "BK-7F3A21", "amount": -5, "reason": "від'ємна сума"}, "amount"),
    ({"booking_code": "BK-7F3A21", "amount": 100, "reason": "x"}, "reason"),
    ({"booking_code": "BK-FFFFFF", "amount": 100, "reason": "немає такого"}, "не знайдено"),
], ids=["over-balance", "negative-amount", "short-reason", "unknown-booking"])
async def test_refund_booking_errors_move_no_money(args, fragment):
    data = await call("refund_booking", args)
    assert fragment in data["error"]
    assert mcp_server.BOOKINGS["BK-7F3A21"]["refunds"] == []


async def test_resources_faq_and_ticket_template():
    assert "faq://general" in [str(r.uri) for r in await mcp.list_resources()]
    assert "ticket://{ticket_id}" in [t.uriTemplate for t in await mcp.list_resource_templates()]
    faq = json.loads(list(await mcp.read_resource("faq://general"))[0].content)
    assert len(faq) >= 5 and all({"q", "a"} <= set(item) for item in faq)
    ticket = json.loads(list(await mcp.read_resource("ticket://TKT-001"))[0].content)
    assert ticket["id"] == "TKT-001" and ticket["history"] == []
    missing = json.loads(list(await mcp.read_resource("ticket://TKT-999"))[0].content)
    assert "не знайдено" in missing["error"]


async def test_prompt_support_reply_renders_tone():
    prompts = {p.name: p for p in await mcp.list_prompts()}
    assert "support_reply" in prompts
    assert {a.name for a in prompts["support_reply"].arguments or []} == {"customer_name", "issue_summary", "tone"}
    rendered = await mcp.get_prompt("support_reply", {"customer_name": "Іван", "issue_summary": "подвійне списання",
                                                      "tone": "empathetic"})
    text = rendered.messages[0].content.text  # type: ignore[union-attr]  # шаблон повертає один текстовий блок
    assert "Іван" in text and "подвійне списання" in text and "теплу" in text


if __name__ == "__main__":
    # запуск файлом імпортує mcp_server (а з ним anyio) раніше за pytest — його попередження про це гасимо
    sys.exit(pytest.main([__file__, "-v", "-W", "ignore::pytest.PytestAssertRewriteWarning"]))
