"""Перевикористано з ДЗ1 і ДЗ2 без зміни логіки: Pydantic tools, RAG-база правил, захисні механізми.

1. Tools бронювання готелів (ДЗ1 → ДЗ2 tools.py): search_hotels, get_hotel_details, calculate_total_price,
   book_hotel — Pydantic v2 схеми з field_validator. У MAS їх викликають агенти підтримки: researcher шукає готелі
   й дивиться умови, tech перевіряє, чи «помилка сайту» насправді відсутність номерів, billing звіряє суму оплати.
2. База правил проживання в ChromaDB і RAG-інструмент search_knowledge (ДЗ2 knowledge.py); додано три документи
   для підтримки: повернення коштів, служба підтримки, акаунт.
3. Захисні механізми ReAct-циклу (ДЗ1 safety.py): max_steps, timeout, LoopDetector.
"""

import hashlib
import json
import math
import re
import time
from datetime import date
from functools import cache
from pathlib import Path
from typing import TypedDict

import chromadb
import numpy as np
from chromadb.api.types import Metadata, Where
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import find_dotenv, load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

load_dotenv(find_dotenv(usecwd=True))  # OPENAI_API_KEY з .env — потрібен для ембедингів бази правил


# ═════════════════════════════════════════════════════════════════
# 1. Tools бронювання готелів (ДЗ1 / ДЗ2 tools.py)
# ═════════════════════════════════════════════════════════════════
# ── Mock-база готелів ────────────────────────────────────────────
# price — ціна номера за ніч (грн); max_guests — місткість номера; rooms_left — вільні номери;
# breakfast — ціна сніданку за особу/день (None — сніданок не надається).
class Hotel(TypedDict):
    name: str
    city: str
    stars: int
    rating: float
    price: int
    max_guests: int
    rooms_left: int
    breakfast: int | None
    address: str
    center_km: float
    amenities: list[str]
    free_cancellation: bool
    pets: bool


HOTELS: dict[str, Hotel] = {
    "KYV-001": {"name": "Dnipro View Hotel", "city": "Київ", "stars": 4, "rating": 8.9, "price": 3200,
                "max_guests": 2, "rooms_left": 5, "breakfast": 350, "address": "вул. Хрещатик, 12",
                "center_km": 0.5, "amenities": ["Wi-Fi", "спортзал", "паркінг"],
                "free_cancellation": True, "pets": False},
    "KYV-002": {"name": "Podil Boutique", "city": "Київ", "stars": 4, "rating": 9.3, "price": 3800,
                "max_guests": 2, "rooms_left": 2, "breakfast": 300, "address": "вул. Сагайдачного, 25",
                "center_km": 1.8, "amenities": ["Wi-Fi", "бар", "трансфер"],
                "free_cancellation": False, "pets": True},
    "KYV-003": {"name": "Kyiv Budget Inn", "city": "Київ", "stars": 2, "rating": 7.6, "price": 1300,
                "max_guests": 3, "rooms_left": 10, "breakfast": None, "address": "просп. Перемоги, 80",
                "center_km": 6.0, "amenities": ["Wi-Fi"], "free_cancellation": True, "pets": False},
    "LVI-001": {"name": "Rynok Square Hotel", "city": "Львів", "stars": 4, "rating": 9.1, "price": 2900,
                "max_guests": 2, "rooms_left": 3, "breakfast": 280, "address": "пл. Ринок, 7",
                "center_km": 0.1, "amenities": ["Wi-Fi", "ресторан", "кав'ярня"],
                "free_cancellation": True, "pets": False},
    "LVI-002": {"name": "Lviv Green Garden", "city": "Львів", "stars": 3, "rating": 8.4, "price": 1900,
                "max_guests": 3, "rooms_left": 6, "breakfast": 220, "address": "вул. Личаківська, 40",
                "center_km": 1.5, "amenities": ["Wi-Fi", "сад", "паркінг"],
                "free_cancellation": True, "pets": True},
    "LVI-003": {"name": "Opera Grand", "city": "Львів", "stars": 5, "rating": 9.5, "price": 5200,
                "max_guests": 2, "rooms_left": 0, "breakfast": 450, "address": "просп. Свободи, 28",
                "center_km": 0.4, "amenities": ["Wi-Fi", "SPA", "басейн"],
                "free_cancellation": False, "pets": False},
    "ODS-001": {"name": "Arcadia Beach Resort", "city": "Одеса", "stars": 4, "rating": 8.7, "price": 3500,
                "max_guests": 3, "rooms_left": 4, "breakfast": 400, "address": "Генуезька вул., 24",
                "center_km": 6.5, "amenities": ["пляж", "басейн", "Wi-Fi"],
                "free_cancellation": True, "pets": False},
    "ODS-002": {"name": "Deribasivska Residence", "city": "Одеса", "stars": 3, "rating": 8.1, "price": 2100,
                "max_guests": 2, "rooms_left": 8, "breakfast": 250, "address": "вул. Дерибасівська, 15",
                "center_km": 0.2, "amenities": ["Wi-Fi", "кухня"], "free_cancellation": True, "pets": True},
    "ODS-003": {"name": "Black Sea Hostel", "city": "Одеса", "stars": 1, "rating": 7.2, "price": 700,
                "max_guests": 4, "rooms_left": 12, "breakfast": None, "address": "вул. Пушкінська, 50",
                "center_km": 1.0, "amenities": ["Wi-Fi", "спільна кухня"],
                "free_cancellation": False, "pets": False},
}

# Назви міст, які розуміє пошук (укр/англ) → канонічна назва (як у HOTELS і в усіх виходах tools)
CITY_ALIASES = {"kyiv": "Київ", "kiev": "Київ", "київ": "Київ", "києві": "Київ",
                "lviv": "Львів", "львів": "Львів", "львові": "Львів",
                "odesa": "Одеса", "odessa": "Одеса", "одеса": "Одеса", "одесі": "Одеса"}

TOURIST_TAX = 50   # туристичний збір, грн за особу за ніч (mock)
MAX_NIGHTS = 30
MAX_GUESTS = 8
MAX_RATING = 10        # шкала рейтингу гостей: 0–MAX_RATING
FREE_CANCEL_HOURS = 48  # безкоштовне скасування — не пізніше ніж за стільки годин до заїзду
BOOKINGS: dict[str, dict] = {}  # підтверджені бронювання (in-memory)


def rooms_needed(hotel: Hotel, guests: int) -> int:
    return math.ceil(guests / hotel["max_guests"])


def has_rooms(hotel_id: str, guests: int) -> bool:
    """Чи вистачить вільних номерів — спільна перевірка для book_hotel і вузла підтвердження (hitl.py)."""
    h = HOTELS[hotel_id]
    return h["rooms_left"] >= rooms_needed(h, guests)


def cancellation(h: Hotel) -> str:
    return f"безкоштовне до {FREE_CANCEL_HOURS} год до заїзду" if h["free_cancellation"] else "без повернення коштів"


def doc_vars(**values):
    """Підставляє константи коду в docstring tool: опис для LLM не розходиться з реальними лімітами.

    Ставиться під @tool — той читає docstring уже з підставленими значеннями."""
    def apply(fn):
        fn.__doc__ = fn.__doc__.format(**values)
        return fn
    return apply


DOC_LIMITS = {"max_nights": MAX_NIGHTS, "max_guests": MAX_GUESTS, "tax": TOURIST_TAX, "cancel_hours": FREE_CANCEL_HOURS}


def check_hotel_id(v: str) -> str:
    code = v.strip().upper()
    if code not in HOTELS:
        raise ValueError(f'Готель "{v}" не знайдено. ID має формат KYV-001 — візьміть його з результатів search_hotels')
    return code


# ── Спільна схема дат і гостей (успадковують інші схеми) ─────────
class StayInput(BaseModel):
    """Дати проживання і кількість гостей."""

    model_config = ConfigDict(str_strip_whitespace=True)

    check_in: date = Field(description="Дата заїзду у форматі YYYY-MM-DD, не раніше сьогодні")
    check_out: date = Field(
        description=f"Дата виїзду у форматі YYYY-MM-DD, пізніше за check_in (макс. {MAX_NIGHTS} ночей)")
    guests: int = Field(default=2, description=f"Кількість гостей (1–{MAX_GUESTS})")

    @field_validator("check_in")
    @classmethod
    def check_in_not_past(cls, v: date) -> date:
        if v < date.today():
            raise ValueError(f"Дата заїзду {v} уже минула (сьогодні {date.today()})")
        return v

    @field_validator("check_out")
    @classmethod
    def check_out_after_check_in(cls, v: date, info: ValidationInfo) -> date:
        check_in = info.data.get("check_in")  # відсутня, якщо check_in не пройшла валідацію
        if check_in and v <= check_in:
            raise ValueError("Дата виїзду має бути пізніше за дату заїзду")
        if check_in and (v - check_in).days > MAX_NIGHTS:
            raise ValueError(f"Максимальний строк проживання — {MAX_NIGHTS} ночей")
        return v

    @field_validator("guests")
    @classmethod
    def guests_range(cls, v: int) -> int:
        if not 1 <= v <= MAX_GUESTS:
            raise ValueError(f"Кількість гостей має бути від 1 до {MAX_GUESTS}")
        return v


# ── Tool 1: пошук готелів ────────────────────────────────────────
class SearchHotelsInput(StayInput):
    """Параметри пошуку готелів."""

    city: str = Field(description='Місто: "Київ", "Львів" або "Одеса" (можна англійською: "Kyiv", "Lviv", "Odesa")')
    max_price_per_night: float | None = Field(default=None, description="Макс. ціна номера за ніч, грн (необов'язково)")
    min_rating: float | None = Field(
        default=None, description=f"Мінімальний рейтинг гостей від 0 до {MAX_RATING} (необов'язково)")

    @field_validator("city")
    @classmethod
    def city_supported(cls, v: str) -> str:
        city = CITY_ALIASES.get(v.lower())
        if not city:
            raise ValueError(f'Місто "{v}" не підтримується. Доступні: Київ, Львів, Одеса')
        return city

    @field_validator("max_price_per_night")
    @classmethod
    def price_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("Максимальна ціна має бути більшою за 0")
        return v

    @field_validator("min_rating")
    @classmethod
    def rating_range(cls, v: float | None) -> float | None:
        if v is not None and not 0 <= v <= MAX_RATING:
            raise ValueError(f"Рейтинг має бути від 0 до {MAX_RATING}")
        return v


@tool(args_schema=SearchHotelsInput)
@doc_vars(**DOC_LIMITS)
def search_hotels(check_in: date, check_out: date, city: str, guests: int = 2,
                  max_price_per_night: float | None = None, min_rating: float | None = None) -> str:
    """Шукає готелі з вільними номерами в Києві, Львові або Одесі на задані дати.

    Коли використовувати:
    - перший крок, якщо користувач шукає житло або хоче бронювати, але hotel_id ще невідомий;
    - щоб порівняти готелі одного міста за ціною та рейтингом.

    Коли НЕ використовувати:
    - hotel_id відомий, а потрібні умови (скасування, тварини, сніданок) → get_hotel_details;
    - потрібна повна сума зі сніданком і збором → calculate_total_price;
    - місто не Київ/Львів/Одеса → не викликай; скажи, що це місто не підтримується (лише Київ, Львів, Одеса).

    Обмеження:
    - дати YYYY-MM-DD, без часу й часового поясу («сьогодні» — локальна дата сервера);
      заїзд не в минулому, до {max_nights} ночей, 1–{max_guests} гостей;
    - ціни в грн за номер за ніч, без сніданку й збору; «за N ноч.» = ціна × ночі × кількість номерів;
    - кілька номерів, якщо гостей більше за місткість; готелі без вільних номерів не показано; сортування за рейтингом.

    Помилки:
    - «не підтримується» (місто) — НЕ retryable: запропонуй Київ, Львів або Одесу;
    - помилки дат («уже минула», «пізніше за дату заїзду», «{max_nights} ночей») — retryable після виправлення дат;
    - «немає готелів за цими фільтрами» — не помилка: повідом і запропонуй послабити фільтри.
    """
    nights = (check_out - check_in).days
    header = f"Готелі — {city}, {check_in} – {check_out} ({nights} ноч.), гостей: {guests}"
    lines = []
    for hid, h in sorted(HOTELS.items(), key=lambda kv: -kv[1]["rating"]):
        rooms = rooms_needed(h, guests)
        if (h["city"] != city or h["rooms_left"] < rooms
                or (max_price_per_night and h["price"] > max_price_per_night)
                or (min_rating and h["rating"] < min_rating)):
            continue
        lines.append(f"- {hid} {h['name']} | {h['stars']}★ | рейтинг {h['rating']} | {h['price']} грн/ніч за номер | "
                     f"номерів потрібно: {rooms} | за {nights} ноч.: {h['price'] * nights * rooms} грн | "
                     f"{h['center_km']} км від центру")
    if not lines:
        return f"{header}: немає готелів за цими фільтрами."
    return f"{header} (ціни без сніданку й туристичного збору):\n" + "\n".join(lines)


# ── Tool 2: деталі готелю ────────────────────────────────────────
class HotelDetailsInput(BaseModel):
    """Параметри запиту деталей готелю."""

    hotel_id: str = Field(description='ID готелю з результатів search_hotels, напр. "KYV-001"')

    @field_validator("hotel_id")
    @classmethod
    def hotel_exists(cls, v: str) -> str:
        return check_hotel_id(v)


@tool(args_schema=HotelDetailsInput)
@doc_vars(**DOC_LIMITS)
def get_hotel_details(hotel_id: str) -> str:
    """Повертає факти про один готель: адресу, зручності, сніданок, тварин, тариф скасування, місткість номера,
    а також теми, де в готелю свої правила проживання («Особливі правила готелю»).

    Коли використовувати:
    - користувач питає про конкретний готель (відомий hotel_id);
    - треба перевірити умову, якої немає в search_hotels: скасування, тварини, ціна сніданку.

    Коли НЕ використовувати:
    - щоб знайти готелі чи перевірити наявність на дати → search_hotels (деталі від дат не залежать);
    - щоб порахувати вартість → calculate_total_price;
    - умови з правил готелю (вага й доплата за тварин, паркінг, час заїзду, депозит) → search_knowledge з hotel_id
      і topics із «Особливих правил готелю»; тут лише чи дозволено, а не на яких умовах;
    - повторно для того самого hotel_id — дані статичні.

    Обмеження:
    - hotel_id у форматі KYV-001 / LVI-002 / ODS-003 (регістр і пробіли не важливі);
    - сніданок — грн за особу за день; безкоштовне скасування — до {cancel_hours} год до заїзду;
    - «вільних номерів» — загальна кількість, не на конкретні дати.

    Помилки:
    - «не знайдено» (готель) — НЕ retryable з тим самим ID: не вгадуй ID, візьми його з search_hotels
      або скажи користувачу, що такого готелю немає.
    """
    h = HOTELS[hotel_id]
    breakfast = f"{h['breakfast']} грн/особа/день" if h["breakfast"] else "не надається"
    return (
        f"{hotel_id} {h['name']} ({h['stars']}★, рейтинг {h['rating']}), {h['city']}, {h['address']}, "
        f"{h['center_km']} км від центру. Зручності: {', '.join(h['amenities'])}. Сніданок: {breakfast}. "
        f"Тварини: {'дозволені' if h['pets'] else 'заборонені (окрім собак-поводирів)'}. "
        f"Скасування: {cancellation(h)}. "
        f"Номер до {h['max_guests']} гостей, вільних номерів: {h['rooms_left']}."
        f"{policy_topics(hotel_id)}"
    )


def policy_topics(hotel_id: str) -> str:
    """Рядок картки з темами, де в готелю свої правила (самі правила — у search_knowledge)."""
    topics = hotel_policy_topics(hotel_id)
    return f" Особливі правила готелю (search_knowledge з hotel_id): {', '.join(topics)}." if topics else ""


# ── Tool 3: розрахунок вартості ──────────────────────────────────
class PriceInput(StayInput):
    """Параметри розрахунку вартості проживання."""

    hotel_id: str = Field(description='ID готелю, напр. "KYV-001"')
    breakfast: bool = Field(default=False, description="True — додати сніданок для всіх гостей щоранку (ночі × гості)")

    @field_validator("hotel_id")
    @classmethod
    def hotel_exists(cls, v: str) -> str:
        return check_hotel_id(v)


def price_breakdown(hotel_id: str, check_in: date, check_out: date, guests: int, breakfast: bool) -> dict:
    """Спільний розрахунок вартості для calculate_total_price, book_hotel і запиту підтвердження (hitl.py)."""
    h = HOTELS[hotel_id]
    nights = (check_out - check_in).days
    rooms = rooms_needed(h, guests)
    room_cost = h["price"] * nights * rooms
    breakfast_cost = h["breakfast"] * guests * nights if breakfast and h["breakfast"] else 0
    tax = TOURIST_TAX * guests * nights
    return {"nights": nights, "rooms": rooms, "room_cost": room_cost, "breakfast_cost": breakfast_cost,
            "tax": tax, "total": room_cost + breakfast_cost + tax,
            "breakfast_note": " (сніданок у цьому готелі не надається)" if breakfast and not h["breakfast"] else ""}


@tool(args_schema=PriceInput)
@doc_vars(**DOC_LIMITS)
def calculate_total_price(hotel_id: str, check_in: date, check_out: date, guests: int = 2,
                          breakfast: bool = False) -> str:
    """Рахує вартість проживання в одному готелі: номери + сніданки + туристичний збір.

    Коли використовувати:
    - користувач питає «скільки коштуватиме», «яка повна ціна»;
    - перед бронюванням, щоб назвати підсумкову суму;
    - щоб порівняти реальні суми готелів, коли групі потрібно кілька номерів.

    Коли НЕ використовувати:
    - для пошуку готелів → search_hotels (ціна за ніч уже є там);
    - після book_hotel — сума вже є в підтвердженні бронювання.

    Обмеження:
    - суми в грн; номери = ціна за ніч × ночі × кількість номерів;
    - сніданок = ціна × гості × ночі (лише якщо breakfast=True і готель його надає); збір {tax} грн/особа/ніч;
    - НЕ входять додаткові послуги й доплати (тварини, ранній заїзд / пізній виїзд, паркінг, трансфер тощо)
      і депозит — їх розмір дає search_knowledge з hotel_id (правила готелю, а де їх немає — загальні);
      називай їх окремо від суми;
    - наявність номерів НЕ перевіряє; дати й гості — як у search_hotels (YYYY-MM-DD, до {max_nights} ночей,
      1–{max_guests} гостей).

    Помилки:
    - «не знайдено» (готель) — НЕ retryable з тим самим ID (див. get_hotel_details);
    - помилки дат — retryable після виправлення;
    - «сніданок у цьому готелі не надається» — не помилка: сума без сніданку, повідом користувача.
    """
    p = price_breakdown(hotel_id, check_in, check_out, guests, breakfast)
    return (
        f"{hotel_id} {HOTELS[hotel_id]['name']}, {check_in} – {check_out} ({p['nights']} ноч.), гостей: {guests}: "
        f"номери ({p['rooms']} шт.) {p['room_cost']} грн + сніданки {p['breakfast_cost']} грн{p['breakfast_note']} "
        f"+ туристичний збір {p['tax']} грн = РАЗОМ {p['total']} грн"
    )


def booking_summary(hotel_id: str, check_in: date, check_out: date, guests: int, breakfast: bool,
                    guest_name: str, email: str) -> str:
    """Опис бронювання одним форматом для запиту підтвердження (hitl.py) і відповіді book_hotel."""
    h = HOTELS[hotel_id]
    p = price_breakdown(hotel_id, check_in, check_out, guests, breakfast)
    return (f"{hotel_id} {h['name']} ({h['city']}), {check_in} – {check_out} ({p['nights']} ноч.), "
            f"гостей: {guests}, номерів: {p['rooms']}, сніданок: {'так' if breakfast and h['breakfast'] else 'ні'}, "
            f"гість: {guest_name} <{email}>, до сплати {p['total']} грн, скасування: {cancellation(h)}")


# ── Tool 4: бронювання ───────────────────────────────────────────
class BookHotelInput(PriceInput):
    """Параметри бронювання (дати, гості, готель, сніданок + дані гостя)."""

    guest_name: str = Field(description="Ім'я та прізвище гостя, на кого бронювати (напр. \"Іван Петренко\")")
    email: str = Field(description="Email гостя для підтвердження бронювання")

    @field_validator("guest_name")
    @classmethod
    def name_valid(cls, v: str) -> str:
        if len(v.split()) < 2 or any(ch.isdigit() for ch in v):
            raise ValueError("Вкажіть ім'я та прізвище гостя (без цифр), напр. \"Іван Петренко\"")
        return v

    @field_validator("email")
    @classmethod
    def email_valid(cls, v: str) -> str:
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", v):
            raise ValueError(f'Некоректний email "{v}". Очікується формат name@example.com')
        return v.lower()


@tool(args_schema=BookHotelInput)
def book_hotel(hotel_id: str, check_in: date, check_out: date, guest_name: str, email: str,
               guests: int = 2, breakfast: bool = False) -> str:
    """Бронює номер(и) в готелі й повертає код підтвердження BK-XXXXXX і суму до сплати (РИЗИКОВА ДІЯ).

    Коли використовувати:
    - користувач явно попросив забронювати і назвав ім'я, прізвище та email гостя;
    - останнім кроком, після вибору готелю (search_hotels) і, за потреби, перевірки умов і ціни.

    Коли НЕ використовувати:
    - користувач лише питає про готелі, ціни чи умови;
    - бракує імені або email — не вигадуй їх, попроси користувача;
    - скасування чи зміна бронювання — такого tool немає: правила дає search_knowledge, оформлює рецепція.

    Обмеження:
    - guest_name — ім'я та прізвище без цифр; email у форматі name@example.com;
    - дати й гості — як у search_hotels; сума рахується так само, як у calculate_total_price;
    - підтвердження людини (approve / reject / edit) граф запитує автоматично перед виконанням — не питай його сам;
    - той самий запит повертає той самий код (дубль не створюється), будь-яка зміна аргументів — новий код.

    Помилки:
    - «Оператор ВІДХИЛИВ» — НЕ retryable: не повторюй виклик, повідом користувачу причину;
    - помилка імені чи email — retryable, лише якщо правильні дані є в запиті користувача, інакше спитай його;
    - «Бронювання неможливе» (немає номерів) — НЕ retryable для цього готелю: запропонуй інший з search_hotels;
    - помилки дат — retryable після виправлення.
    """
    h = HOTELS[hotel_id]
    p = price_breakdown(hotel_id, check_in, check_out, guests, breakfast)
    if not has_rooms(hotel_id, guests):
        return (f"Бронювання неможливе: у {hotel_id} {h['name']} недостатньо вільних номерів "
                f"(вільних: {h['rooms_left']}, потрібно: {p['rooms']}).")
    # Детермінований код: однакові дані → той самий код (повторний виклик не створює дубль)
    key = f"{hotel_id}{check_in}{check_out}{guests}{breakfast}{guest_name}{email}"
    code = "BK-" + hashlib.md5(key.encode()).hexdigest()[:6].upper()
    # Обмеження: mock-бронювання не зменшує rooms_left — доступність статична, щоб тести були відтворюваними
    BOOKINGS[code] = {"hotel_id": hotel_id, "check_in": str(check_in), "check_out": str(check_out),
                      "guests": guests, "guest_name": guest_name, "email": email, "total": p["total"]}
    summary = booking_summary(hotel_id, check_in, check_out, guests, breakfast, guest_name, email)
    return f"Бронювання підтверджено! Код: {code}. {summary}. Підтвердження надіслано на {email}."


TOOLS = [search_hotels, get_hotel_details, calculate_total_price, book_hotel]


# ═════════════════════════════════════════════════════════════════
# 2. База правил проживання (ChromaDB) і RAG-інструмент search_knowledge (ДЗ2 knowledge.py)
# ═════════════════════════════════════════════════════════════════
# Як база масштабується на тисячі готелів:
# - документ = одна тема правил (заселення, тварини, паркінг…) одного готелю або всієї мережі;
# - метадані {title, hotel_id, city, topic}; hotel_id = "ALL" — загальні правила мережі;
# - фільтр за метаданими звужує пошук до правил одного готелю й загальних;
# - правило готелю на тему замінює загальне правило тієї ж теми;
# - кількість результатів динамічна: з topics — правила всіх названих тем; без topics — семантичний пошук:
#   усе, що близьке за релевантністю до найкращого, але не більше MAX_RESULTS.
DB_PATH = Path(__file__).parent / "chroma_db"  # PersistentClient: ембединги зберігаються між запусками
COLLECTION = "hotel_knowledge"
# Дефолтна all-MiniLM-L6-v2 навчена на англійській: на 11 українських запитах лише 3 правильні документи на 1-му місці.
# text-embedding-3-large знайшла правильний документ першим у 14 з 15 запитів (small — 9 з 15).
# Ключ той самий, що й для LLM.
EMBEDDING_MODEL = "text-embedding-3-large"
NETWORK = "ALL"          # hotel_id і city у метаданих загальних правил мережі
MIN_QUERY_LEN = 3
MAX_RESULTS = 5          # стеля динамічної кількості результатів
# Поріг для пошуку без topics, відкалібровано в ДЗ2 на 27 розмічених запитах: точність 0.82, повнота 0.90
MIN_RELEVANCE = 0.35     # нижче — документ не відповідає на питання
RELEVANCE_MARGIN = 0.1   # повертаємо все, що не гірше за найкращий результат більше ніж на цю величину

# Теми правил: однакові для мережі й готелів — за ними правило готелю перекриває загальне
TOPICS: dict[str, str] = {
    "заселення": "час заїзду й виїзду, ранній заїзд, камера схову",
    "документи": "паспорт, іноземці, діти",
    "скасування": "тарифи, штрафи, зміна дат",
    "тварини": "чи можна, вага, доплата, ветпаспорт, собаки-поводирі",
    "збір": "туристичний збір і пільги",
    "оплата": "коли й чим платити, картка-гарантія",
    "депозит": "розмір і спосіб",
    "безпека": "повітряні тривоги, укриття",
    "відключення": "світло, Wi-Fi і гаряча вода під час відключень",
    "транспорт": "як дістатися між містами й від вокзалу",
    "трансфер": "трансфер від готелю",
    "харчування": "сніданки, ланч-бокс, алергії",
    "діти": "дитячі ліжечка, місткість номера",
    "місто": "поради щодо міста",
    "паркінг": "паркування авто",
    "зручності": "SPA, басейн, пляж, спортзал, кухня, ліфт",
    "розпорядок": "тиша, куріння, прибирання, рушники",
    # теми служби підтримки (додано в ДЗ3)
    "повернення": "строки й правила повернення коштів, невикористані ночі, подвійне списання",
    "підтримка": "канали зв'язку, час відповіді, ескалація звернень",
    "акаунт": "вхід, пароль, лист-підтвердження бронювання",
}

# Загальні правила мережі: id → (тема, назва, текст)
DOCUMENTS: dict[str, tuple[str, str, str]] = {
    "checkin-times": ("заселення", "Час заїзду та виїзду",
        "Заселення в готелях мережі — з 14:00, виселення — до 12:00, якщо правила готелю не встановлюють інший "
        "час. Ранній заїзд (з 08:00) або пізній виїзд (до 18:00) можливі за наявності вільних номерів і коштують "
        "50% ціни ночі. Про ранній заїзд варто попередити рецепцію щонайменше за добу. Багаж можна безкоштовно "
        "залишити в камері схову до заселення або після виселення."),
    "documents": ("документи", "Документи для заселення",
        "Для заселення потрібен паспорт громадянина України (книжечка або ID-картка), закордонний паспорт чи посвідка "
        "на проживання. Іноземці заселяються за закордонним паспортом, рецепція реєструє їх протягом доби. Діти до "
        "14 років заселяються зі свідоцтвом про народження в супроводі батьків. Неповнолітні без батьків — лише "
        "з нотаріально засвідченою згодою одного з батьків."),
    "cancellation": ("скасування", "Скасування та зміна бронювання",
        "Чи повернуть гроші при скасуванні, залежить від тарифу готелю. Тариф з безкоштовним скасуванням дозволяє "
        f"скасувати бронювання без штрафу не пізніше ніж за {FREE_CANCEL_HOURS} год до заїзду; пізніше або при "
        "незаїзді з картки-гарантії списується вартість першої ночі. Тариф без повернення коштів не повертається, "
        "але дати можна один раз змінити з доплатою 10%. Скасування чи зміну оформлює рецепція готелю за кодом "
        "бронювання BK-XXXXXX і email, вказаним при бронюванні."),
    "pets": ("тварини", "Проживання з тваринами",
        "У готелях, де дозволено тварин, стандартно можна жити з однією собакою чи кішкою вагою до 10 кг, якщо "
        "правила готелю не встановлюють інше. Стандартна доплата — 300 грн за ніч, при заселенні потрібен "
        "ветеринарний паспорт з відміткою про щеплення від сказу. Тварину не можна залишати в номері саму без "
        "переноски чи приводити до ресторану. Собаки-поводирі допускаються в будь-який готель безкоштовно, без "
        "обмежень за вагою."),
    "tourist-tax": ("збір", "Туристичний збір",
        f"Туристичний збір — {TOURIST_TAX} грн за кожного гостя за кожну ніч; його включено в повну вартість при "
        "розрахунку й бронюванні, а ціни в пошуку готелів — без збору. Від збору звільнені діти до 18 років, люди "
        "з інвалідністю та ветерани війни. Пільгу застосовує рецепція при заселенні за підтвердним документом, "
        "тож фактична сума може бути меншою, а вже сплачену різницю повертають."),
    "payment": ("оплата", "Оплата проживання",
        "У листі-підтвердженні бронювання є посилання, щоб додати картку-гарантію; тариф без повернення коштів "
        "оплачується за цим посиланням протягом доби, решта — при заселенні. Можна платити картками Visa і "
        "Mastercard, через Apple Pay, Google Pay або готівкою в гривнях. Юридичні особи можуть оплатити за "
        "рахунком."),
    "deposit": ("депозит", "Депозит",
        "Стандартний депозит — 500 грн за номер: блокується на картці при заселенні й повертається при виселенні. "
        "Окремі готелі мають свій розмір чи спосіб внесення депозиту."),
    "air-raid-safety": ("безпека", "Безпека та повітряні тривоги",
        "Під час повітряної тривоги персонал оповіщає гостей, а схема шляху до укриття є в кожному номері. Готелі "
        "в Києві та Львові мають власні укриття в підземних приміщеннях, в Одесі — партнерське укриття не далі "
        "ніж за 200 м."),
    "power": ("відключення", "Відключення світла",
        "Усі готелі мають генератори та Starlink, тож світло, Wi-Fi і гаряча вода працюють і під час відключень. "
        "Там, де є ліфти, під час відключень вони працюють від генератора."),
    "transport": ("транспорт", "Як дістатися",
        "Пасажирські аеропорти в Україні зараз закриті, тож між містами найзручніше їхати потягами Укрзалізниці. "
        "Інтерсіті Київ–Львів їде близько 5 годин, Київ–Одеса — близько 7 годин; квитки продають за 60 днів "
        "у застосунку «Укрзалізниця». Від вокзалу до центру можна доїхати таксі за 150–300 грн або міським "
        "транспортом."),
    "breakfast": ("харчування", "Сніданки та харчування",
        "Сніданок є не в усіх готелях мережі: чи він є і скільки коштує, показують дані готелю. Де він є — "
        "шведський стіл з 07:00 до 10:30, у вихідні до 11:00; його можна додати до бронювання або оплатити на "
        "місці, а гостям з раннім виїздом напередодні готують ланч-бокс. Є вегетаріанські й безглютенові "
        "страви, про алергії краще повідомити рецепцію заздалегідь."),
    "children": ("діти", "Діти та додаткові ліжка",
        "Діти будь-якого віку, зокрема немовлята, враховуються в кількості гостей номера. Дитяче ліжечко для дітей "
        "до 3 років надається безкоштовно за запитом, але їх кількість обмежена, тож краще попередити заздалегідь. "
        "Додаткові ліжка в номери не ставлять: якщо гостей більше, ніж місткість номера, бронюється кілька номерів."),
    "city-tips": ("місто", "Поради щодо міст",
        "У Львові історичний центр біля площі Ринок — пішохідна зона, паркування біля готелів у центрі обмежене, "
        "тож краще пересуватися пішки або трамваєм. В Одесі пляжний сезон триває з червня по вересень, "
        "найпопулярніший пляжний район — Аркадія. У Києві більшість визначних місць — між Хрещатиком і Подолом, "
        "зручно їздити метро."),
    # ── документи служби підтримки (додано в ДЗ3) ──
    "refunds": ("повернення", "Повернення коштів",
        "Повернення коштів оформлює служба підтримки за кодом бронювання, гроші надходять на ту саму картку за "
        "3–5 банківських днів. За тарифом з безкоштовним скасуванням повертається вся сума, якщо бронювання "
        f"скасовано не пізніше ніж за {FREE_CANCEL_HOURS} год до заїзду; пізніше утримується вартість першої "
        "ночі. За тарифом без повернення коштів гроші не повертаються; виняток (хвороба, форс-мажор) погоджує "
        "старший оператор. Якщо гість виїхав раніше, невикористані ночі повертаються лише за тарифом з "
        "безкоштовним скасуванням і якщо рецепцію попереджено щонайменше за добу. Зайве (подвійне) списання "
        "повертається повністю незалежно від тарифу."),
    "support": ("підтримка", "Служба підтримки",
        "Підтримка працює цілодобово в чаті на сайті та електронною поштою. Час першої відповіді залежить від "
        "рівня клієнта: Gold — до 1 години, Silver — до 4 годин, Standard — до 24 годин. Кожне звернення отримує "
        "номер TKT-NNN, за яким можна дізнатися статус. Якщо звернення не розв'язано за 3 дні, його передають "
        "старшому оператору. Операції з грошима й закриття звернень виконує оператор, а не автоматична система."),
    "account": ("акаунт", "Акаунт і лист-підтвердження",
        "Лист-підтвердження з кодом бронювання BK-XXXXXX надходить на email протягом 10 хвилин після оплати. Якщо "
        "листа немає — перевірте спам або надішліть його повторно: Профіль → Мої бронювання → Надіслати "
        "підтвердження. Якщо в адресі була помилка, підтримка виправить email за кодом бронювання. Пароль "
        "скидається на сторінці входу через «Забули пароль?»: посилання надходить на email і діє 30 хвилин. "
        "Після зміни пароля варто вийти на всіх пристроях у розділі Профіль → Безпека."),
}

NO_PETS = "Тварини не допускаються, окрім собак-поводирів — вони проживають безкоштовно."
PET_RULES = ("При заселенні потрібен ветеринарний паспорт з відміткою про щеплення від сказу; тварину не можна "
             "залишати в номері саму без переноски. Собаки-поводирі — безкоштовно й без обмежень за вагою.")
SHELTER = "Під час повітряної тривоги персонал оповіщає гостей, а схема шляху до укриття є в кожному номері."

# Правила готелів: hotel_id → {тема: текст}. Лише те, чого немає в get_hotel_details, і винятки із загальних правил.
# Текст теми — повна політика готелю з цієї теми: у виході search_knowledge він замінює загальне правило.
# Не суперечать HOTELS (тварини, сніданок, зручності) — у ДЗ2 це перевіряли тести бази знань.
HOTEL_RULES: dict[str, dict[str, str]] = {
    "KYV-001": {
        "тварини": NO_PETS,
        "паркінг": "Підземний паркінг — 400 грн за добу, місце варто забронювати через рецепцію заздалегідь.",
        "зручності": "Спортзал працює цілодобово й безкоштовний для гостей.",
        "безпека": f"{SHELTER} Укриття — у підземному паркінгу готелю, вхід з ліфтового холу.",
    },
    "KYV-002": {
        "тварини": f"Можна жити з однією собакою чи кішкою вагою до 20 кг, доплата — 500 грн за ніч. {PET_RULES}",
        "трансфер": "Трансфер від вокзалу — 250 грн в один бік, замовляти за добу.",
        "розпорядок": "Бар працює до 23:00, з 23:00 до 07:00 у готелі тиша.",
        "паркінг": "Власного паркінгу немає, найближча платна стоянка — за 300 м.",
    },
    "KYV-003": {
        "заселення": "Заселення — з 15:00, виселення — до 11:00; ранній заїзд і пізній виїзд не надаються. Багаж "
                     "можна безкоштовно залишити на рецепції до заселення або після виселення.",
        "харчування": "Сніданків немає, поруч є цілодобовий супермаркет.",
        "тварини": NO_PETS,
        "депозит": "Депозит при заселенні — 300 грн готівкою, повертається при виселенні.",
    },
    "LVI-001": {
        "паркінг": "Готель у пішохідній зоні: під'їхати авто можна лише на 15 хвилин для розвантаження, власного "
                   "паркінгу немає, найближча стоянка — за 400 м, 250 грн за добу.",
        "тварини": NO_PETS,
        "зручності": "Будівля — пам'ятка архітектури без ліфта, номери на 2–4 поверхах; сніданок подають у "
                     "ресторані на першому поверсі.",
    },
    "LVI-002": {
        "тварини": "Можна жити з двома собаками чи кішками вагою до 10 кг кожна, доплата — 200 грн за ніч за кожну "
                   f"тварину. Для вигулу є огороджений сад, миски й лежанку видають на рецепції. {PET_RULES}",
        "паркінг": "Паркінг на 15 місць безкоштовний для гостей, без попереднього бронювання.",
    },
    "LVI-003": {
        "заселення": "Заселення — з 15:00, виселення — до 12:00. Ранній заїзд (з 08:00) або пізній виїзд (до 18:00) "
                     "можливі за наявності вільних номерів і коштують 50% ціни ночі; багаж можна безкоштовно "
                     "залишити в камері схову.",
        "зручності": "SPA і басейн працюють з 08:00 до 22:00 і безкоштовні для гостей, діти до 14 років — лише з "
                     "дорослими.",
        "тварини": NO_PETS,
        "розпорядок": "Куріння, зокрема електронних сигарет, заборонене в усій будівлі, штраф — 2000 грн.",
    },
    "ODS-001": {
        "зручності": "Власний пляж працює з червня по вересень, шезлонги й рушники для гостей безкоштовні. "
                     "Відкритий басейн — з травня по вересень, з 08:00 до 20:00.",
        "тварини": NO_PETS,
        "безпека": f"{SHELTER} Укриття — партнерське, у бізнес-центрі за 150 м від готелю.",
    },
    "ODS-002": {
        "тварини": f"Можна жити з однією собакою чи кішкою вагою до 10 кг, доплата — 300 грн за ніч. {PET_RULES}",
        "зручності": "У кожному номері є кухня з посудом.",
        "паркінг": "Готель на пішохідній вулиці, власного паркінгу немає.",
        "розпорядок": "Прибирання номера — раз на 3 дні, рушники міняють щодня за запитом.",
    },
    "ODS-003": {
        "заселення": "Заселення — з 15:00, виселення — до 11:00; ранній заїзд і пізній виїзд не надаються. Багаж "
                     "можна безкоштовно залишити в шафці на рецепції.",
        "харчування": "Сніданків немає, на спільній кухні можна готувати самостійно.",
        "розпорядок": "Постільна білизна входить у вартість, рушник — 50 грн. Тиша — з 23:00 до 08:00.",
        "тварини": NO_PETS,
        "депозит": "Депозит при заселенні — 200 грн готівкою, повертається при виселенні.",
    },
}

# Уся база: id → (текст, метадані). id готельного документа — «{hotel_id}:{тема}»
CORPUS: dict[str, tuple[str, Metadata]] = {
    **{doc_id: (text, {"title": title, "topic": topic, "hotel_id": NETWORK, "city": NETWORK})
       for doc_id, (topic, title, text) in DOCUMENTS.items()},
    **{f"{hid}:{topic}": (text, {"title": f"{hid} {HOTELS[hid]['name']}", "topic": topic, "hotel_id": hid,
                                  "city": HOTELS[hid]["city"]})
       for hid, rules in HOTEL_RULES.items() for topic, text in rules.items()},
}


@cache
def embedder() -> OpenAIEmbeddingFunction:
    return OpenAIEmbeddingFunction(api_key_env_var="OPENAI_API_KEY", model_name=EMBEDDING_MODEL)


@cache
def embed_query(query: str) -> np.ndarray:
    """Нормований ембединг запиту (кеш: той самий запит не рахується вдруге)."""
    vector = np.asarray(embedder()([query])[0], dtype=float)
    return vector / np.linalg.norm(vector)


@cache
def get_collection() -> chromadb.Collection:
    """Колекція ChromaDB, синхронізована з CORPUS (створюється при першому зверненні)."""
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_or_create_collection(
        COLLECTION,
        # ignore — хиба типів Chroma: текстова EmbeddingFunction[Documents] коректна, але анотація
        # чекає EmbeddingFunction[Embeddable] (текст | зображення)
        embedding_function=embedder(),  # type: ignore[arg-type]
        configuration={"hnsw": {"space": "cosine"}},  # косинусна відстань: 0 — ідентичні, 2 — протилежні
    )
    # Ембединги рахуємо лише для нових або змінених документів (текст чи метадані), а не при кожному запуску
    existing = collection.get(include=["documents", "metadatas"])
    stored = dict(zip(existing["ids"], zip(existing["documents"] or [], existing["metadatas"] or [])))
    changed = [doc_id for doc_id, entry in CORPUS.items() if stored.get(doc_id) != entry]
    if changed:
        collection.upsert(ids=changed, documents=[CORPUS[i][0] for i in changed],
                          metadatas=[CORPUS[i][1] for i in changed])
    stale = [doc_id for doc_id in stored if doc_id not in CORPUS]
    if stale:  # документ прибрали з корпусу — прибираємо й з бази, інакше фільтр і далі його знаходив би
        collection.delete(ids=stale)
    return collection


def hotel_policy_topics(hotel_id: str) -> list[str]:
    """Теми, де в готелю свої правила, — для картки get_hotel_details."""
    return list(HOTEL_RULES.get(hotel_id, {}))


class KnowledgeQuery(BaseModel):
    """Параметри пошуку правил проживання."""

    query: str = Field(min_length=MIN_QUERY_LEN,
                       description="Питання українською, напр. «чи можна з собакою і скільки це коштує»")
    hotel_id: str | None = Field(default=None, description="ID готелю (напр. LVI-002) — для правил конкретного "
                                                           "готелю; без нього — лише загальні правила мережі")
    topics: list[str] | None = Field(default=None, max_length=MAX_RESULTS,
                                     description=f"Теми питання (1–{MAX_RESULTS}): {', '.join(TOPICS)}. Повертаються "
                                                 "правила всіх названих тем — точніше, ніж пошук лише за текстом")

    @field_validator("hotel_id")
    @classmethod
    def known_hotel(cls, v: str | None) -> str | None:
        return None if v is None else check_hotel_id(v)

    @field_validator("topics")
    @classmethod
    def known_topics(cls, v: list[str] | None) -> list[str] | None:
        if not v:
            return None
        topics = list(dict.fromkeys(t.strip().lower() for t in v))
        if unknown := [t for t in topics if t not in TOPICS]:
            raise ValueError(f"Невідомі теми: {', '.join(unknown)}. Доступні: {', '.join(TOPICS)}")
        return topics


def label(meta: Metadata) -> str:
    """Підпис документа у виході: чиє це правило і з якої теми."""
    owner = "Правила мережі" if meta["hotel_id"] == NETWORK else f"Правила готелю {meta['title']}"
    return f"{owner} · {meta['topic']}"


Hit = tuple[float, str, Metadata]  # (релевантність 0–1, текст, метадані)


def rank(query: str, hotel_id: str | None = None, topics: list[str] | None = None) -> list[Hit]:
    """Фільтр за метаданими + ранжування + перекриття за темою. Без порогу: його застосовує select()."""
    where: Where = {"hotel_id": {"$in": [hotel_id, NETWORK]}} if hotel_id else {"hotel_id": NETWORK}
    if topics:
        by_topics: Where = {"topic": {"$in": [*topics]}}
        where = {"$and": [where, by_topics]}
    # Точна косинусна схожість для ВСІХ документів, що пройшли фільтр, а не query() з HNSW: наближений обхід графа
    # з вузьким фільтром (2 документи з 46) інколи не доходить до одного з них — і правило готелю губилося б.
    # ponytail: після фільтра — правила одного готелю + загальні (десятки документів навіть для тисяч готелів);
    # якщо тем на готель стануть сотні — звужувати за topic або брати query() з великим ef_search
    found = get_collection().get(where=where, include=["documents", "metadatas", "embeddings"])
    docs, metas, vectors = found["documents"], found["metadatas"], found["embeddings"]
    if not found["ids"]:
        return []
    assert docs is not None and metas is not None and vectors is not None  # include вище; у типах Chroma — Optional
    matrix = np.asarray(vectors, dtype=float)
    scores = matrix @ embed_query(query) / np.linalg.norm(matrix, axis=1)

    by_topic: dict[str, list[Hit]] = {}
    for doc, meta, score in zip(docs, metas, scores):
        by_topic.setdefault(str(meta["topic"]), []).append((max(0.0, float(score)), doc, meta))
    hits = []
    for group in by_topic.values():
        # Правило готелю замінює загальне правило теми й бере кращу оцінку групи: короткий текст готелю може бути
        # далі від запиту, ніж загальний документ на ту саму тему, але відповідає саме він
        doc, meta = next(((d, m) for _, d, m in group if m["hotel_id"] != NETWORK), group[0][1:])
        hits.append((max(score for score, _, _ in group), doc, meta))
    return sorted(hits, key=lambda h: -h[0])


def select(hits: list[Hit], min_relevance: float = MIN_RELEVANCE, margin: float = RELEVANCE_MARGIN) -> list[Hit]:
    """Динамічна кількість для пошуку без topics: усе ≥ min_relevance і не гірше за найкращий більше ніж на margin."""
    if not hits or hits[0][0] < min_relevance:
        return []
    return [h for h in hits if h[0] >= max(min_relevance, hits[0][0] - margin)][:MAX_RESULTS]


@tool(args_schema=KnowledgeQuery)
@doc_vars(max_results=MAX_RESULTS, min_len=MIN_QUERY_LEN,
          topics="; ".join(f"{t} ({hint})" for t, hint in TOPICS.items()))
def search_knowledge(query: str, hotel_id: str | None = None, topics: list[str] | None = None) -> str:
    """Шукає правила проживання: загальні правила мережі, а з hotel_id — і правила конкретного готелю.

    Теми правил: {topics}.

    Коли використовувати:
    - питання про правила без конкретного готелю («о котрій заселення», «які документи») — без hotel_id:
      відповідають стандартні правила мережі, готель НЕ уточнюй;
    - правила конкретного готелю — з hotel_id: правила цього готелю + загальні, правил інших готелів немає.
      Теми, де в готелю свої правила, перелічує get_hotel_details («Особливі правила готелю»);
    - якщо зрозуміло, яких тем стосується питання, — передай topics (напр. ["заселення", "документи"]): повернуться
      правила саме цих тем. Без topics пошук іде лише за текстом і на коротких питаннях може промахнутися.

    Коли НЕ використовувати:
    - факти про готель (чи дозволені тварини, чи є сніданок і його ціна, тариф скасування) → get_hotel_details;
    - пошук готелів, наявність, ціни → search_hotels; розрахунок → calculate_total_price; бронювання → book_hotel.

    Що повертає:
    - змінну кількість документів (1–{max_results}): з topics — по документу на кожну тему, для якої є правила
      (про теми без правил — окремий рядок); без topics — усе, що близьке за релевантністю до найкращого
      результату (зазвичай 1–2 документи однієї теми);
    - кожен документ з підписом «Правила мережі · тема» або «Правила готелю ID Назва · тема» і релевантністю 0–1;
    - правило готелю на тему замінює загальне правило цієї теми, тож суперечностей у виході немає;
    - якщо релевантних правил немає — так і сказано: не вигадуй відповідь.

    Помилки:
    - запит коротший за {min_len} симв. — retryable: переформулюй повніше;
    - невідомий hotel_id — retryable: візьми ID з результатів search_hotels;
    - невідома тема — retryable: обери з переліку вище або не передавай topics.
    """
    hits = rank(query, hotel_id, topics)
    if not hits:
        return f"Правил на теми {', '.join(topics)} не знайдено." if topics else "Релевантних правил не знайдено."
    if not topics:  # теми задано явно — повертаємо їхні правила без порогу
        if not (selected := select(hits)):
            return f"Релевантних правил не знайдено. Найближче: «{label(hits[0][2])}», релевантність {hits[0][0]:.2f}."
        hits = selected
    found = "\n---\n".join(f"[{label(meta)}] (релевантність {score:.2f}) {doc}"
                            for score, doc, meta in hits[:MAX_RESULTS])
    missing = [t for t in topics or [] if t not in {str(meta["topic"]) for _, _, meta in hits}]
    return found + (f"\n---\nПравил на теми {', '.join(missing)} немає ні в мережі, ні в цього готелю." if missing
                    else "")


# ═════════════════════════════════════════════════════════════════
# 3. Захисні механізми ReAct-циклу: max_steps, timeout, детекція зациклення (ДЗ1 safety.py)
# ═════════════════════════════════════════════════════════════════
# Значення за замовчуванням (можна перевизначити при запуску агента)
MAX_STEPS = 10          # макс. кількість викликів LLM у циклі agent → tools → agent
TIMEOUT_SECONDS = 90    # загальний тайм-аут одного запуску агента
MAX_REPEATS = 3         # стільки однакових tool calls поспіль = зациклення


class LoopDetector:
    """Детекція зациклення: той самий tool з тими самими аргументами N разів поспіль."""

    def __init__(self, max_repeats: int = MAX_REPEATS):
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []

    def check(self, tool_name: str, args: dict) -> bool:
        """Зареєструвати виклик. Повертає True, якщо виявлено зациклення."""
        # sort_keys — щоб {"a":1,"b":2} і {"b":2,"a":1} давали однаковий хеш
        key = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        self.recent_calls.append(hashlib.md5(key.encode()).hexdigest())
        last_n = self.recent_calls[-self.max_repeats:]
        return len(last_n) == self.max_repeats and len(set(last_n)) == 1


class SafetyGuard:
    """Стан захисту для одного запуску агента: лічильник часу + детектор циклів."""

    def __init__(self, max_steps: int = MAX_STEPS, timeout_s: float = TIMEOUT_SECONDS, max_repeats: int = MAX_REPEATS):
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.loop_detector = LoopDetector(max_repeats)
        self.started_at = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.started_at

    def check_limits(self, step: int) -> tuple[str, str] | None:
        """Перевірка перед кожним викликом LLM. Повертає (stop_reason, повідомлення) або None."""
        if step >= self.max_steps:
            return "max_steps", f"Досягнуто ліміт кроків ({self.max_steps}). Виконання зупинено."
        # Обмеження: тайм-аут кооперативний — перевіряється між кроками, тому крок, що вже почався,
        # може перевищити ліміт на час одного запиту до LLM (його обмежує timeout клієнта ChatOpenAI).
        if self.elapsed() > self.timeout_s:
            return "timeout", f"Перевищено тайм-аут ({self.timeout_s} с, минуло {self.elapsed():.1f} с). Виконання зупинено."
        return None

    def check_loop(self, tool_calls: list[dict]) -> str | None:
        """Перевірити нові tool calls. Повертає назву tool, на якому зациклились, або None."""
        for call in tool_calls:
            if self.loop_detector.check(call["name"], call["args"]):
                return call["name"]
        return None


if __name__ == "__main__":  # швидка перевірка бази правил (потрібен OPENAI_API_KEY для ембедингів)
    print(f"Документів у базі: {get_collection().count()}")
    for args in [{"query": "за скільки днів повертаються кошти"},
                 {"query": "чи можна з собакою і скільки це коштує", "hotel_id": "LVI-002"},
                 {"query": "правила", "topics": ["повернення", "скасування"]}]:
        print(f"\n> {args}\n{search_knowledge.invoke(args)}")
