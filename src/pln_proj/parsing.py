from __future__ import annotations

import calendar
from dataclasses import dataclass
import datetime
import re
import unicodedata

MONTH_NAME_TO_NUMBER: dict[str, int] = {
    "janeiro": 1,
    "jan": 1,
    "fevereiro": 2,
    "fev": 2,
    "marco": 3,
    "mar": 3,
    "abril": 4,
    "abr": 4,
    "maio": 5,
    "mai": 5,
    "junho": 6,
    "jun": 6,
    "julho": 7,
    "jul": 7,
    "agosto": 8,
    "ago": 8,
    "setembro": 9,
    "set": 9,
    "outubro": 10,
    "out": 10,
    "novembro": 11,
    "nov": 11,
    "dezembro": 12,
    "dez": 12,
}

WEEKDAY_NAME_TO_NUMBER: dict[str, int] = {
    "segunda": 0,
    "segunda-feira": 0,
    "terca": 1,
    "terca-feira": 1,
    "quarta": 2,
    "quarta-feira": 2,
    "quinta": 3,
    "quinta-feira": 3,
    "sexta": 4,
    "sexta-feira": 4,
    "sabado": 5,
    "domingo": 6,
}

KNOWN_HOLIDAY_HINTS: tuple[str, ...] = (
    "confraternizacao universal",
    "ano novo",
    "reveillon",
    "carnaval",
    "sexta-feira santa",
    "sexta santa",
    "paixao de cristo",
    "pascoa",
    "tiradentes",
    "dia do trabalhador",
    "dia do trabalho",
    "corpus christi",
    "independencia",
    "nossa senhora aparecida",
    "dia das criancas",
    "aparecida",
    "finados",
    "proclamacao da republica",
    "consciencia negra",
    "natal",
)

_FULL_MONTH_NAMES = (
    "janeiro|fevereiro|marco|abril|maio|junho|"
    "julho|agosto|setembro|outubro|novembro|dezembro"
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_BR_DATE_FULL_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
_BR_DATE_SHORT_RE = re.compile(r"(?<![\d/-])\b(\d{1,2})/(\d{1,2})\b(?![\d/-])")
_WRITTEN_DATE_RE = re.compile(
    rf"\b(?:dia\s+)?(\d{{1,2}})(?:o|º|°)?\s+de\s+({_FULL_MONTH_NAMES})(?:\s+de\s+(\d{{4}}))?\b",
    re.IGNORECASE,
)
_DAYS_AHEAD_CALENDAR_RE = re.compile(
    r"\bdaqui\s+a\s+(\d{1,4})\s+dias?(?!\s+ute(?:is|l)|\s+util)\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    r"\b(segunda(?:-feira)?|terca(?:-feira)?|quarta(?:-feira)?|"
    r"quinta(?:-feira)?|sexta(?:-feira)?|sabado|domingo)\b",
    re.IGNORECASE,
)
_BARE_DAY_RE = re.compile(r"\bdia\s+(\d{1,2})\b(?!\s*(?:de\s+[a-z]|/))", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|21\d{2})\b")
_MONTH_ONLY_RE = re.compile(rf"\b({_FULL_MONTH_NAMES})\b", re.IGNORECASE)

_FORECAST_DAYS_RE = re.compile(
    r"\b(?:para\s+(?:os\s+)?)?(?:nos\s+)?(?:proximos?\s+)?(\d{1,2})\s+dias?\b",
    re.IGNORECASE,
)

_BUSINESS_DAYS_COUNT_RE = re.compile(
    r"\b(\d{1,4})\s+dias?\s+ute(?:is|l)\b|\b(\d{1,4})\s+dia\s+util\b",
    re.IGNORECASE,
)

_TEMPORAL_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:para\s+(?:os\s+)?)?(?:nos\s+)?(?:pr[oó]ximos?\s+)?\d{1,2}\s+dias?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|n[ao]\s+|d[eo]\s+)?(?:depois\s+de\s+amanh[ãa]|amanh[ãa]|hoje|ontem|agora)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|n[ao]\s+|d[eo]\s+)?(?:(?:o|a|os|as)\s+)?(?:pr[oó]xim[ao]\s+)?(?:esta|essa|nesta|nessa)?\s*"
        r"(?:fim\s+de\s+semana|final\s+de\s+semana|semana(?:\s+que\s+vem)?|semanal)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|n[ao]\s+)?(?:pr[oó]xim[ao]\s+)?(?:segunda|ter[çc]a|quarta|quinta|sexta)(?:-feira)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|n[ao]\s+)?(?:pr[oó]xim[ao]\s+)?(?:s[áa]bado|domingo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|no\s+dia\s+|dia\s+)?\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|no\s+dia\s+|dia\s+)?\d{4}-\d{1,2}-\d{1,2}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:para\s+|no\s+dia\s+|dia\s+)?\d{1,2}(?:º|°)?\s+de\s+"
        r"(?:janeiro|fevereiro|mar[çc]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)"
        r"(?:\s+de\s+\d{4})?\b",
        re.IGNORECASE,
    ),
)

_CITY_NON_LOCATIONS = frozenset(
    {
        "tempo",
        "o tempo",
        "do tempo",
        "clima",
        "o clima",
        "do clima",
        "chuva",
        "sol",
        "calor",
        "frio",
        "previsao",
        "a previsao",
        "temperatura",
        "a temperatura",
        "agora",
        "hoje",
        "amanha",
        "ontem",
        "semana",
        "a semana",
        "dia",
        "dias",
        "proximos dias",
        "os proximos dias",
        "fim de semana",
        "final de semana",
        "fora",
        "la fora",
        "aqui",
    }
)


def strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(char)
    )


def _safe_date(year: int, month: int, day: int) -> datetime.date | None:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _resolve_day_month_with_rollover(
    day: int,
    month: int,
    reference_date: datetime.date,
    *,
    rollover_past: bool = True,
) -> datetime.date | None:
    candidate = _safe_date(reference_date.year, month, day)
    if candidate is not None and (not rollover_past or candidate >= reference_date):
        return candidate
    if rollover_past:
        for offset in range(1, 5):
            rolled = _safe_date(reference_date.year + offset, month, day)
            if rolled is not None:
                return rolled
    return candidate


def parse_portuguese_date(
    text: str,
    reference_date: datetime.date | None = None,
    *,
    rollover_past: bool = True,
) -> datetime.date | None:
    """Parse a date expression in Portuguese into a `datetime.date`."""
    ref = reference_date or datetime.date.today()
    norm = strip_accents(text)
    if not norm:
        return None

    iso_match = _ISO_DATE_RE.search(norm)
    if iso_match:
        return _safe_date(
            int(iso_match.group(1)),
            int(iso_match.group(2)),
            int(iso_match.group(3)),
        )

    br_full = _BR_DATE_FULL_RE.search(norm)
    if br_full:
        day, month, raw_year = (
            int(br_full.group(1)),
            int(br_full.group(2)),
            int(br_full.group(3)),
        )
        year = 2000 + raw_year if raw_year < 100 else raw_year
        return _safe_date(year, month, day)

    br_short = _BR_DATE_SHORT_RE.search(norm)
    if br_short:
        day, month = int(br_short.group(1)), int(br_short.group(2))
        return _resolve_day_month_with_rollover(day, month, ref, rollover_past=rollover_past)

    written = _WRITTEN_DATE_RE.search(norm)
    if written:
        day = int(written.group(1))
        month = MONTH_NAME_TO_NUMBER[written.group(2).lower()]
        year_str = written.group(3)
        if year_str:
            return _safe_date(int(year_str), month, day)
        return _resolve_day_month_with_rollover(day, month, ref, rollover_past=rollover_past)

    if re.search(r"\bdepois\s+de\s+amanha\b", norm):
        return ref + datetime.timedelta(days=2)
    if re.search(r"\bamanha\b", norm):
        return ref + datetime.timedelta(days=1)
    if re.search(r"\bhoje\b", norm):
        return ref
    if re.search(r"\bontem\b", norm):
        return ref - datetime.timedelta(days=1)

    days_ahead = _DAYS_AHEAD_CALENDAR_RE.search(norm)
    if days_ahead:
        return ref + datetime.timedelta(days=int(days_ahead.group(1)))

    if re.search(r"\b(?:fim|final)\s+do\s+mes\b", norm):
        last_day = calendar.monthrange(ref.year, ref.month)[1]
        return datetime.date(ref.year, ref.month, last_day)
    if re.search(r"\b(?:fim|final)\s+do\s+ano\b", norm):
        return datetime.date(ref.year, 12, 31)

    weekday_match = _WEEKDAY_RE.search(norm)
    if weekday_match:
        target_wd = WEEKDAY_NAME_TO_NUMBER[weekday_match.group(1).lower()]
        delta = (target_wd - ref.weekday()) % 7
        if delta == 0:
            delta = 7
        return ref + datetime.timedelta(days=delta)

    bare_day = _BARE_DAY_RE.search(norm)
    if bare_day:
        day = int(bare_day.group(1))
        if 1 <= day <= 31:
            candidate = _safe_date(ref.year, ref.month, day)
            if candidate is not None and (not rollover_past or candidate >= ref):
                return candidate
            if rollover_past:
                year, month = ref.year, ref.month
                for _ in range(12):
                    month += 1
                    if month > 12:
                        month = 1
                        year += 1
                    next_candidate = _safe_date(year, month, day)
                    if next_candidate is not None:
                        return next_candidate
    return None


@dataclass(frozen=True)
class WeatherParams:
    """Parsed parameters for a weather or forecast request."""

    city: str | None = None
    target_date: datetime.date | None = None
    forecast_days: int | None = None
    is_forecast: bool = False


@dataclass(frozen=True)
class HolidayParams:
    """Parsed parameters for a holiday or bridge ('emenda') request."""

    mode: str = "next"  # "next", "list", "bridges", "check_date", "by_name"
    target_date: datetime.date | None = None
    year: int | None = None
    month: int | None = None
    holiday_name_hint: str | None = None


@dataclass(frozen=True)
class BusinessDaysParams:
    """Parsed parameters for a business-days calculation request."""

    mode: str = "count_until"  # "count_until", "add_days", "check_date", "next_holiday"
    target_date: datetime.date | None = None
    business_days_count: int | None = None
    holiday_name_hint: str | None = None


def _extract_city_from_weather_text(raw: str) -> str | None:
    cleaned = raw.strip(" ?!.,;:")
    for pattern in _TEMPORAL_STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ?!.,;:-")
    if not cleaned:
        return None

    # Prefer explicit location prepositions ("em", "no", "na").
    candidates: list[str] = []
    for match in re.finditer(r"\b(?:em|no|na)\s+([^?.!]+)$", cleaned, flags=re.IGNORECASE):
        raw_candidate = re.split(
            r"\b(?:vai\s+chover|vai\s+fazer|est[áa]\s+(?:chovendo|frio|quente|sol|nublado)|"
            r"como\s+(?:est[áa]|vai|fica)|qual\s+[ée]|tem\s+previs[ãa]o|faz\s+calor|faz\s+frio)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidates.append(raw_candidate.strip(" ?!.,;:-"))

    # Also support "previsão para Curitiba" or "clima de Salvador" (excluding "do tempo"/"do clima").
    stripped_subject = re.sub(
        r"\b(?:previs[ãa]o|clima|tempo|temperatura)\s+(?:do\s+tempo|do\s+clima)\b",
        "previsão",
        cleaned,
        flags=re.IGNORECASE,
    )
    for match in re.finditer(
        r"\b(?:para|pra|de)\s+([^?.!]+)$", stripped_subject, flags=re.IGNORECASE
    ):
        candidates.append(match.group(1).strip(" ?!.,;:-"))

    for candidate in candidates:
        candidate = re.sub(r"^(?:a\s+)?cidade\s+de\s+", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s+(?:por\s+favor|pfv)$", "", candidate, flags=re.IGNORECASE)
        candidate = " ".join(candidate.split()).strip(" ?!.,;:-")
        norm = strip_accents(candidate)
        if not norm or norm in _CITY_NON_LOCATIONS:
            continue
        if len(norm) < 2:
            continue
        return candidate
    return None


def extract_weather_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> WeatherParams:
    """Extract city, target date, and forecast flags from a Portuguese weather query."""
    ref = reference_date or datetime.date.today()
    norm = strip_accents(text)

    forecast_days: int | None = None
    days_match = _FORECAST_DAYS_RE.search(norm)
    if days_match:
        forecast_days = max(1, min(16, int(days_match.group(1))))
    elif re.search(r"\b(?:semana|semanal|fim\s+de\s+semana|final\s+de\s+semana)\b", norm):
        forecast_days = 7

    target_date = parse_portuguese_date(text, ref)
    # If the user asked for "próximos N dias", don't collapse it to a single day.
    if forecast_days is not None and days_match is not None:
        target_date = None

    explicit_forecast = bool(
        re.search(
            r"\b(?:previsao|vai\s+chover|vai\s+fazer|como\s+vai\s+ficar|como\s+fica|chover|proximos\s+dias)\b",
            norm,
        )
    )
    is_today_only = target_date == ref and not explicit_forecast and forecast_days is None
    if is_today_only:
        target_date = None

    is_forecast = explicit_forecast or forecast_days is not None or target_date is not None
    city = _extract_city_from_weather_text(text)

    return WeatherParams(
        city=city,
        target_date=target_date,
        forecast_days=forecast_days,
        is_forecast=is_forecast,
    )


def find_holiday_name_hint(text: str) -> str | None:
    """Return a known Brazilian holiday name/alias mentioned in text, if any."""
    norm = strip_accents(text)
    for hint in KNOWN_HOLIDAY_HINTS:
        if re.search(rf"\b{re.escape(hint)}\b", norm):
            return hint
    return None


def extract_holiday_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> HolidayParams:
    """Extract mode, year, month, date, or holiday name from a Portuguese holiday query."""
    ref = reference_date or datetime.date.today()
    norm = strip_accents(text)

    year_match = _YEAR_RE.search(norm)
    year = int(year_match.group(1)) if year_match else None
    if year is None:
        if re.search(r"\b(?:ano\s+que\s+vem|proximo\s+ano)\b", norm):
            year = ref.year + 1
        elif re.search(r"\b(?:ano\s+passado)\b", norm):
            year = ref.year - 1

    target_date = parse_portuguese_date(text, ref)
    holiday_hint = find_holiday_name_hint(text)

    month: int | None = None
    if target_date is None:
        if re.search(r"\b(?:este|esse|deste|desse|neste|nesse)\s+mes\b", norm):
            month = ref.month
            year = year or ref.year
        elif re.search(r"\b(?:mes\s+que\s+vem|proximo\s+mes)\b", norm):
            if ref.month == 12:
                month = 1
                year = year or (ref.year + 1)
            else:
                month = ref.month + 1
                year = year or ref.year
        else:
            month_match = _MONTH_ONLY_RE.search(norm)
            if month_match:
                month = MONTH_NAME_TO_NUMBER[month_match.group(1).lower()]

    if re.search(r"\b(?:emendas?|feriadao|feriadoes|prolongados?|ponte)\b", norm):
        return HolidayParams(
            mode="bridges",
            year=year,
            month=month,
        )

    if target_date is not None:
        return HolidayParams(
            mode="check_date",
            target_date=target_date,
            year=target_date.year,
        )

    if holiday_hint is not None:
        return HolidayParams(
            mode="by_name",
            year=year,
            holiday_name_hint=holiday_hint,
        )

    if re.search(r"\b(?:proximo|proxima|quando\s+e\s+o|quando\s+cai|falta\s+quanto)\b", norm):
        return HolidayParams(mode="next", year=year)

    if year is not None or month is not None or re.search(
        r"\b(?:todos|lista|quais|do\s+ano|deste\s+ano|desse\s+ano|nacionais|feriados\s+de)\b",
        norm,
    ):
        return HolidayParams(
            mode="list",
            year=year or ref.year,
            month=month,
        )

    return HolidayParams(mode="next", year=year)


def extract_business_days_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> BusinessDaysParams:
    """Extract target date, business day count, or check-date mode from a business-days query."""
    ref = reference_date or datetime.date.today()
    norm = strip_accents(text)

    count_match = _BUSINESS_DAYS_COUNT_RE.search(norm)
    if count_match:
        raw_count = count_match.group(1) or count_match.group(2)
        count = int(raw_count)
        start_override = (
            parse_portuguese_date(text, ref)
            if re.search(r"\ba\s+partir\b|\bdesde\b", norm)
            else None
        )
        return BusinessDaysParams(
            mode="add_days",
            target_date=start_override,
            business_days_count=count,
        )

    target_date = parse_portuguese_date(text, ref)
    is_check_question = bool(re.search(r"\be\s+(?:um\s+)?dia\s+util\b", norm)) and not bool(
        re.search(r"\b(?:quantos|faltam|ate|prazo|entrega|contar|calcular)\b", norm)
    )
    if is_check_question and target_date is not None:
        return BusinessDaysParams(mode="check_date", target_date=target_date)

    if target_date is not None:
        return BusinessDaysParams(mode="count_until", target_date=target_date)

    if re.search(r"\bproximo\s+feriado\b", norm):
        return BusinessDaysParams(mode="next_holiday")

    holiday_hint = find_holiday_name_hint(text)
    if holiday_hint is not None:
        return BusinessDaysParams(mode="count_until", holiday_name_hint=holiday_hint)

    return BusinessDaysParams(mode="count_until")
