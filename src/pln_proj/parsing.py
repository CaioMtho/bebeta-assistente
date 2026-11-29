from __future__ import annotations

import calendar
from collections.abc import Iterable
from dataclasses import dataclass
import datetime
import re
from typing import Literal

from pln_proj.utils import MONTHS_PT, normalize_text, strip_accents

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

_MONTH_NAMES_PATTERN = "|".join(
    dict.fromkeys(
        [*MONTHS_PT, *(strip_accents(month_name) for month_name in MONTHS_PT)]
    )
)
_WEEKDAY_NAMES_PATTERN = (
    r"(?:segunda|ter[çc]a|quarta|quinta|sexta)(?:-feira)?|s[áa]bado|domingo"
)
_ISO_DATE_BODY_PATTERN = r"(\d{4})-(\d{1,2})-(\d{1,2})"
_BR_DATE_FULL_BODY_PATTERN = r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})"
_BR_DATE_ANY_BODY_PATTERN = r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
_WRITTEN_DATE_BODY_PATTERN = (
    rf"(\d{{1,2}})(?:o|º|°)?\s+de\s+({_MONTH_NAMES_PATTERN})(?:\s+de\s+(\d{{4}}))?"
)
_FORECAST_DAYS_PATTERN = (
    r"\b(?:para\s+(?:os\s+)?)?(?:nos\s+)?(?:pr[oó]ximos?\s+)?(\d{1,2})\s+dias?\b"
)
_DATE_STRIP_PREFIX = r"\b(?:para\s+|no\s+dia\s+|dia\s+)?"

_ISO_DATE_RE = re.compile(rf"\b{_ISO_DATE_BODY_PATTERN}\b")
_BR_DATE_FULL_RE = re.compile(rf"\b{_BR_DATE_FULL_BODY_PATTERN}\b")
_BR_DATE_SHORT_RE = re.compile(r"(?<![\d/-])\b(\d{1,2})/(\d{1,2})\b(?![\d/-])")
_WRITTEN_DATE_RE = re.compile(
    rf"\b(?:dia\s+)?{_WRITTEN_DATE_BODY_PATTERN}\b",
    re.IGNORECASE,
)
_DAYS_AHEAD_CALENDAR_RE = re.compile(
    r"\bdaqui\s+a\s+(\d{1,4})\s+dias?(?!\s+ute(?:is|l)|\s+util)\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(rf"\b({_WEEKDAY_NAMES_PATTERN})\b", re.IGNORECASE)
_BARE_DAY_RE = re.compile(
    r"\bdia\s+(\d{1,2})\b(?!\s*(?:de\s+[a-z]|/))", re.IGNORECASE
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|21\d{2})\b")
_MONTH_ONLY_RE = re.compile(rf"\b({_MONTH_NAMES_PATTERN})\b", re.IGNORECASE)
_FORECAST_DAYS_RE = re.compile(_FORECAST_DAYS_PATTERN, re.IGNORECASE)
_BUSINESS_DAYS_COUNT_RE = re.compile(
    r"\b(\d{1,4})\s+dias?\s+ute(?:is|l)\b|\b(\d{1,4})\s+dia\s+util\b",
    re.IGNORECASE,
)

_TEMPORAL_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        _FORECAST_DAYS_PATTERN,
        r"\b(?:para\s+|n[ao]\s+|d[eo]\s+)?(?:depois\s+de\s+amanh[ãa]|amanh[ãa]|hoje|ontem|agora)\b",
        r"\b(?:para\s+|n[ao]\s+|d[eo]\s+)?(?:(?:o|a|os|as)\s+)?(?:pr[oó]xim[ao]\s+)?(?:esta|essa|nesta|nessa)?\s*"
        r"(?:fim\s+de\s+semana|final\s+de\s+semana|semana(?:\s+que\s+vem)?|semanal)\b",
        rf"\b(?:para\s+|n[ao]\s+)?(?:pr[oó]xim[ao]\s+)?(?:{_WEEKDAY_NAMES_PATTERN})\b",
        rf"{_DATE_STRIP_PREFIX}{_BR_DATE_ANY_BODY_PATTERN}\b",
        rf"{_DATE_STRIP_PREFIX}{_ISO_DATE_BODY_PATTERN}\b",
        rf"{_DATE_STRIP_PREFIX}{_WRITTEN_DATE_BODY_PATTERN}\b",
    )
)

_LEADING_CITY_PREPOSITION_RE = re.compile(
    r"^(?:em|no|na|para|pra|de)\s+",
    re.IGNORECASE,
)
_CITY_PREFIX_PHRASE_RE = re.compile(
    r"^(?:a\s+)?cidade\s+de\s+",
    re.IGNORECASE,
)
_CITY_POLITE_SUFFIX_RE = re.compile(
    r"\s+(?:por\s+favor|pfv)$",
    re.IGNORECASE,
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


def _safe_date(year: int, month: int, day: int) -> datetime.date | None:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _resolve_candidate_dates(
    day: int,
    year_month_pairs: Iterable[tuple[int, int]],
    reference_date: datetime.date,
    *,
    rollover_past: bool,
) -> datetime.date | None:
    pair_iterator = iter(year_month_pairs)
    initial_year, initial_month = next(pair_iterator)
    initial_candidate = _safe_date(initial_year, initial_month, day)
    if initial_candidate is not None and (
        not rollover_past or initial_candidate >= reference_date
    ):
        return initial_candidate
    if not rollover_past:
        return initial_candidate
    for candidate_year, candidate_month in pair_iterator:
        rolled_candidate = _safe_date(candidate_year, candidate_month, day)
        if rolled_candidate is not None:
            return rolled_candidate
    return None


def _resolve_day_month_with_rollover(
    day: int,
    month: int,
    reference_date: datetime.date,
    *,
    rollover_past: bool = True,
) -> datetime.date | None:
    year_month_pairs = (
        (reference_date.year + year_offset, month) for year_offset in range(5)
    )
    return _resolve_candidate_dates(
        day,
        year_month_pairs,
        reference_date,
        rollover_past=rollover_past,
    )


def _resolve_bare_day_with_rollover(
    day: int,
    reference_date: datetime.date,
    *,
    rollover_past: bool = True,
) -> datetime.date | None:
    base_month_index = reference_date.year * 12 + (reference_date.month - 1)
    year_month_pairs = (
        (candidate_year, month_zero_based + 1)
        for candidate_year, month_zero_based in (
            divmod(base_month_index + month_offset, 12)
            for month_offset in range(13)
        )
    )
    return _resolve_candidate_dates(
        day,
        year_month_pairs,
        reference_date,
        rollover_past=rollover_past,
    )


def parse_portuguese_date(
    text: str,
    reference_date: datetime.date | None = None,
    *,
    rollover_past: bool = True,
) -> datetime.date | None:
    reference_date = reference_date or datetime.date.today()
    normalized_text = normalize_text(text)
    if not normalized_text:
        return None

    iso_match = _ISO_DATE_RE.search(normalized_text)
    if iso_match:
        return _safe_date(
            int(iso_match.group(1)),
            int(iso_match.group(2)),
            int(iso_match.group(3)),
        )

    brazilian_full_match = _BR_DATE_FULL_RE.search(normalized_text)
    if brazilian_full_match:
        day = int(brazilian_full_match.group(1))
        month = int(brazilian_full_match.group(2))
        year_value = int(brazilian_full_match.group(3))
        year = 2000 + year_value if year_value < 100 else year_value
        return _safe_date(year, month, day)

    brazilian_short_match = _BR_DATE_SHORT_RE.search(normalized_text)
    if brazilian_short_match:
        day = int(brazilian_short_match.group(1))
        month = int(brazilian_short_match.group(2))
        return _resolve_day_month_with_rollover(
            day,
            month,
            reference_date,
            rollover_past=rollover_past,
        )

    written_match = _WRITTEN_DATE_RE.search(normalized_text)
    if written_match:
        day = int(written_match.group(1))
        month = MONTH_NAME_TO_NUMBER[written_match.group(2).lower()]
        year_text = written_match.group(3)
        if year_text:
            return _safe_date(int(year_text), month, day)
        return _resolve_day_month_with_rollover(
            day,
            month,
            reference_date,
            rollover_past=rollover_past,
        )

    if re.search(r"\bdepois\s+de\s+amanha\b", normalized_text):
        return reference_date + datetime.timedelta(days=2)
    if re.search(r"\bamanha\b", normalized_text):
        return reference_date + datetime.timedelta(days=1)
    if re.search(r"\bhoje\b", normalized_text):
        return reference_date
    if re.search(r"\bontem\b", normalized_text):
        return reference_date - datetime.timedelta(days=1)

    days_ahead_match = _DAYS_AHEAD_CALENDAR_RE.search(normalized_text)
    if days_ahead_match:
        return reference_date + datetime.timedelta(days=int(days_ahead_match.group(1)))

    if re.search(r"\b(?:fim|final)\s+do\s+mes\b", normalized_text):
        last_day = calendar.monthrange(reference_date.year, reference_date.month)[1]
        return datetime.date(reference_date.year, reference_date.month, last_day)
    if re.search(r"\b(?:fim|final)\s+do\s+ano\b", normalized_text):
        return datetime.date(reference_date.year, 12, 31)

    weekday_match = _WEEKDAY_RE.search(normalized_text)
    if weekday_match:
        target_weekday = WEEKDAY_NAME_TO_NUMBER[weekday_match.group(1).lower()]
        days_until_weekday = (target_weekday - reference_date.weekday()) % 7
        if days_until_weekday == 0:
            days_until_weekday = 7
        return reference_date + datetime.timedelta(days=days_until_weekday)

    bare_day_match = _BARE_DAY_RE.search(normalized_text)
    if bare_day_match:
        day = int(bare_day_match.group(1))
        if 1 <= day <= 31:
            return _resolve_bare_day_with_rollover(
                day,
                reference_date,
                rollover_past=rollover_past,
            )
    return None


@dataclass(frozen=True)
class WeatherParams:
    city: str | None = None
    target_date: datetime.date | None = None
    forecast_days: int | None = None
    is_forecast: bool = False


@dataclass(frozen=True)
class HolidayParams:
    mode: Literal["next", "list", "bridges", "check_date", "by_name"] = "next"
    target_date: datetime.date | None = None
    year: int | None = None
    month: int | None = None
    holiday_name_hint: str | None = None


@dataclass(frozen=True)
class BusinessDaysParams:
    mode: Literal["count_until", "add_days", "check_date", "next_holiday"] = (
        "count_until"
    )
    target_date: datetime.date | None = None
    business_days_count: int | None = None
    holiday_name_hint: str | None = None


def strip_city_prepositions(text: str) -> str:
    cleaned = " ".join(text.split()).strip(" ?!.,;:-")
    cleaned = _LEADING_CITY_PREPOSITION_RE.sub("", cleaned)
    cleaned = _CITY_PREFIX_PHRASE_RE.sub("", cleaned)
    cleaned = _CITY_POLITE_SUFFIX_RE.sub("", cleaned)
    return " ".join(cleaned.split()).strip(" ?!.,;:-")


def _extract_city_from_weather_text(cleaned_input: str) -> str | None:
    cleaned = cleaned_input.strip(" ?!.,;:")
    for pattern in _TEMPORAL_STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ?!.,;:-")
    if not cleaned:
        return None

    candidates: list[str] = []
    for match in re.finditer(
        r"\b(?:em|no|na)\s+([^?.!]+)$", cleaned, flags=re.IGNORECASE
    ):
        candidate_match = re.split(
            r"\b(?:vai\s+chover|vai\s+fazer|est[áa]\s+(?:chovendo|frio|quente|sol|nublado)|"
            r"como\s+(?:est[áa]|vai|fica)|qual\s+[ée]|tem\s+previs[ãa]o|faz\s+calor|faz\s+frio)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidates.append(candidate_match.strip(" ?!.,;:-"))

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
        cleaned_candidate = strip_city_prepositions(candidate)
        normalized_candidate = normalize_text(cleaned_candidate)
        if not normalized_candidate or normalized_candidate in _CITY_NON_LOCATIONS:
            continue
        if len(normalized_candidate) < 2:
            continue
        return cleaned_candidate
    return None


def extract_weather_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> WeatherParams:
    reference_date = reference_date or datetime.date.today()
    normalized_text = normalize_text(text)

    forecast_days: int | None = None
    days_match = _FORECAST_DAYS_RE.search(normalized_text)
    if days_match:
        forecast_days = max(1, min(16, int(days_match.group(1))))
    elif re.search(
        r"\b(?:semana|semanal|fim\s+de\s+semana|final\s+de\s+semana)\b",
        normalized_text,
    ):
        forecast_days = 7

    target_date = parse_portuguese_date(text, reference_date)
    if forecast_days is not None and days_match is not None:
        target_date = None

    explicit_forecast = bool(
        re.search(
            r"\b(?:previsao|vai\s+chover|vai\s+fazer|como\s+vai\s+ficar|como\s+fica|chover|proximos\s+dias)\b",
            normalized_text,
        )
    )
    is_today_only = (
        target_date == reference_date
        and not explicit_forecast
        and forecast_days is None
    )
    if is_today_only:
        target_date = None

    is_forecast = (
        explicit_forecast or forecast_days is not None or target_date is not None
    )
    city = _extract_city_from_weather_text(text)

    return WeatherParams(
        city=city,
        target_date=target_date,
        forecast_days=forecast_days,
        is_forecast=is_forecast,
    )


def find_holiday_name_hint(text: str) -> str | None:
    normalized_text = normalize_text(text)
    for holiday_name_hint in KNOWN_HOLIDAY_HINTS:
        if re.search(rf"\b{re.escape(holiday_name_hint)}\b", normalized_text):
            return holiday_name_hint
    return None


def extract_holiday_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> HolidayParams:
    reference_date = reference_date or datetime.date.today()
    normalized_text = normalize_text(text)

    year_match = _YEAR_RE.search(normalized_text)
    year = int(year_match.group(1)) if year_match else None
    if year is None:
        if re.search(r"\b(?:ano\s+que\s+vem|proximo\s+ano)\b", normalized_text):
            year = reference_date.year + 1
        elif re.search(r"\b(?:ano\s+passado)\b", normalized_text):
            year = reference_date.year - 1

    target_date = parse_portuguese_date(text, reference_date)
    holiday_name_hint = find_holiday_name_hint(text)

    month: int | None = None
    if target_date is None:
        if re.search(
            r"\b(?:este|esse|deste|desse|neste|nesse)\s+mes\b", normalized_text
        ):
            month = reference_date.month
            year = year or reference_date.year
        elif re.search(r"\b(?:mes\s+que\s+vem|proximo\s+mes)\b", normalized_text):
            if reference_date.month == 12:
                month = 1
                year = year or (reference_date.year + 1)
            else:
                month = reference_date.month + 1
                year = year or reference_date.year
        else:
            month_match = _MONTH_ONLY_RE.search(normalized_text)
            if month_match:
                month = MONTH_NAME_TO_NUMBER[month_match.group(1).lower()]

    if re.search(
        r"\b(?:emendas?|feriadao|feriadoes|prolongados?|ponte)\b", normalized_text
    ):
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

    if holiday_name_hint is not None:
        return HolidayParams(
            mode="by_name",
            year=year,
            holiday_name_hint=holiday_name_hint,
        )

    if re.search(
        r"\b(?:proximo|proxima|quando\s+e\s+o|quando\s+cai|falta\s+quanto)\b",
        normalized_text,
    ):
        return HolidayParams(mode="next", year=year)

    if (
        year is not None
        or month is not None
        or re.search(
            r"\b(?:todos|lista|quais|do\s+ano|deste\s+ano|desse\s+ano|nacionais|feriados\s+de)\b",
            normalized_text,
        )
    ):
        return HolidayParams(
            mode="list",
            year=year or reference_date.year,
            month=month,
        )

    return HolidayParams(mode="next", year=year)


def extract_business_days_params(
    text: str,
    reference_date: datetime.date | None = None,
) -> BusinessDaysParams:
    reference_date = reference_date or datetime.date.today()
    normalized_text = normalize_text(text)

    count_match = _BUSINESS_DAYS_COUNT_RE.search(normalized_text)
    if count_match:
        days_text = count_match.group(1) or count_match.group(2)
        business_days_count = int(days_text)
        start_date_override = (
            parse_portuguese_date(text, reference_date)
            if re.search(r"\ba\s+partir\b|\bdesde\b", normalized_text)
            else None
        )
        return BusinessDaysParams(
            mode="add_days",
            target_date=start_date_override,
            business_days_count=business_days_count,
        )

    target_date = parse_portuguese_date(text, reference_date)
    is_check_question = bool(
        re.search(r"\be\s+(?:um\s+)?dia\s+util\b", normalized_text)
    ) and not bool(
        re.search(
            r"\b(?:quantos|faltam|ate|prazo|entrega|contar|calcular)\b",
            normalized_text,
        )
    )
    if is_check_question and target_date is not None:
        return BusinessDaysParams(mode="check_date", target_date=target_date)

    if target_date is not None:
        return BusinessDaysParams(mode="count_until", target_date=target_date)

    if re.search(r"\bproximo\s+feriado\b", normalized_text):
        return BusinessDaysParams(mode="next_holiday")

    holiday_name_hint = find_holiday_name_hint(text)
    if holiday_name_hint is not None:
        return BusinessDaysParams(
            mode="count_until", holiday_name_hint=holiday_name_hint
        )

    return BusinessDaysParams(mode="count_until")
