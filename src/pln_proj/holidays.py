from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable

from pln_proj.utils import (
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    MONTHS_PT,
    WEEKDAYS_PT,
    format_br_date,
    http_get_json,
    normalize_text,
)

BRASILAPI_FERIADOS_URL = "https://brasilapi.com.br/api/feriados/v1/{year}"
DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
MAX_BUSINESS_DAYS_STEP = 3650

_HOLIDAY_ALIASES: dict[str, tuple[str, ...]] = {
    "ano novo": ("confraternizacao universal", "confraternizacao mundial", "ano novo"),
    "reveillon": ("confraternizacao universal", "confraternizacao mundial"),
    "sexta santa": ("paixao de cristo", "sexta-feira santa", "sexta santa"),
    "sexta-feira santa": ("paixao de cristo", "sexta-feira santa"),
    "dia do trabalhador": ("dia do trabalho", "dia mundial do trabalho"),
    "dia das criancas": ("nossa senhora aparecida",),
    "consciencia negra": ("consciencia negra", "zumbi"),
}


class HolidayError(Exception):
    pass


@dataclass(frozen=True)
class Holiday:
    date: datetime.date
    name: str
    holiday_type: str = "national"

    @property
    def weekday_pt(self) -> str:
        return WEEKDAYS_PT[self.date.weekday()]


@dataclass(frozen=True)
class BridgeInfo:
    holiday: Holiday
    kind: str
    bridge_date: datetime.date | None
    span_start: datetime.date
    span_end: datetime.date
    total_days: int

    def short_note(self) -> str:
        span_label = (
            f"({format_br_date(self.span_start, include_year=False)} a "
            f"{format_br_date(self.span_end, include_year=False)})"
        )
        if self.kind == "emenda" and self.bridge_date is not None:
            bridge_weekday = WEEKDAYS_PT[self.bridge_date.weekday()]
            return (
                f"possível emenda na {bridge_weekday} "
                f"({format_br_date(self.bridge_date, include_year=False)}), "
                f"formando {self.total_days} dias seguidos {span_label}"
            )
        return f"feriado prolongado de {self.total_days} dias {span_label}"


@dataclass(frozen=True)
class DateStatus:
    date: datetime.date
    is_business_day: bool
    is_weekend: bool
    holiday: Holiday | None = None
    bridge_for: Holiday | None = None
    holiday_bridge: BridgeInfo | None = None


@dataclass(frozen=True)
class BusinessDaysResult:
    start_date: datetime.date
    end_date: datetime.date
    business_days: int
    calendar_days: int
    weekend_days: int
    weekday_holidays: tuple[Holiday, ...]
    all_holidays: tuple[Holiday, ...]
    bridges: tuple[BridgeInfo, ...]
    end_holiday: Holiday | None
    end_is_weekend: bool
    is_past: bool = False


@dataclass(frozen=True)
class DeliveryDeadlineResult:
    start_date: datetime.date
    business_days: int
    target_date: datetime.date
    calendar_days: int
    weekday_holidays: tuple[Holiday, ...]
    bridges: tuple[BridgeInfo, ...]


def classify_holiday_bridge(
    holiday: Holiday,
    holiday_dates: set[datetime.date] | None = None,
) -> BridgeInfo | None:
    known_dates = holiday_dates or {holiday.date}
    weekday = holiday.date.weekday()
    if weekday not in (0, 1, 3, 4):
        return None

    if weekday in (1, 3):
        is_tuesday = weekday == 1
        bridge_day = holiday.date + datetime.timedelta(days=-1 if is_tuesday else 1)
        has_emenda = bridge_day not in known_dates
        kind = "emenda" if has_emenda else "prolongado"
        bridge_date = bridge_day if has_emenda else None
        start_offset = -3 if is_tuesday else 0
        end_offset = 0 if is_tuesday else 3
        total_days = 4
    else:
        is_monday = weekday == 0
        kind = "prolongado"
        bridge_date = None
        start_offset = -2 if is_monday else 0
        end_offset = 0 if is_monday else 2
        total_days = 3

    return BridgeInfo(
        holiday=holiday,
        kind=kind,
        bridge_date=bridge_date,
        span_start=holiday.date + datetime.timedelta(days=start_offset),
        span_end=holiday.date + datetime.timedelta(days=end_offset),
        total_days=total_days,
    )


def _parse_holidays_payload(payload: Any) -> tuple[Holiday, ...]:
    if not isinstance(payload, list):
        raise HolidayError("Formato inesperado de resposta da BrasilAPI.")
    holidays: list[Holiday] = []
    for item in payload:
        if not isinstance(item, dict) or "date" not in item or "name" not in item:
            continue
        try:
            parsed_date = datetime.date.fromisoformat(str(item["date"]))
        except ValueError:
            continue
        holidays.append(
            Holiday(
                date=parsed_date,
                name=str(item["name"]).strip(),
                holiday_type=str(item.get("type", "national")).strip(),
            )
        )
    holidays.sort(key=lambda holiday: holiday.date)
    return tuple(holidays)


def _collect_bridges_in_range(
    holiday_map: dict[datetime.date, Holiday],
    range_start: datetime.date,
    range_end: datetime.date,
) -> tuple[BridgeInfo, ...]:
    holiday_dates = set(holiday_map.keys())
    bridges: list[BridgeInfo] = []
    seen_holiday_dates: set[datetime.date] = set()
    for holiday in holiday_map.values():
        bridge_info = classify_holiday_bridge(holiday, holiday_dates)
        if bridge_info is None or bridge_info.kind != "emenda":
            continue
        in_range = (range_start < holiday.date <= range_end) or (
            bridge_info.bridge_date is not None
            and range_start < bridge_info.bridge_date <= range_end
        )
        if in_range and holiday.date not in seen_holiday_dates:
            seen_holiday_dates.add(holiday.date)
            bridges.append(bridge_info)
    bridges.sort(key=lambda bridge: bridge.holiday.date)
    return tuple(bridges)


class HolidayService:
    def __init__(
        self,
        *,
        http_get_json: Callable[[str], Any] | None = None,
        cache_dir: Path | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._http_get_json = http_get_json
        self._cache_dir = cache_dir
        self._timeout = timeout
        self._cache_ttl_seconds = cache_ttl_seconds
        self._memory_cache: dict[int, tuple[Holiday, ...]] = {}

    def _get_json(self, url: str) -> Any:
        if self._http_get_json is not None:
            return self._http_get_json(url)
        return http_get_json(
            url,
            timeout=self._timeout,
            error_class=HolidayError,
            http_error_template="A BrasilAPI retornou erro HTTP {code} ao consultar feriados.",
            connection_error_message=(
                "Não foi possível conectar à BrasilAPI para consultar os feriados. "
                "Verifique sua conexão com a internet."
            ),
            timeout_error_message="A BrasilAPI demorou demais para responder. Tente novamente em instantes.",
            network_error_prefix="Erro de rede ao consultar feriados",
            invalid_json_message="Resposta inválida recebida da BrasilAPI.",
            status_messages={
                404: "A BrasilAPI não possui feriados cadastrados para o ano informado.",
                400: "Ano inválido para consulta de feriados na BrasilAPI.",
            },
        )

    def _cache_file(self, year: int) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"feriados_{year}.json"

    def _load_disk_cache(self, year: int) -> tuple[tuple[Holiday, ...] | None, bool]:
        cache_path = self._cache_file(year)
        if cache_path is None or not cache_path.exists():
            return None, False
        try:
            cache_age = time.time() - cache_path.stat().st_mtime
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            holidays = _parse_holidays_payload(payload)
            return holidays, cache_age <= self._cache_ttl_seconds
        except Exception:
            return None, False

    def _save_disk_cache(self, year: int, payload: Any) -> None:
        cache_path = self._cache_file(year)
        if cache_path is None:
            return
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_holidays(self, year: int) -> tuple[Holiday, ...]:
        if year < 1900 or year > 2199:
            raise HolidayError(
                f"Ano {year} fora da faixa suportada para consulta de feriados (1900 a 2199)."
            )

        cached = self._memory_cache.get(year)
        if cached is not None:
            return cached

        disk_holidays, is_fresh = self._load_disk_cache(year)
        if disk_holidays is not None and is_fresh:
            self._memory_cache[year] = disk_holidays
            return disk_holidays

        url = BRASILAPI_FERIADOS_URL.format(year=year)
        try:
            payload = self._get_json(url)
            holidays = _parse_holidays_payload(payload)
            self._memory_cache[year] = holidays
            self._save_disk_cache(year, payload)
            return holidays
        except HolidayError:
            if disk_holidays is not None:
                self._memory_cache[year] = disk_holidays
                return disk_holidays
            raise

    def get_holiday_map(self, start_year: int, end_year: int) -> dict[datetime.date, Holiday]:
        start_year, end_year = min(start_year, end_year), max(start_year, end_year)
        holiday_map: dict[datetime.date, Holiday] = {}
        for year in range(start_year, end_year + 1):
            for holiday in self.get_holidays(year):
                holiday_map[holiday.date] = holiday
        return holiday_map

    def next_holiday(
        self,
        reference_date: datetime.date | None = None,
    ) -> tuple[Holiday, BridgeInfo | None]:
        reference_date = reference_date or datetime.date.today()
        for year in (reference_date.year, reference_date.year + 1):
            holidays = self.get_holidays(year)
            holiday_dates = {holiday.date for holiday in holidays}
            for holiday in holidays:
                if holiday.date >= reference_date:
                    return holiday, classify_holiday_bridge(holiday, holiday_dates)
        raise HolidayError("Não foi possível localizar o próximo feriado nacional.")

    def find_bridges(
        self,
        year: int,
        *,
        from_date: datetime.date | None = None,
        only_emendas: bool = False,
    ) -> tuple[BridgeInfo, ...]:
        holidays = self.get_holidays(year)
        holiday_dates = {holiday.date for holiday in holidays}
        bridges: list[BridgeInfo] = []
        for holiday in holidays:
            if from_date is not None and holiday.date < from_date:
                continue
            bridge_info = classify_holiday_bridge(holiday, holiday_dates)
            if bridge_info is None:
                continue
            if only_emendas and bridge_info.kind != "emenda":
                continue
            bridges.append(bridge_info)
        return tuple(bridges)

    def find_holiday_by_name(
        self,
        name_query: str,
        *,
        reference_date: datetime.date | None = None,
        year: int | None = None,
    ) -> Holiday | None:
        reference_date = reference_date or datetime.date.today()
        normalized_query = normalize_text(name_query)
        if not normalized_query:
            return None

        search_terms = [normalized_query]
        for alias, targets in _HOLIDAY_ALIASES.items():
            if alias in normalized_query:
                search_terms.extend(targets)

        target_years = (year,) if year is not None else (reference_date.year, reference_date.year + 1)
        for target_year in target_years:
            for holiday in self.get_holidays(target_year):
                if year is None and holiday.date < reference_date:
                    continue
                normalized_name = normalize_text(holiday.name)
                if any(term in normalized_name or normalized_name in term for term in search_terms):
                    return holiday
        return None

    def check_date(self, target_date: datetime.date) -> DateStatus:
        previous_day = target_date - datetime.timedelta(days=1)
        next_day = target_date + datetime.timedelta(days=1)
        relevant_years = {target_date.year, previous_day.year, next_day.year}

        holiday_map = self.get_holiday_map(min(relevant_years), max(relevant_years))
        holiday_dates = set(holiday_map.keys())

        holiday = holiday_map.get(target_date)
        is_weekend = target_date.weekday() >= 5
        is_business_day = (not is_weekend) and (holiday is None)

        bridge_for: Holiday | None = None
        if is_business_day:
            if target_date.weekday() == 0 and next_day in holiday_map:
                bridge_for = holiday_map[next_day]
            elif target_date.weekday() == 4 and previous_day in holiday_map:
                bridge_for = holiday_map[previous_day]

        holiday_bridge = (
            classify_holiday_bridge(holiday, holiday_dates) if holiday is not None else None
        )
        return DateStatus(
            date=target_date,
            is_business_day=is_business_day,
            is_weekend=is_weekend,
            holiday=holiday,
            bridge_for=bridge_for,
            holiday_bridge=holiday_bridge,
        )

    def calculate_business_days(
        self,
        start_date: datetime.date,
        end_date: datetime.date,
    ) -> BusinessDaysResult:
        is_past = end_date < start_date
        range_start, range_end = (end_date, start_date) if is_past else (start_date, end_date)
        holiday_map = self.get_holiday_map(range_start.year, range_end.year)

        business_days = 0
        weekend_days = 0
        weekday_holidays: list[Holiday] = []
        all_holidays: list[Holiday] = []

        cursor = range_start + datetime.timedelta(days=1)
        while cursor <= range_end:
            holiday = holiday_map.get(cursor)
            if holiday is not None:
                all_holidays.append(holiday)
                if cursor.weekday() < 5:
                    weekday_holidays.append(holiday)
            if cursor.weekday() >= 5:
                weekend_days += 1
            elif holiday is None:
                business_days += 1
            cursor += datetime.timedelta(days=1)

        bridges = _collect_bridges_in_range(holiday_map, range_start, range_end)

        return BusinessDaysResult(
            start_date=start_date,
            end_date=end_date,
            business_days=business_days,
            calendar_days=(range_end - range_start).days,
            weekend_days=weekend_days,
            weekday_holidays=tuple(weekday_holidays),
            all_holidays=tuple(all_holidays),
            bridges=bridges,
            end_holiday=holiday_map.get(end_date),
            end_is_weekend=end_date.weekday() >= 5,
            is_past=is_past,
        )

    def add_business_days(
        self,
        start_date: datetime.date,
        business_days: int,
    ) -> DeliveryDeadlineResult:
        if business_days < 0:
            raise HolidayError("O número de dias úteis deve ser maior ou igual a zero.")
        if business_days > MAX_BUSINESS_DAYS_STEP:
            raise HolidayError(
                f"Limite máximo excedido: informe até {MAX_BUSINESS_DAYS_STEP} dias úteis."
            )

        if business_days == 0:
            return DeliveryDeadlineResult(
                start_date=start_date,
                business_days=0,
                target_date=start_date,
                calendar_days=0,
                weekday_holidays=(),
                bridges=(),
            )

        loaded_years: set[int] = set()
        holiday_map: dict[datetime.date, Holiday] = {}

        def _ensure_year(year: int) -> None:
            if year not in loaded_years:
                for holiday in self.get_holidays(year):
                    holiday_map[holiday.date] = holiday
                loaded_years.add(year)

        _ensure_year(start_date.year)
        cursor = start_date
        counted = 0
        weekday_holidays: list[Holiday] = []

        while counted < business_days:
            cursor += datetime.timedelta(days=1)
            _ensure_year(cursor.year)
            holiday = holiday_map.get(cursor)
            if cursor.weekday() >= 5:
                continue
            if holiday is not None:
                weekday_holidays.append(holiday)
                continue
            counted += 1

        _ensure_year((cursor + datetime.timedelta(days=1)).year)
        bridges = _collect_bridges_in_range(holiday_map, start_date, cursor)

        return DeliveryDeadlineResult(
            start_date=start_date,
            business_days=business_days,
            target_date=cursor,
            calendar_days=(cursor - start_date).days,
            weekday_holidays=tuple(weekday_holidays),
            bridges=bridges,
        )


def _format_bridge_summary(
    bridge: BridgeInfo,
    *,
    prolonged_prefix: str,
    punctuation: str,
) -> str:
    if bridge.kind == "emenda":
        return f" Aviso de emenda: {bridge.short_note()}{punctuation}"
    return f" {prolonged_prefix} {bridge.short_note()}{punctuation}"


def _format_period_holiday_and_bridge_lines(
    weekday_holidays: tuple[Holiday, ...],
    bridges: tuple[BridgeInfo, ...],
    *,
    holidays_label: str,
) -> list[str]:
    extra_lines: list[str] = []
    if weekday_holidays:
        holiday_names = ", ".join(
            f"{holiday.name} ({format_br_date(holiday.date, include_year=False)})"
            for holiday in weekday_holidays
        )
        extra_lines.append(f"{holidays_label}: {holiday_names}.")
    if bridges:
        bridge_notes = "; ".join(
            f"{bridge.holiday.name} ({format_br_date(bridge.holiday.date, include_year=False)}): "
            f"{bridge.short_note()}"
            for bridge in bridges
        )
        extra_lines.append(f"Aviso de emenda no período: {bridge_notes}.")
    return extra_lines


def format_next_holiday(
    holiday: Holiday,
    bridge: BridgeInfo | None,
    *,
    reference_date: datetime.date,
    business_days_until: int | None = None,
) -> str:
    days_until = (holiday.date - reference_date).days
    formatted_date = format_br_date(holiday.date)
    if days_until == 0:
        summary_text = (
            f"Hoje ({formatted_date}, {holiday.weekday_pt}) é feriado nacional: {holiday.name}!"
        )
    elif days_until == 1:
        summary_text = (
            f"O próximo feriado nacional é amanhã, {formatted_date} ({holiday.weekday_pt}): "
            f"{holiday.name}."
        )
    else:
        business_days_part = ""
        if business_days_until is not None:
            business_days_label = "dia útil" if business_days_until == 1 else "dias úteis"
            business_days_part = f" ({business_days_until} {business_days_label})"
        summary_text = (
            f"O próximo feriado nacional é {holiday.name}, em {formatted_date} "
            f"({holiday.weekday_pt}) — faltam {days_until} dias corridos{business_days_part}."
        )

    if bridge is not None:
        summary_text += _format_bridge_summary(
            bridge,
            prolonged_prefix="Será um",
            punctuation="!",
        )
    return summary_text


def format_holidays_list(
    holidays: tuple[Holiday, ...],
    *,
    year: int,
    month: int | None = None,
) -> str:
    holiday_dates = {holiday.date for holiday in holidays}
    filtered_holidays = [
        holiday for holiday in holidays if month is None or holiday.date.month == month
    ]
    if not filtered_holidays:
        if month is not None:
            return f"Não há feriados nacionais em {MONTHS_PT[month - 1]} de {year}."
        return f"Não foram encontrados feriados nacionais para {year}."

    if month is not None:
        header = f"Feriados nacionais em {MONTHS_PT[month - 1]} de {year}:"
    else:
        header = f"Feriados nacionais do Brasil em {year} ({len(filtered_holidays)}):"

    lines = [header]
    for holiday in filtered_holidays:
        bridge_info = classify_holiday_bridge(holiday, holiday_dates)
        bridge_label = ""
        if bridge_info is not None:
            if bridge_info.kind == "emenda" and bridge_info.bridge_date is not None:
                bridge_day_name = WEEKDAYS_PT[bridge_info.bridge_date.weekday()]
                bridge_label = (
                    f" [emenda na {bridge_day_name}, "
                    f"{format_br_date(bridge_info.bridge_date, include_year=False)}]"
                )
            else:
                bridge_label = " [feriado prolongado]"
        lines.append(
            f"- {format_br_date(holiday.date, include_year=False)} ({holiday.weekday_pt}): "
            f"{holiday.name}{bridge_label}"
        )
    return "\n".join(lines)


def format_bridges_list(
    bridges: tuple[BridgeInfo, ...],
    *,
    year: int,
    from_date: datetime.date | None = None,
) -> str:
    scope = f"restantes em {year}" if from_date is not None else f"em {year}"
    if not bridges:
        return f"Não há feriados com emenda ou prolongados {scope}."

    emendas = [bridge for bridge in bridges if bridge.kind == "emenda"]
    prolongados = [bridge for bridge in bridges if bridge.kind != "emenda"]

    lines = [f"Emendas e feriados prolongados {scope}:"]
    for section_title, section_bridges in (
        ("Possíveis emendas (terça/quinta):", emendas),
        ("Feriados prolongados:", prolongados),
    ):
        if section_bridges:
            lines.append(section_title)
            for bridge in section_bridges:
                lines.append(
                    f"- {format_br_date(bridge.holiday.date, include_year=False)} "
                    f"({bridge.holiday.weekday_pt}) - {bridge.holiday.name}: {bridge.short_note()}"
                )
    return "\n".join(lines)


def format_date_status(status: DateStatus) -> str:
    formatted_date = format_br_date(status.date)
    weekday = WEEKDAYS_PT[status.date.weekday()]

    if status.holiday is not None:
        summary_text = (
            f"{formatted_date} ({weekday}) é feriado nacional: "
            f"{status.holiday.name} (não é dia útil)."
        )
        if status.holiday_bridge is not None:
            summary_text += _format_bridge_summary(
                status.holiday_bridge,
                prolonged_prefix="Forma um",
                punctuation=".",
            )
        return summary_text

    if status.is_weekend:
        return f"{formatted_date} ({weekday}) é fim de semana (não é dia útil)."

    summary_text = f"{formatted_date} ({weekday}) é dia útil (não é feriado nacional)."
    if status.bridge_for is not None:
        summary_text += (
            f" Atenção: há possibilidade de emenda com o feriado de "
            f"{status.bridge_for.name} em "
            f"{format_br_date(status.bridge_for.date, include_year=False)} "
            f"({status.bridge_for.weekday_pt})."
        )
    return summary_text


def format_business_days_result(result: BusinessDaysResult) -> str:
    formatted_end_date = format_br_date(result.end_date)
    end_weekday = WEEKDAYS_PT[result.end_date.weekday()]

    if result.start_date == result.end_date:
        if result.end_holiday is not None:
            return (
                f"A data {formatted_end_date} ({end_weekday}) é hoje e é feriado nacional "
                f"({result.end_holiday.name}). Faltam 0 dias úteis."
            )
        if result.end_is_weekend:
            return (
                f"A data {formatted_end_date} ({end_weekday}) é hoje (fim de semana). "
                "Faltam 0 dias úteis."
            )
        return (
            f"A data {formatted_end_date} ({end_weekday}) é hoje (dia útil). "
            "Faltam 0 dias úteis."
        )

    business_days_label = "dia útil" if result.business_days == 1 else "dias úteis"
    calendar_days_label = "dia corrido" if result.calendar_days == 1 else "dias corridos"

    if result.is_past:
        return (
            f"A data {formatted_end_date} ({end_weekday}) já passou há "
            f"{result.business_days} {business_days_label} "
            f"({result.calendar_days} {calendar_days_label})."
        )

    lines = [
        f"Faltam {result.business_days} {business_days_label} até "
        f"{formatted_end_date} ({end_weekday}) — "
        f"{result.calendar_days} {calendar_days_label}."
    ]

    if result.end_holiday is not None:
        lines.append(
            f"Atenção: {formatted_end_date} é feriado nacional ({result.end_holiday.name})."
        )
    elif result.end_is_weekend:
        lines.append(f"Atenção: {formatted_end_date} cai em um {end_weekday} (fim de semana).")

    lines.extend(
        _format_period_holiday_and_bridge_lines(
            result.weekday_holidays,
            result.bridges,
            holidays_label="Feriados em dias úteis no período",
        )
    )
    return "\n".join(lines)


def format_delivery_deadline_result(result: DeliveryDeadlineResult) -> str:
    formatted_target_date = format_br_date(result.target_date)
    target_weekday = WEEKDAYS_PT[result.target_date.weekday()]
    business_days_label = "dia útil" if result.business_days == 1 else "dias úteis"
    calendar_days_label = "dia corrido" if result.calendar_days == 1 else "dias corridos"

    lines = [
        f"Com prazo de {result.business_days} {business_days_label} a partir de "
        f"{format_br_date(result.start_date)}, a data prevista é "
        f"{formatted_target_date} ({target_weekday}) — "
        f"{result.calendar_days} {calendar_days_label}."
    ]
    lines.extend(
        _format_period_holiday_and_bridge_lines(
            result.weekday_holidays,
            result.bridges,
            holidays_label="Feriados descontados no período",
        )
    )
    return "\n".join(lines)
