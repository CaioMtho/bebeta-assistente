from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable
import unicodedata
import urllib.error
import urllib.request

BRASILAPI_FERIADOS_URL = "https://brasilapi.com.br/api/feriados/v1/{year}"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days
MAX_BUSINESS_DAYS_STEP = 3650

WEEKDAYS_PT = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)

MONTHS_PT = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)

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
    """Base error for BrasilAPI holiday queries."""


def _normalize_text(text: str) -> str:
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text.strip().lower())
        if not unicodedata.combining(ch)
    )


def _format_br_date(value: datetime.date, *, include_year: bool = True) -> str:
    return value.strftime("%d/%m/%Y" if include_year else "%d/%m")


def _default_http_get_json(url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "bebeta-assistente/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise HolidayError(
                "A BrasilAPI não possui feriados cadastrados para o ano informado."
            ) from exc
        if exc.code == 400:
            raise HolidayError("Ano inválido para consulta de feriados na BrasilAPI.") from exc
        raise HolidayError(
            f"A BrasilAPI retornou erro HTTP {exc.code} ao consultar feriados."
        ) from exc
    except urllib.error.URLError as exc:
        raise HolidayError(
            "Não foi possível conectar à BrasilAPI para consultar os feriados. Verifique sua conexão com a internet."
        ) from exc
    except TimeoutError as exc:
        raise HolidayError(
            "A BrasilAPI demorou demais para responder. Tente novamente em instantes."
        ) from exc
    except OSError as exc:
        raise HolidayError(f"Erro de rede ao consultar feriados: {exc}") from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HolidayError("Resposta inválida recebida da BrasilAPI.") from exc


@dataclass(frozen=True)
class Holiday:
    """Brazilian national holiday returned by BrasilAPI."""

    date: datetime.date
    name: str
    holiday_type: str = "national"

    @property
    def weekday_pt(self) -> str:
        return WEEKDAYS_PT[self.date.weekday()]


@dataclass(frozen=True)
class BridgeInfo:
    """Information about a holiday bridge ('emenda') or prolonged weekend ('feriadão')."""

    holiday: Holiday
    kind: str  # "emenda" (Tuesday/Thursday) or "prolongado" (Monday/Friday)
    bridge_date: datetime.date | None
    span_start: datetime.date
    span_end: datetime.date
    total_days: int

    def short_note(self) -> str:
        if self.kind == "emenda" and self.bridge_date is not None:
            bridge_weekday = WEEKDAYS_PT[self.bridge_date.weekday()]
            return (
                f"possível emenda na {bridge_weekday} "
                f"({_format_br_date(self.bridge_date, include_year=False)}), "
                f"formando {self.total_days} dias seguidos "
                f"({_format_br_date(self.span_start, include_year=False)} a "
                f"{_format_br_date(self.span_end, include_year=False)})"
            )
        return (
            f"feriado prolongado de {self.total_days} dias "
            f"({_format_br_date(self.span_start, include_year=False)} a "
            f"{_format_br_date(self.span_end, include_year=False)})"
        )


@dataclass(frozen=True)
class DateStatus:
    """Business-day, holiday, and bridge-day status for a specific date."""

    date: datetime.date
    is_business_day: bool
    is_weekend: bool
    holiday: Holiday | None = None
    bridge_for: Holiday | None = None
    holiday_bridge: BridgeInfo | None = None


@dataclass(frozen=True)
class BusinessDaysResult:
    """Result of counting business days between two dates."""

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
    """Result of adding N business days to a start date."""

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
    """Determine if a holiday creates an 'emenda' (Tue/Thu) or prolonged weekend (Mon/Fri)."""
    known_dates = holiday_dates or {holiday.date}
    weekday = holiday.date.weekday()

    if weekday == 1:  # Tuesday -> Monday bridge
        bridge_day = holiday.date - datetime.timedelta(days=1)
        if bridge_day not in known_dates:
            return BridgeInfo(
                holiday=holiday,
                kind="emenda",
                bridge_date=bridge_day,
                span_start=holiday.date - datetime.timedelta(days=3),
                span_end=holiday.date,
                total_days=4,
            )
        return BridgeInfo(
            holiday=holiday,
            kind="prolongado",
            bridge_date=None,
            span_start=holiday.date - datetime.timedelta(days=3),
            span_end=holiday.date,
            total_days=4,
        )

    if weekday == 3:  # Thursday -> Friday bridge
        bridge_day = holiday.date + datetime.timedelta(days=1)
        if bridge_day not in known_dates:
            return BridgeInfo(
                holiday=holiday,
                kind="emenda",
                bridge_date=bridge_day,
                span_start=holiday.date,
                span_end=holiday.date + datetime.timedelta(days=3),
                total_days=4,
            )
        return BridgeInfo(
            holiday=holiday,
            kind="prolongado",
            bridge_date=None,
            span_start=holiday.date,
            span_end=holiday.date + datetime.timedelta(days=3),
            total_days=4,
        )

    if weekday == 0:  # Monday -> Sat..Mon
        return BridgeInfo(
            holiday=holiday,
            kind="prolongado",
            bridge_date=None,
            span_start=holiday.date - datetime.timedelta(days=2),
            span_end=holiday.date,
            total_days=3,
        )

    if weekday == 4:  # Friday -> Fri..Sun
        return BridgeInfo(
            holiday=holiday,
            kind="prolongado",
            bridge_date=None,
            span_start=holiday.date,
            span_end=holiday.date + datetime.timedelta(days=2),
            total_days=3,
        )

    return None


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
    holidays.sort(key=lambda h: h.date)
    return tuple(holidays)


class HolidayService:
    """Client and calculator for Brazilian national holidays and business days via BrasilAPI."""

    def __init__(
        self,
        *,
        http_get_json: Callable[[str], Any] | None = None,
        cache_dir: Path | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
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
        return _default_http_get_json(url, timeout=self._timeout)

    def _cache_file(self, year: int) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"feriados_{year}.json"

    def _load_disk_cache(self, year: int) -> tuple[tuple[Holiday, ...] | None, bool]:
        """Return (holidays, is_fresh) from disk cache if available."""
        path = self._cache_file(year)
        if path is None or not path.exists():
            return None, False
        try:
            age = time.time() - path.stat().st_mtime
            payload = json.loads(path.read_text(encoding="utf-8"))
            holidays = _parse_holidays_payload(payload)
            return holidays, age <= self._cache_ttl_seconds
        except Exception:
            return None, False

    def _save_disk_cache(self, year: int, payload: Any) -> None:
        path = self._cache_file(year)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_holidays(self, year: int) -> tuple[Holiday, ...]:
        """Fetch and cache all Brazilian national holidays for a given year."""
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
        """Return a mapping of date -> Holiday covering start_year..end_year inclusive."""
        low, high = min(start_year, end_year), max(start_year, end_year)
        result: dict[datetime.date, Holiday] = {}
        for year in range(low, high + 1):
            for holiday in self.get_holidays(year):
                result[holiday.date] = holiday
        return result

    def next_holiday(
        self,
        reference_date: datetime.date | None = None,
    ) -> tuple[Holiday, BridgeInfo | None]:
        """Find the next national holiday on or after reference_date."""
        ref = reference_date or datetime.date.today()
        for year in (ref.year, ref.year + 1):
            holidays = self.get_holidays(year)
            date_set = {h.date for h in holidays}
            for holiday in holidays:
                if holiday.date >= ref:
                    return holiday, classify_holiday_bridge(holiday, date_set)
        raise HolidayError("Não foi possível localizar o próximo feriado nacional.")

    def find_bridges(
        self,
        year: int,
        *,
        from_date: datetime.date | None = None,
        only_emendas: bool = False,
    ) -> tuple[BridgeInfo, ...]:
        """Return holidays in `year` that allow an emenda (Tue/Thu) or prolonged weekend (Mon/Fri)."""
        holidays = self.get_holidays(year)
        date_set = {h.date for h in holidays}
        bridges: list[BridgeInfo] = []
        for holiday in holidays:
            if from_date is not None and holiday.date < from_date:
                continue
            info = classify_holiday_bridge(holiday, date_set)
            if info is None:
                continue
            if only_emendas and info.kind != "emenda":
                continue
            bridges.append(info)
        return tuple(bridges)

    def find_holiday_by_name(
        self,
        name_query: str,
        *,
        reference_date: datetime.date | None = None,
        year: int | None = None,
    ) -> Holiday | None:
        """Find the next matching national holiday by name or common Brazilian alias."""
        ref = reference_date or datetime.date.today()
        normalized_query = _normalize_text(name_query)
        if not normalized_query:
            return None

        search_terms = [normalized_query]
        for alias, targets in _HOLIDAY_ALIASES.items():
            if alias in normalized_query:
                search_terms.extend(targets)

        years = (year,) if year is not None else (ref.year, ref.year + 1)
        for target_year in years:
            for holiday in self.get_holidays(target_year):
                if year is None and holiday.date < ref:
                    continue
                norm_name = _normalize_text(holiday.name)
                if any(term in norm_name or norm_name in term for term in search_terms):
                    return holiday
        return None

    def check_date(self, target_date: datetime.date) -> DateStatus:
        """Check whether a date is a business day, weekend, national holiday, or bridge day."""
        years = {target_date.year}
        prev_day = target_date - datetime.timedelta(days=1)
        next_day = target_date + datetime.timedelta(days=1)
        years.update({prev_day.year, next_day.year})

        holiday_map = self.get_holiday_map(min(years), max(years))
        date_set = set(holiday_map.keys())

        holiday = holiday_map.get(target_date)
        is_weekend = target_date.weekday() >= 5
        is_business_day = (not is_weekend) and (holiday is None)

        bridge_for: Holiday | None = None
        if is_business_day:
            if target_date.weekday() == 0 and next_day in holiday_map:
                bridge_for = holiday_map[next_day]
            elif target_date.weekday() == 4 and prev_day in holiday_map:
                bridge_for = holiday_map[prev_day]

        holiday_bridge = (
            classify_holiday_bridge(holiday, date_set) if holiday is not None else None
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
        """Count business days in (start_date, end_date], excluding weekends and national holidays."""
        is_past = end_date < start_date
        low_date, high_date = (end_date, start_date) if is_past else (start_date, end_date)
        holiday_map = self.get_holiday_map(low_date.year, high_date.year)
        holiday_dates = set(holiday_map.keys())

        business_days = 0
        weekend_days = 0
        weekday_holidays: list[Holiday] = []
        all_holidays: list[Holiday] = []
        seen_bridge_holidays: set[datetime.date] = set()
        bridges: list[BridgeInfo] = []

        cursor = low_date + datetime.timedelta(days=1)
        while cursor <= high_date:
            holiday = holiday_map.get(cursor)
            if holiday is not None:
                all_holidays.append(holiday)
                if cursor.weekday() < 5:
                    weekday_holidays.append(holiday)
                bridge_info = classify_holiday_bridge(holiday, holiday_dates)
                if (
                    bridge_info is not None
                    and bridge_info.kind == "emenda"
                    and holiday.date not in seen_bridge_holidays
                ):
                    seen_bridge_holidays.add(holiday.date)
                    bridges.append(bridge_info)
            if cursor.weekday() >= 5:
                weekend_days += 1
            elif holiday is None:
                business_days += 1
            cursor += datetime.timedelta(days=1)

        # Also check if a bridge day itself falls inside the interval even when its holiday is adjacent.
        for holiday in holiday_map.values():
            bridge_info = classify_holiday_bridge(holiday, holiday_dates)
            if (
                bridge_info is not None
                and bridge_info.kind == "emenda"
                and bridge_info.bridge_date is not None
                and low_date < bridge_info.bridge_date <= high_date
                and holiday.date not in seen_bridge_holidays
            ):
                seen_bridge_holidays.add(holiday.date)
                bridges.append(bridge_info)

        bridges.sort(key=lambda item: item.holiday.date)

        return BusinessDaysResult(
            start_date=start_date,
            end_date=end_date,
            business_days=business_days,
            calendar_days=(high_date - low_date).days,
            weekend_days=weekend_days,
            weekday_holidays=tuple(weekday_holidays),
            all_holidays=tuple(all_holidays),
            bridges=tuple(bridges),
            end_holiday=holiday_map.get(end_date),
            end_is_weekend=end_date.weekday() >= 5,
            is_past=is_past,
        )

    def add_business_days(
        self,
        start_date: datetime.date,
        business_days: int,
    ) -> DeliveryDeadlineResult:
        """Compute the date N business days after start_date, skipping weekends and national holidays."""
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
        holiday_dates = set(holiday_map.keys())
        bridges: list[BridgeInfo] = []
        seen: set[datetime.date] = set()
        for holiday in holiday_map.values():
            info = classify_holiday_bridge(holiday, holiday_dates)
            if info is None or info.kind != "emenda":
                continue
            in_range = (start_date < holiday.date <= cursor) or (
                info.bridge_date is not None and start_date < info.bridge_date <= cursor
            )
            if in_range and holiday.date not in seen:
                seen.add(holiday.date)
                bridges.append(info)
        bridges.sort(key=lambda item: item.holiday.date)

        return DeliveryDeadlineResult(
            start_date=start_date,
            business_days=business_days,
            target_date=cursor,
            calendar_days=(cursor - start_date).days,
            weekday_holidays=tuple(weekday_holidays),
            bridges=tuple(bridges),
        )


def format_next_holiday(
    holiday: Holiday,
    bridge: BridgeInfo | None,
    *,
    reference_date: datetime.date,
    business_days_until: int | None = None,
) -> str:
    """Format the upcoming holiday summary including bridge/emenda alert."""
    delta = (holiday.date - reference_date).days
    date_str = _format_br_date(holiday.date)
    if delta == 0:
        lead = f"Hoje ({date_str}, {holiday.weekday_pt}) é feriado nacional: {holiday.name}!"
    elif delta == 1:
        lead = (
            f"O próximo feriado nacional é amanhã, {date_str} ({holiday.weekday_pt}): "
            f"{holiday.name}."
        )
    else:
        biz_part = ""
        if business_days_until is not None:
            biz_label = "dia útil" if business_days_until == 1 else "dias úteis"
            biz_part = f" ({business_days_until} {biz_label})"
        lead = (
            f"O próximo feriado nacional é {holiday.name}, em {date_str} ({holiday.weekday_pt}) "
            f"— faltam {delta} dias corridos{biz_part}."
        )

    if bridge is not None:
        if bridge.kind == "emenda":
            lead += f" Aviso de emenda: {bridge.short_note()}!"
        else:
            lead += f" Será um {bridge.short_note()}!"
    return lead


def format_holidays_list(
    holidays: tuple[Holiday, ...],
    *,
    year: int,
    month: int | None = None,
) -> str:
    """Format a list of national holidays with weekday and emenda/prolongado tags."""
    date_set = {h.date for h in holidays}
    filtered = [h for h in holidays if month is None or h.date.month == month]
    if not filtered:
        if month is not None:
            return f"Não há feriados nacionais em {MONTHS_PT[month - 1]} de {year}."
        return f"Não foram encontrados feriados nacionais para {year}."

    if month is not None:
        header = f"Feriados nacionais em {MONTHS_PT[month - 1]} de {year}:"
    else:
        header = f"Feriados nacionais do Brasil em {year} ({len(filtered)}):"

    lines = [header]
    for holiday in filtered:
        bridge = classify_holiday_bridge(holiday, date_set)
        tag = ""
        if bridge is not None:
            if bridge.kind == "emenda" and bridge.bridge_date is not None:
                bridge_day_name = WEEKDAYS_PT[bridge.bridge_date.weekday()]
                tag = f" [emenda na {bridge_day_name}, {_format_br_date(bridge.bridge_date, include_year=False)}]"
            else:
                tag = " [feriado prolongado]"
        lines.append(
            f"- {_format_br_date(holiday.date, include_year=False)} ({holiday.weekday_pt}): "
            f"{holiday.name}{tag}"
        )
    return "\n".join(lines)


def format_bridges_list(
    bridges: tuple[BridgeInfo, ...],
    *,
    year: int,
    from_date: datetime.date | None = None,
) -> str:
    """Format all bridge/emenda and prolonged-weekend holidays."""
    scope = f"restantes em {year}" if from_date is not None else f"em {year}"
    if not bridges:
        return f"Não há feriados com emenda ou prolongados {scope}."

    emendas = [b for b in bridges if b.kind == "emenda"]
    prolongados = [b for b in bridges if b.kind != "emenda"]

    lines = [f"Emendas e feriados prolongados {scope}:"]
    if emendas:
        lines.append("Possíveis emendas (terça/quinta):")
        for item in emendas:
            lines.append(
                f"- {_format_br_date(item.holiday.date, include_year=False)} "
                f"({item.holiday.weekday_pt}) - {item.holiday.name}: {item.short_note()}"
            )
    if prolongados:
        lines.append("Feriados prolongados:")
        for item in prolongados:
            lines.append(
                f"- {_format_br_date(item.holiday.date, include_year=False)} "
                f"({item.holiday.weekday_pt}) - {item.holiday.name}: {item.short_note()}"
            )
    return "\n".join(lines)


def format_date_status(status: DateStatus) -> str:
    """Format whether a date is a holiday, weekend, business day, or potential bridge day."""
    date_str = _format_br_date(status.date)
    weekday = WEEKDAYS_PT[status.date.weekday()]

    if status.holiday is not None:
        text = f"{date_str} ({weekday}) é feriado nacional: {status.holiday.name} (não é dia útil)."
        if status.holiday_bridge is not None:
            if status.holiday_bridge.kind == "emenda":
                text += f" Aviso de emenda: {status.holiday_bridge.short_note()}."
            else:
                text += f" Forma um {status.holiday_bridge.short_note()}."
        return text

    if status.is_weekend:
        return f"{date_str} ({weekday}) é fim de semana (não é dia útil)."

    text = f"{date_str} ({weekday}) é dia útil (não é feriado nacional)."
    if status.bridge_for is not None:
        text += (
            f" Atenção: há possibilidade de emenda com o feriado de "
            f"{status.bridge_for.name} em {_format_br_date(status.bridge_for.date, include_year=False)} "
            f"({status.bridge_for.weekday_pt})."
        )
    return text


def format_business_days_result(result: BusinessDaysResult) -> str:
    """Format a business-days countdown/deadline summary with holiday and emenda warnings."""
    end_str = _format_br_date(result.end_date)
    end_weekday = WEEKDAYS_PT[result.end_date.weekday()]

    if result.start_date == result.end_date:
        if result.end_holiday is not None:
            return (
                f"A data {end_str} ({end_weekday}) é hoje e é feriado nacional "
                f"({result.end_holiday.name}). Faltam 0 dias úteis."
            )
        if result.end_is_weekend:
            return f"A data {end_str} ({end_weekday}) é hoje (fim de semana). Faltam 0 dias úteis."
        return f"A data {end_str} ({end_weekday}) é hoje (dia útil). Faltam 0 dias úteis."

    biz_label = "dia útil" if result.business_days == 1 else "dias úteis"
    cal_label = "dia corrido" if result.calendar_days == 1 else "dias corridos"

    if result.is_past:
        return (
            f"A data {end_str} ({end_weekday}) já passou há "
            f"{result.business_days} {biz_label} ({result.calendar_days} {cal_label})."
        )

    lines = [
        f"Faltam {result.business_days} {biz_label} até {end_str} ({end_weekday}) "
        f"— {result.calendar_days} {cal_label}."
    ]

    if result.end_holiday is not None:
        lines.append(
            f"Atenção: {end_str} é feriado nacional ({result.end_holiday.name})."
        )
    elif result.end_is_weekend:
        lines.append(f"Atenção: {end_str} cai em um {end_weekday} (fim de semana).")

    if result.weekday_holidays:
        names = ", ".join(
            f"{h.name} ({_format_br_date(h.date, include_year=False)})"
            for h in result.weekday_holidays
        )
        lines.append(f"Feriados em dias úteis no período: {names}.")

    if result.bridges:
        bridge_notes = "; ".join(
            f"{b.holiday.name} ({_format_br_date(b.holiday.date, include_year=False)}): {b.short_note()}"
            for b in result.bridges
        )
        lines.append(f"Aviso de emenda no período: {bridge_notes}.")

    return "\n".join(lines)


def format_delivery_deadline_result(result: DeliveryDeadlineResult) -> str:
    """Format the result of adding N business days to a start date."""
    target_str = _format_br_date(result.target_date)
    target_weekday = WEEKDAYS_PT[result.target_date.weekday()]
    biz_label = "dia útil" if result.business_days == 1 else "dias úteis"
    cal_label = "dia corrido" if result.calendar_days == 1 else "dias corridos"

    lines = [
        f"Com prazo de {result.business_days} {biz_label} a partir de "
        f"{_format_br_date(result.start_date)}, a data prevista é "
        f"{target_str} ({target_weekday}) — {result.calendar_days} {cal_label}."
    ]
    if result.weekday_holidays:
        names = ", ".join(
            f"{h.name} ({_format_br_date(h.date, include_year=False)})"
            for h in result.weekday_holidays
        )
        lines.append(f"Feriados descontados no período: {names}.")
    if result.bridges:
        bridge_notes = "; ".join(
            f"{b.holiday.name} ({_format_br_date(b.holiday.date, include_year=False)}): {b.short_note()}"
            for b in result.bridges
        )
        lines.append(f"Aviso de emenda no período: {bridge_notes}.")
    return "\n".join(lines)
