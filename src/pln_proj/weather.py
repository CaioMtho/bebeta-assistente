from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import re
from typing import Any, Callable
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

GEOCODING_API_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEOUT_SECONDS = 10.0

WEEKDAYS_PT_SHORT = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)

WMO_WEATHER_CODES_PT: dict[int, str] = {
    0: "céu limpo",
    1: "predominantemente limpo",
    2: "parcialmente nublado",
    3: "nublado",
    45: "nevoeiro",
    48: "nevoeiro com geada",
    51: "garoa leve",
    53: "garoa moderada",
    55: "garoa forte",
    56: "garoa congelante leve",
    57: "garoa congelante forte",
    61: "chuva leve",
    63: "chuva moderada",
    65: "chuva forte",
    66: "chuva congelante leve",
    67: "chuva congelante forte",
    71: "neve leve",
    73: "neve moderada",
    75: "neve forte",
    77: "grãos de neve",
    80: "pancadas de chuva leves",
    81: "pancadas de chuva moderadas",
    82: "pancadas de chuva fortes",
    85: "pancadas de neve leves",
    86: "pancadas de neve fortes",
    95: "tempestade com trovoadas",
    96: "tempestade com granizo leve",
    99: "tempestade com granizo forte",
}

BRAZIL_STATE_NAMES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AP": "Amapá",
    "AM": "Amazonas",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais",
    "PA": "Pará",
    "PB": "Paraíba",
    "PR": "Paraná",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul",
    "RO": "Rondônia",
    "RR": "Roraima",
    "SC": "Santa Catarina",
    "SP": "São Paulo",
    "SE": "Sergipe",
    "TO": "Tocantins",
}

_STATE_SUFFIX_RE = re.compile(
    r"^(?P<city>.+?)(?:\s*,\s*|\s*[-–/]\s*|\s+)(?P<uf>[A-Za-z]{2})$"
)


class WeatherError(Exception):
    """Base error for weather lookups."""


class CityNotFoundError(WeatherError):
    """Raised when Open-Meteo geocoding finds no matching location."""


def _normalize_text(text: str) -> str:
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text.strip().lower())
        if not unicodedata.combining(ch)
    )


def describe_wmo_code(code: int | None) -> str:
    """Translate a WMO weather code into natural Brazilian Portuguese."""
    if code is None:
        return "condição indefinida"
    return WMO_WEATHER_CODES_PT.get(int(code), "condição indefinida")


def _format_pt_number(value: float, decimals: int = 1) -> str:
    if decimals == 0:
        return f"{round(value):.0f}"
    formatted = f"{value:.{decimals}f}".replace(".", ",")
    if formatted.endswith(",0"):
        return formatted[:-2]
    return formatted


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
        raise WeatherError(
            f"O serviço de clima retornou erro HTTP {exc.code}."
        ) from exc
    except urllib.error.URLError as exc:
        raise WeatherError(
            "Não foi possível conectar ao serviço de clima (Open-Meteo). Verifique sua conexão com a internet."
        ) from exc
    except TimeoutError as exc:
        raise WeatherError(
            "O serviço de clima demorou demais para responder. Tente novamente em instantes."
        ) from exc
    except OSError as exc:
        raise WeatherError(f"Erro de rede ao consultar o clima: {exc}") from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WeatherError("Resposta inválida recebida do serviço de clima.") from exc


@dataclass(frozen=True)
class GeoLocation:
    """Geographic location resolved by Open-Meteo Geocoding API."""

    name: str
    latitude: float
    longitude: float
    country: str = ""
    country_code: str = ""
    admin1: str = ""
    timezone: str = "auto"

    @property
    def display_name(self) -> str:
        parts = [self.name]
        if self.admin1 and _normalize_text(self.admin1) != _normalize_text(self.name):
            parts.append(self.admin1)
        elif self.country and self.country_code.upper() != "BR":
            parts.append(self.country)
        return ", ".join(parts)


@dataclass(frozen=True)
class CurrentWeather:
    """Current weather conditions returned by Open-Meteo."""

    temperature_c: float
    apparent_temperature_c: float | None
    humidity_pct: int | None
    precipitation_mm: float | None
    wind_speed_kmh: float | None
    weather_code: int | None
    description: str


@dataclass(frozen=True)
class DailyForecast:
    """Daily weather forecast entry returned by Open-Meteo."""

    date: datetime.date
    weather_code: int | None
    description: str
    temp_min_c: float
    temp_max_c: float
    precipitation_probability_pct: int | None = None
    precipitation_sum_mm: float | None = None


@dataclass(frozen=True)
class WeatherReport:
    """Combined current conditions and daily forecast for a location."""

    location: GeoLocation
    current: CurrentWeather
    daily: tuple[DailyForecast, ...]


def _split_city_and_uf(raw_city: str) -> tuple[str, str | None]:
    cleaned = " ".join(raw_city.strip().split())
    match = _STATE_SUFFIX_RE.match(cleaned)
    if match:
        candidate_uf = match.group("uf").upper()
        if candidate_uf in BRAZIL_STATE_NAMES:
            return match.group("city").strip(), candidate_uf
    return cleaned, None


def _select_best_location(
    results: list[dict[str, Any]],
    *,
    uf_hint: str | None = None,
) -> dict[str, Any]:
    if uf_hint:
        expected_state = _normalize_text(BRAZIL_STATE_NAMES[uf_hint])
        for item in results:
            if (
                str(item.get("country_code", "")).upper() == "BR"
                and _normalize_text(str(item.get("admin1", ""))) == expected_state
            ):
                return item

    brazil_matches = [
        item for item in results if str(item.get("country_code", "")).upper() == "BR"
    ]
    if brazil_matches:
        return brazil_matches[0]
    return results[0]


class WeatherService:
    """Client for Open-Meteo Geocoding and Forecast APIs (no API key required)."""

    def __init__(
        self,
        *,
        http_get_json: Callable[[str], Any] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._timeout = timeout
        self._http_get_json = http_get_json

    def _get_json(self, url: str) -> Any:
        if self._http_get_json is not None:
            return self._http_get_json(url)
        return _default_http_get_json(url, timeout=self._timeout)

    def geocode(self, city: str) -> GeoLocation:
        """Resolve a city name (optionally with Brazilian UF) into coordinates."""
        cleaned_input = " ".join(city.strip().split())
        if not cleaned_input:
            raise CityNotFoundError("Informe o nome de uma cidade para consultar o clima.")

        city_query, uf_hint = _split_city_and_uf(cleaned_input)
        params = urllib.parse.urlencode(
            {
                "name": city_query,
                "count": 10 if uf_hint else 5,
                "language": "pt",
                "format": "json",
            }
        )
        payload = self._get_json(f"{GEOCODING_API_URL}?{params}")
        results = payload.get("results") if isinstance(payload, dict) else None
        if not results:
            raise CityNotFoundError(
                f"Não encontrei a cidade '{cleaned_input}'. Tente informar o nome completo."
            )

        best = _select_best_location(results, uf_hint=uf_hint)
        return GeoLocation(
            name=str(best.get("name", city_query)),
            latitude=float(best["latitude"]),
            longitude=float(best["longitude"]),
            country=str(best.get("country", "")),
            country_code=str(best.get("country_code", "")),
            admin1=str(best.get("admin1", "")),
            timezone=str(best.get("timezone", "auto")),
        )

    def get_weather(self, city: str, *, forecast_days: int = 5) -> WeatherReport:
        """Fetch current weather and daily forecast for a city using Open-Meteo."""
        clamped_days = max(1, min(16, int(forecast_days)))
        location = self.geocode(city)
        params = urllib.parse.urlencode(
            {
                "latitude": f"{location.latitude:.4f}",
                "longitude": f"{location.longitude:.4f}",
                "current": (
                    "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,precipitation_sum"
                ),
                "timezone": "auto",
                "forecast_days": clamped_days,
            }
        )
        payload = self._get_json(f"{FORECAST_API_URL}?{params}")
        if not isinstance(payload, dict) or "current" not in payload:
            raise WeatherError(
                f"Não foi possível obter os dados de clima para {location.display_name}."
            )

        current_raw = payload["current"]
        current_code = (
            int(current_raw["weather_code"])
            if current_raw.get("weather_code") is not None
            else None
        )
        current = CurrentWeather(
            temperature_c=float(current_raw["temperature_2m"]),
            apparent_temperature_c=(
                float(current_raw["apparent_temperature"])
                if current_raw.get("apparent_temperature") is not None
                else None
            ),
            humidity_pct=(
                int(round(float(current_raw["relative_humidity_2m"])))
                if current_raw.get("relative_humidity_2m") is not None
                else None
            ),
            precipitation_mm=(
                float(current_raw["precipitation"])
                if current_raw.get("precipitation") is not None
                else None
            ),
            wind_speed_kmh=(
                float(current_raw["wind_speed_10m"])
                if current_raw.get("wind_speed_10m") is not None
                else None
            ),
            weather_code=current_code,
            description=describe_wmo_code(current_code),
        )

        daily_raw = payload.get("daily") or {}
        times = daily_raw.get("time") or []
        codes = daily_raw.get("weather_code") or []
        mins = daily_raw.get("temperature_2m_min") or []
        maxs = daily_raw.get("temperature_2m_max") or []
        probs = daily_raw.get("precipitation_probability_max") or []
        rains = daily_raw.get("precipitation_sum") or []

        daily_entries: list[DailyForecast] = []
        for idx, date_str in enumerate(times):
            try:
                parsed_date = datetime.date.fromisoformat(str(date_str))
            except ValueError:
                continue
            day_code = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else None
            t_min = float(mins[idx]) if idx < len(mins) and mins[idx] is not None else current.temperature_c
            t_max = float(maxs[idx]) if idx < len(maxs) and maxs[idx] is not None else current.temperature_c
            prob = (
                int(round(float(probs[idx])))
                if idx < len(probs) and probs[idx] is not None
                else None
            )
            rain = (
                float(rains[idx])
                if idx < len(rains) and rains[idx] is not None
                else None
            )
            daily_entries.append(
                DailyForecast(
                    date=parsed_date,
                    weather_code=day_code,
                    description=describe_wmo_code(day_code),
                    temp_min_c=t_min,
                    temp_max_c=t_max,
                    precipitation_probability_pct=prob,
                    precipitation_sum_mm=rain,
                )
            )

        return WeatherReport(
            location=location,
            current=current,
            daily=tuple(daily_entries),
        )


def format_current_weather(report: WeatherReport) -> str:
    """Format current weather (and today's summary) in natural Portuguese."""
    cur = report.current
    parts = [
        f"Agora em {report.location.display_name}: {_format_pt_number(cur.temperature_c)} °C"
    ]
    if cur.apparent_temperature_c is not None:
        parts[0] += f" (sensação de {_format_pt_number(cur.apparent_temperature_c)} °C)"
    parts.append(cur.description)
    if cur.humidity_pct is not None:
        parts.append(f"umidade de {cur.humidity_pct}%")
    if cur.wind_speed_kmh is not None:
        parts.append(f"vento a {_format_pt_number(cur.wind_speed_kmh, decimals=0)} km/h")

    sentence = ", ".join(parts) + "."
    if report.daily:
        today_fc = report.daily[0]
        rain_detail = ""
        if today_fc.precipitation_probability_pct is not None:
            rain_detail = f", chance de chuva de {today_fc.precipitation_probability_pct}%"
        sentence += (
            f" Hoje: mínima de {_format_pt_number(today_fc.temp_min_c, decimals=0)} °C "
            f"e máxima de {_format_pt_number(today_fc.temp_max_c, decimals=0)} °C{rain_detail}."
        )
    return sentence


def _relative_day_label(target_date: datetime.date, reference_date: datetime.date) -> str:
    delta = (target_date - reference_date).days
    weekday = WEEKDAYS_PT_SHORT[target_date.weekday()]
    date_br = target_date.strftime("%d/%m")
    if delta == 0:
        return f"hoje ({weekday}, {date_br})"
    if delta == 1:
        return f"amanhã ({weekday}, {date_br})"
    if delta == 2:
        return f"depois de amanhã ({weekday}, {date_br})"
    return f"{weekday}, {date_br}"


def format_day_forecast(
    report: WeatherReport,
    target_date: datetime.date,
    *,
    reference_date: datetime.date | None = None,
) -> str:
    """Format a single day's forecast from a WeatherReport."""
    ref = reference_date or datetime.date.today()
    matched = next((day for day in report.daily if day.date == target_date), None)
    if matched is None:
        return (
            f"Não há previsão disponível para {target_date.strftime('%d/%m/%Y')} em "
            f"{report.location.display_name}. O Open-Meteo oferece previsão para até 16 dias."
        )

    day_label = _relative_day_label(matched.date, ref)
    details = (
        f"Previsão para {day_label} em {report.location.display_name}: "
        f"{matched.description}, mínima de {_format_pt_number(matched.temp_min_c, decimals=0)} °C "
        f"e máxima de {_format_pt_number(matched.temp_max_c, decimals=0)} °C"
    )
    if matched.precipitation_probability_pct is not None:
        details += f", chance de chuva de {matched.precipitation_probability_pct}%"
    if matched.precipitation_sum_mm is not None and matched.precipitation_sum_mm > 0:
        details += f" ({_format_pt_number(matched.precipitation_sum_mm)} mm)"
    return details + "."


def format_multi_day_forecast(
    report: WeatherReport,
    *,
    days: int = 5,
    reference_date: datetime.date | None = None,
) -> str:
    """Format a multi-day weather forecast in clean lines."""
    if not report.daily:
        return format_current_weather(report)

    ref = reference_date or datetime.date.today()
    selected = report.daily[: max(1, days)]
    lines = [
        f"Previsão para os próximos {len(selected)} dia(s) em {report.location.display_name}:"
    ]
    for entry in selected:
        day_label = _relative_day_label(entry.date, ref)
        rain_part = (
            f" · chuva {entry.precipitation_probability_pct}%"
            if entry.precipitation_probability_pct is not None
            else ""
        )
        lines.append(
            f"- {day_label}: {entry.description}, "
            f"{_format_pt_number(entry.temp_min_c, decimals=0)} °C a "
            f"{_format_pt_number(entry.temp_max_c, decimals=0)} °C{rain_part}"
        )
    return "\n".join(lines)
