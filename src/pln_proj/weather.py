from __future__ import annotations

from dataclasses import dataclass
import datetime
import re
from typing import Any, Callable
import urllib.parse

from pln_proj.utils import (
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    WEEKDAYS_PT,
    format_br_date,
    http_get_json,
    normalize_text,
)

GEOCODING_API_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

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
    r"^(?P<city>.+?)(?:\s*,\s*|\s*[-–/]\s*|\s+)(?P<state_code>[A-Za-z]{2})$"
)


class WeatherError(Exception):
    pass


class CityNotFoundError(WeatherError):
    pass


def describe_wmo_code(code: int | None) -> str:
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


@dataclass(frozen=True)
class GeoLocation:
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
        if self.admin1 and normalize_text(self.admin1) != normalize_text(self.name):
            parts.append(self.admin1)
        elif self.country and self.country_code.upper() != "BR":
            parts.append(self.country)
        return ", ".join(parts)


@dataclass(frozen=True)
class CurrentWeather:
    temperature_c: float
    apparent_temperature_c: float | None
    humidity_pct: int | None
    precipitation_mm: float | None
    wind_speed_kmh: float | None
    weather_code: int | None
    description: str


@dataclass(frozen=True)
class DailyForecast:
    date: datetime.date
    weather_code: int | None
    description: str
    temp_min_c: float
    temp_max_c: float
    precipitation_probability_pct: int | None = None
    precipitation_sum_mm: float | None = None


@dataclass(frozen=True)
class WeatherReport:
    location: GeoLocation
    current: CurrentWeather
    daily: tuple[DailyForecast, ...]


def _split_city_and_state_code(city_text: str) -> tuple[str, str | None]:
    cleaned = " ".join(city_text.strip().split())
    match = _STATE_SUFFIX_RE.match(cleaned)
    if match:
        candidate_state_code = match.group("state_code").upper()
        if candidate_state_code in BRAZIL_STATE_NAMES:
            return match.group("city").strip(), candidate_state_code
    return cleaned, None


def _select_best_location(
    results: list[dict[str, Any]],
    *,
    state_code_hint: str | None = None,
) -> dict[str, Any]:
    if state_code_hint:
        expected_state = normalize_text(BRAZIL_STATE_NAMES[state_code_hint])
        for item in results:
            if (
                str(item.get("country_code", "")).upper() == "BR"
                and normalize_text(str(item.get("admin1", ""))) == expected_state
            ):
                return item

    brazil_matches = [
        item for item in results if str(item.get("country_code", "")).upper() == "BR"
    ]
    if brazil_matches:
        return brazil_matches[0]
    return results[0]


class WeatherService:
    def __init__(
        self,
        *,
        http_get_json: Callable[[str], Any] | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self._timeout = timeout
        self._http_get_json = http_get_json

    def _get_json(self, url: str) -> Any:
        if self._http_get_json is not None:
            return self._http_get_json(url)
        return http_get_json(
            url,
            timeout=self._timeout,
            error_class=WeatherError,
            http_error_template="O serviço de clima retornou erro HTTP {code}.",
            connection_error_message=(
                "Não foi possível conectar ao serviço de clima (Open-Meteo). "
                "Verifique sua conexão com a internet."
            ),
            timeout_error_message=(
                "O serviço de clima demorou demais para responder. Tente novamente em instantes."
            ),
            network_error_prefix="Erro de rede ao consultar o clima",
            invalid_json_message="Resposta inválida recebida do serviço de clima.",
        )

    def geocode(self, city: str) -> GeoLocation:
        cleaned_input = " ".join(city.strip().split())
        if not cleaned_input:
            raise CityNotFoundError("Informe o nome de uma cidade para consultar o clima.")

        city_query, state_code_hint = _split_city_and_state_code(cleaned_input)
        params = urllib.parse.urlencode(
            {
                "name": city_query,
                "count": 10 if state_code_hint else 5,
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

        best_match = _select_best_location(results, state_code_hint=state_code_hint)
        return GeoLocation(
            name=str(best_match.get("name", city_query)),
            latitude=float(best_match["latitude"]),
            longitude=float(best_match["longitude"]),
            country=str(best_match.get("country", "")),
            country_code=str(best_match.get("country_code", "")),
            admin1=str(best_match.get("admin1", "")),
            timezone=str(best_match.get("timezone", "auto")),
        )

    def get_weather(self, city: str, *, forecast_days: int = 5) -> WeatherReport:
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

        current_payload = payload["current"]
        current_code = (
            int(current_payload["weather_code"])
            if current_payload.get("weather_code") is not None
            else None
        )
        current = CurrentWeather(
            temperature_c=float(current_payload["temperature_2m"]),
            apparent_temperature_c=(
                float(current_payload["apparent_temperature"])
                if current_payload.get("apparent_temperature") is not None
                else None
            ),
            humidity_pct=(
                int(round(float(current_payload["relative_humidity_2m"])))
                if current_payload.get("relative_humidity_2m") is not None
                else None
            ),
            precipitation_mm=(
                float(current_payload["precipitation"])
                if current_payload.get("precipitation") is not None
                else None
            ),
            wind_speed_kmh=(
                float(current_payload["wind_speed_10m"])
                if current_payload.get("wind_speed_10m") is not None
                else None
            ),
            weather_code=current_code,
            description=describe_wmo_code(current_code),
        )

        daily_payload = payload.get("daily") or {}
        date_strings = daily_payload.get("time") or []
        weather_codes = daily_payload.get("weather_code") or []
        min_temperatures = daily_payload.get("temperature_2m_min") or []
        max_temperatures = daily_payload.get("temperature_2m_max") or []
        rain_probabilities = daily_payload.get("precipitation_probability_max") or []
        precipitation_totals = daily_payload.get("precipitation_sum") or []

        daily_entries: list[DailyForecast] = []
        for day_index, date_text in enumerate(date_strings):
            try:
                parsed_date = datetime.date.fromisoformat(str(date_text))
            except ValueError:
                continue
            day_code = (
                int(weather_codes[day_index])
                if day_index < len(weather_codes) and weather_codes[day_index] is not None
                else None
            )
            temp_min_c = (
                float(min_temperatures[day_index])
                if day_index < len(min_temperatures) and min_temperatures[day_index] is not None
                else current.temperature_c
            )
            temp_max_c = (
                float(max_temperatures[day_index])
                if day_index < len(max_temperatures) and max_temperatures[day_index] is not None
                else current.temperature_c
            )
            rain_probability = (
                int(round(float(rain_probabilities[day_index])))
                if day_index < len(rain_probabilities)
                and rain_probabilities[day_index] is not None
                else None
            )
            precipitation_mm = (
                float(precipitation_totals[day_index])
                if day_index < len(precipitation_totals)
                and precipitation_totals[day_index] is not None
                else None
            )
            daily_entries.append(
                DailyForecast(
                    date=parsed_date,
                    weather_code=day_code,
                    description=describe_wmo_code(day_code),
                    temp_min_c=temp_min_c,
                    temp_max_c=temp_max_c,
                    precipitation_probability_pct=rain_probability,
                    precipitation_sum_mm=precipitation_mm,
                )
            )

        return WeatherReport(
            location=location,
            current=current,
            daily=tuple(daily_entries),
        )


def _format_forecast_range_clauses(forecast: DailyForecast) -> str:
    clauses = (
        f"mínima de {_format_pt_number(forecast.temp_min_c, decimals=0)} °C "
        f"e máxima de {_format_pt_number(forecast.temp_max_c, decimals=0)} °C"
    )
    if forecast.precipitation_probability_pct is not None:
        clauses += f", chance de chuva de {forecast.precipitation_probability_pct}%"
    return clauses


def format_current_weather(report: WeatherReport) -> str:
    current = report.current
    parts = [
        f"Agora em {report.location.display_name}: {_format_pt_number(current.temperature_c)} °C"
    ]
    if current.apparent_temperature_c is not None:
        parts[0] += f" (sensação de {_format_pt_number(current.apparent_temperature_c)} °C)"
    parts.append(current.description)
    if current.humidity_pct is not None:
        parts.append(f"umidade de {current.humidity_pct}%")
    if current.wind_speed_kmh is not None:
        parts.append(f"vento a {_format_pt_number(current.wind_speed_kmh, decimals=0)} km/h")

    sentence = ", ".join(parts) + "."
    if report.daily:
        today_forecast = report.daily[0]
        sentence += f" Hoje: {_format_forecast_range_clauses(today_forecast)}."
    return sentence


def _relative_day_label(target_date: datetime.date, reference_date: datetime.date) -> str:
    days_ahead = (target_date - reference_date).days
    weekday = WEEKDAYS_PT[target_date.weekday()]
    formatted_date = format_br_date(target_date, include_year=False)
    if days_ahead == 0:
        return f"hoje ({weekday}, {formatted_date})"
    if days_ahead == 1:
        return f"amanhã ({weekday}, {formatted_date})"
    if days_ahead == 2:
        return f"depois de amanhã ({weekday}, {formatted_date})"
    return f"{weekday}, {formatted_date}"


def format_day_forecast(
    report: WeatherReport,
    target_date: datetime.date,
    *,
    reference_date: datetime.date | None = None,
) -> str:
    reference_date = reference_date or datetime.date.today()
    matched = next((day for day in report.daily if day.date == target_date), None)
    if matched is None:
        return (
            f"Não há previsão disponível para {format_br_date(target_date)} em "
            f"{report.location.display_name}. O Open-Meteo oferece previsão para até 16 dias."
        )

    day_label = _relative_day_label(matched.date, reference_date)
    details = (
        f"Previsão para {day_label} em {report.location.display_name}: "
        f"{matched.description}, {_format_forecast_range_clauses(matched)}"
    )
    if matched.precipitation_sum_mm is not None and matched.precipitation_sum_mm > 0:
        details += f" ({_format_pt_number(matched.precipitation_sum_mm)} mm)"
    return details + "."


def format_multi_day_forecast(
    report: WeatherReport,
    *,
    days: int = 5,
    reference_date: datetime.date | None = None,
) -> str:
    if not report.daily:
        return format_current_weather(report)

    reference_date = reference_date or datetime.date.today()
    selected = report.daily[: max(1, days)]
    lines = [
        f"Previsão para os próximos {len(selected)} dia(s) em {report.location.display_name}:"
    ]
    for entry in selected:
        day_label = _relative_day_label(entry.date, reference_date)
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
