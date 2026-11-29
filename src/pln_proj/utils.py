from __future__ import annotations

import datetime
import json
from typing import Any
import unicodedata
import urllib.error
import urllib.request

DEFAULT_HTTP_TIMEOUT_SECONDS = 10.0
USER_AGENT = "bebeta-assistente/0.1"

WEEKDAYS_PT: tuple[str, ...] = (
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
)

MONTHS_PT: tuple[str, ...] = (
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


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )


def normalize_text(text: str) -> str:
    return strip_accents(text.strip().lower())


def format_br_date(date_value: datetime.date, *, include_year: bool = True) -> str:
    date_format = "%d/%m/%Y" if include_year else "%d/%m"
    return date_value.strftime(date_format)


def http_get_json(
    url: str,
    *,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    error_class: type[Exception],
    http_error_template: str,
    connection_error_message: str,
    timeout_error_message: str,
    network_error_prefix: str,
    invalid_json_message: str,
    status_messages: dict[int, str] | None = None,
) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        if status_messages and error.code in status_messages:
            raise error_class(status_messages[error.code]) from error
        raise error_class(http_error_template.format(code=error.code)) from error
    except urllib.error.URLError as error:
        raise error_class(connection_error_message) from error
    except TimeoutError as error:
        raise error_class(timeout_error_message) from error
    except OSError as error:
        raise error_class(f"{network_error_prefix}: {error}") from error

    try:
        return json.loads(response_body)
    except json.JSONDecodeError as error:
        raise error_class(invalid_json_message) from error
