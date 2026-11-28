from __future__ import annotations

import datetime
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

if importlib.util.find_spec("numpy") is None:  # pragma: no cover
    sys.modules.setdefault("numpy", types.ModuleType("numpy"))

from pln_proj.assistant import AssistantService
from pln_proj.config import AppConfig
from pln_proj.holidays import HolidayError, HolidayService
from pln_proj.intents import INTENT_SPECS, IntentId
from pln_proj.nlu import IntentMatch, extract_slots
from pln_proj.storage import ChatHistoryRepository, Database, NoteRepository
from pln_proj.weather import WeatherError, WeatherService

SAMPLE_2026 = [
    {"date": "2026-01-01", "name": "Confraternização universal", "type": "national"},
    {"date": "2026-04-21", "name": "Tiradentes", "type": "national"},
    {"date": "2026-05-01", "name": "Dia do trabalho", "type": "national"},
    {"date": "2026-06-04", "name": "Corpus Christi", "type": "national"},
    {"date": "2026-12-25", "name": "Natal", "type": "national"},
]

SAMPLE_2027 = [
    {"date": "2027-01-01", "name": "Confraternização universal", "type": "national"},
    {"date": "2027-04-21", "name": "Tiradentes", "type": "national"},
]


class FakeClassifier:
    """Deterministic intent classifier for testing AssistantService dispatch and dialog flows."""

    def __init__(self, mapping: dict[str, IntentId]) -> None:
        self.mapping = mapping

    def classify(self, text: str) -> IntentMatch:
        intent = self.mapping.get(text, IntentId.DESCONHECIDO)
        return IntentMatch(intent=intent, confidence=0.92, best_anchor=text)

    def rank_texts(self, query: str, candidates: list[str]) -> list[tuple[int, float]]:
        return []


def _fake_weather_http(url: str) -> dict:
    if "geocoding-api.open-meteo.com" in url:
        if "Inexistente" in url:
            return {}
        return {
            "results": [
                {
                    "name": "São Paulo",
                    "latitude": -23.5475,
                    "longitude": -46.6361,
                    "country": "Brasil",
                    "country_code": "BR",
                    "admin1": "São Paulo",
                    "timezone": "America/Sao_Paulo",
                }
            ]
        }
    return {
        "current": {
            "temperature_2m": 22.0,
            "apparent_temperature": 23.5,
            "relative_humidity_2m": 60,
            "precipitation": 0.0,
            "weather_code": 1,
            "wind_speed_10m": 10.0,
        },
        "daily": {
            "time": ["2026-04-15", "2026-04-16", "2026-04-17", "2026-04-18", "2026-04-19"],
            "weather_code": [1, 63, 2, 0, 80],
            "temperature_2m_min": [16.0, 15.0, 17.0, 18.0, 17.5],
            "temperature_2m_max": [26.0, 22.0, 27.0, 29.0, 25.0],
            "precipitation_probability_max": [10, 85, 20, 5, 60],
            "precipitation_sum": [0.0, 12.4, 0.0, 0.0, 4.0],
        },
    }


def _fake_holidays_http(url: str) -> list[dict]:
    if url.endswith("/2026"):
        return SAMPLE_2026
    if url.endswith("/2027"):
        return SAMPLE_2027
    raise HolidayError("Ano não encontrado")


class AssistantWeatherAndHolidaysTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        self.db = Database(self.db_path)
        self.notes = NoteRepository(self.db)
        self.history = ChatHistoryRepository(self.db)
        self.today = datetime.date(2026, 4, 15)  # Wednesday

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _build_assistant(
        self,
        mapping: dict[str, IntentId],
        *,
        default_city: str | None = None,
        weather_http=_fake_weather_http,
        holiday_http=_fake_holidays_http,
        today: datetime.date | None = None,
    ) -> AssistantService:
        ref_date = today or self.today
        return AssistantService(
            classifier=FakeClassifier(mapping),  # type: ignore[arg-type]
            notes=self.notes,
            history=self.history,
            open_browser=False,
            weather_service=WeatherService(http_get_json=weather_http),
            holiday_service=HolidayService(http_get_json=holiday_http),
            default_city=default_city,
            today_provider=lambda: ref_date,
        )

    def test_intent_specs_include_new_intents(self) -> None:
        ids = {spec.id for spec in INTENT_SPECS}
        self.assertIn(IntentId.CLIMA, ids)
        self.assertIn(IntentId.FERIADOS, ids)
        self.assertIn(IntentId.DIAS_UTEIS, ids)

    def test_search_slot_extraction(self) -> None:
        self.assertEqual(extract_slots(IntentId.PESQUISAR, "pesquisar sobre python").query, "python")
        self.assertEqual(
            extract_slots(IntentId.PESQUISAR, "buscar receita no google").query, "receita"
        )
        self.assertEqual(
            extract_slots(IntentId.PESQUISAR, "procurar documentação na internet").query,
            "documentação",
        )

    def test_notes_slot_extraction_edge_cases(self) -> None:
        self.assertEqual(
            extract_slots(IntentId.ANOTAR, "anotar pagar conta de luz").content,
            "pagar conta de luz",
        )
        self.assertEqual(
            extract_slots(IntentId.ANOTAR, "adicionar lembrete comprar pão").content,
            "comprar pão",
        )
        self.assertIsNone(extract_slots(IntentId.CONCLUIR_ANOTACAO, "concluir anotação").query)
        self.assertIsNone(extract_slots(IntentId.EXCLUIR_ANOTACAO, "apagar anotação").query)
        self.assertIsNone(extract_slots(IntentId.ATUALIZAR_ANOTACAO, "editar anotação").query)
        self.assertEqual(
            extract_slots(IntentId.CONCLUIR_ANOTACAO, "já fiz a nota dos ovos").query,
            "ovos",
        )
        self.assertEqual(
            extract_slots(IntentId.CONCLUIR_ANOTACAO, "marcar lembrete 99 como concluído").note_id,
            99,
        )

    def test_config_reads_default_city_and_timeout(self) -> None:
        old_city = os.environ.get("PLN_DEFAULT_CITY")
        old_timeout = os.environ.get("PLN_HTTP_TIMEOUT")
        try:
            os.environ["PLN_DEFAULT_CITY"] = "Curitiba"
            os.environ["PLN_HTTP_TIMEOUT"] = "15"
            cfg = AppConfig.from_env()
            self.assertEqual(cfg.default_city, "Curitiba")
            self.assertEqual(cfg.http_timeout, 15.0)
        finally:
            if old_city is None:
                os.environ.pop("PLN_DEFAULT_CITY", None)
            else:
                os.environ["PLN_DEFAULT_CITY"] = old_city
            if old_timeout is None:
                os.environ.pop("PLN_HTTP_TIMEOUT", None)
            else:
                os.environ["PLN_HTTP_TIMEOUT"] = old_timeout

    def test_weather_current_forecast_and_multiturn_city(self) -> None:
        assistant = self._build_assistant(
            {
                "como está o tempo em São Paulo?": IntentId.CLIMA,
                "previsão para amanhã": IntentId.CLIMA,
                "previsão para os próximos 3 dias em São Paulo": IntentId.CLIMA,
            }
        )

        r1 = assistant.handle_message("como está o tempo em São Paulo?")
        self.assertEqual(r1.intent, IntentId.CLIMA.value)
        self.assertIn("22 °C", r1.text)
        self.assertIn("predominantemente limpo", r1.text)

        # Multi-turn: asks for city, preserves "amanhã" target_date!
        r2 = assistant.handle_message("previsão para amanhã")
        self.assertIsNotNone(assistant.pending)
        self.assertIn("Para qual cidade", r2.text)

        r3 = assistant.handle_message("em São Paulo")
        self.assertIsNone(assistant.pending)
        self.assertIn("amanhã (quinta-feira, 16/04)", r3.text)
        self.assertIn("chuva moderada", r3.text)
        self.assertIn("85%", r3.text)

        r4 = assistant.handle_message("previsão para os próximos 3 dias em São Paulo")
        self.assertIn("próximos 3 dia(s)", r4.text)

    def test_weather_default_city_and_error_handling(self) -> None:
        assistant = self._build_assistant(
            {"como está o clima?": IntentId.CLIMA},
            default_city="São Paulo",
        )
        r = assistant.handle_message("como está o clima?")
        self.assertIsNone(assistant.pending)
        self.assertIn("São Paulo", r.text)

        def broken_http(_url: str):
            raise WeatherError("Open-Meteo indisponível")

        err_assistant = self._build_assistant(
            {"clima em São Paulo": IntentId.CLIMA},
            weather_http=broken_http,
        )
        r_err = err_assistant.handle_message("clima em São Paulo")
        self.assertIn("Open-Meteo indisponível", r_err.text)

    def test_holidays_next_bridges_list_and_check_date(self) -> None:
        assistant = self._build_assistant(
            {
                "qual o próximo feriado?": IntentId.FERIADOS,
                "quais feriados têm emenda?": IntentId.FERIADOS,
                "feriados de 2026": IntentId.FERIADOS,
                "dia 20/04/2026 é feriado?": IntentId.FERIADOS,
            }
        )

        r_next = assistant.handle_message("qual o próximo feriado?")
        self.assertEqual(r_next.intent, IntentId.FERIADOS.value)
        self.assertIn("Tiradentes", r_next.text)
        self.assertIn("Aviso de emenda", r_next.text)

        r_bridges = assistant.handle_message("quais feriados têm emenda?")
        self.assertIn("Tiradentes", r_bridges.text)
        self.assertIn("Corpus Christi", r_bridges.text)

        r_list = assistant.handle_message("feriados de 2026")
        self.assertIn("Feriados nacionais do Brasil em 2026", r_list.text)
        self.assertIn("Natal", r_list.text)

        r_check = assistant.handle_message("dia 20/04/2026 é feriado?")
        self.assertIn("dia útil", r_check.text)
        self.assertIn("possibilidade de emenda", r_check.text)

    def test_business_days_countdown_deadline_and_multiturn(self) -> None:
        assistant = self._build_assistant(
            {
                "quantos dias úteis faltam para a entrega em 24/04/2026?": IntentId.DIAS_UTEIS,
                "prazo de 5 dias úteis": IntentId.DIAS_UTEIS,
                "calcular dias úteis": IntentId.DIAS_UTEIS,
                "amanhã é dia útil?": IntentId.DIAS_UTEIS,
            }
        )

        # From Wed 15/04 to Fri 24/04: 16(1), 17(2), 20(3), 21 Tiradentes(skip), 22(4), 23(5), 24(6)
        r_count = assistant.handle_message("quantos dias úteis faltam para a entrega em 24/04/2026?")
        self.assertEqual(r_count.intent, IntentId.DIAS_UTEIS.value)
        self.assertIn("Faltam 6 dias úteis", r_count.text)
        self.assertIn("Tiradentes", r_count.text)
        self.assertIn("Aviso de emenda", r_count.text)

        # From Wed 15/04 + 5 business days: 16(1), 17(2), 20(3), 21 skip, 22(4), 23(5) -> 23/04/2026
        r_add = assistant.handle_message("prazo de 5 dias úteis")
        self.assertIn("23/04/2026", r_add.text)
        self.assertIn("Tiradentes", r_add.text)

        r_check = assistant.handle_message("amanhã é dia útil?")
        self.assertIn("16/04/2026", r_check.text)
        self.assertIn("é dia útil", r_check.text)

        # Missing target -> multi-turn prompt
        r_ask = assistant.handle_message("calcular dias úteis")
        self.assertIsNotNone(assistant.pending)
        self.assertIn("Para qual data", r_ask.text)

        r_reply = assistant.handle_message("24/04/2026")
        self.assertIsNone(assistant.pending)
        self.assertIn("Faltam 6 dias úteis", r_reply.text)


if __name__ == "__main__":
    unittest.main()
