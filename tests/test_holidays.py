from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest

from pln_proj.holidays import (
    Holiday,
    HolidayError,
    HolidayService,
    classify_holiday_bridge,
    format_bridges_list,
    format_business_days_result,
    format_date_status,
    format_delivery_deadline_result,
    format_holidays_list,
    format_next_holiday,
)

SAMPLE_2026 = [
    {"date": "2026-01-01", "name": "Confraternização universal", "type": "national"},  # Thu (emenda Fri 02/01)
    {"date": "2026-04-03", "name": "Paixão de Cristo", "type": "national"},            # Fri (prolongado)
    {"date": "2026-04-21", "name": "Tiradentes", "type": "national"},                  # Tue (emenda Mon 20/04)
    {"date": "2026-05-01", "name": "Dia do trabalho", "type": "national"},             # Fri (prolongado)
    {"date": "2026-06-04", "name": "Corpus Christi", "type": "national"},              # Thu (emenda Fri 05/06)
    {"date": "2026-09-07", "name": "Independência do Brasil", "type": "national"},     # Mon (prolongado)
    {"date": "2026-10-12", "name": "Nossa Senhora Aparecida", "type": "national"},     # Mon (prolongado)
    {"date": "2026-11-02", "name": "Finados", "type": "national"},                     # Mon (prolongado)
    {"date": "2026-11-15", "name": "Proclamação da República", "type": "national"},    # Sun (weekend)
    {"date": "2026-11-20", "name": "Dia da Consciência Negra", "type": "national"},    # Fri (prolongado)
    {"date": "2026-12-25", "name": "Natal", "type": "national"},                       # Fri (prolongado)
]

SAMPLE_2027 = [
    {"date": "2027-01-01", "name": "Confraternização universal", "type": "national"},  # Fri (prolongado)
    {"date": "2027-04-21", "name": "Tiradentes", "type": "national"},                  # Wed (no bridge)
]


def _make_fake_api(call_log: list[str] | None = None):
    def fake_get(url: str):
        if call_log is not None:
            call_log.append(url)
        if url.endswith("/2026"):
            return SAMPLE_2026
        if url.endswith("/2027"):
            return SAMPLE_2027
        raise HolidayError(f"Ano não mockado: {url}")

    return fake_get


class HolidayServiceTests(unittest.TestCase):
    def test_classify_bridges_emenda_prolongado_and_none(self) -> None:
        tiradentes_tue = Holiday(datetime.date(2026, 4, 21), "Tiradentes")
        bridge_tue = classify_holiday_bridge(tiradentes_tue)
        self.assertIsNotNone(bridge_tue)
        assert bridge_tue is not None
        self.assertEqual(bridge_tue.kind, "emenda")
        self.assertEqual(bridge_tue.bridge_date, datetime.date(2026, 4, 20))
        self.assertEqual(bridge_tue.total_days, 4)

        ano_novo_thu = Holiday(datetime.date(2026, 1, 1), "Confraternização universal")
        bridge_thu = classify_holiday_bridge(ano_novo_thu)
        self.assertIsNotNone(bridge_thu)
        assert bridge_thu is not None
        self.assertEqual(bridge_thu.kind, "emenda")
        self.assertEqual(bridge_thu.bridge_date, datetime.date(2026, 1, 2))
        self.assertEqual(bridge_thu.total_days, 4)

        natal_fri = Holiday(datetime.date(2026, 12, 25), "Natal")
        bridge_fri = classify_holiday_bridge(natal_fri)
        self.assertIsNotNone(bridge_fri)
        assert bridge_fri is not None
        self.assertEqual(bridge_fri.kind, "prolongado")
        self.assertIsNone(bridge_fri.bridge_date)
        self.assertEqual(bridge_fri.total_days, 3)

        wed_holiday = Holiday(datetime.date(2027, 4, 21), "Tiradentes")
        self.assertIsNone(classify_holiday_bridge(wed_holiday))

        sun_holiday = Holiday(datetime.date(2026, 11, 15), "Proclamação da República")
        self.assertIsNone(classify_holiday_bridge(sun_holiday))

    def test_memory_and_disk_cache_with_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            calls: list[str] = []
            service = HolidayService(http_get_json=_make_fake_api(calls), cache_dir=cache_dir)

            h1 = service.get_holidays(2026)
            h2 = service.get_holidays(2026)
            self.assertEqual(len(h1), len(SAMPLE_2026))
            self.assertEqual(h1, h2)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], "https://brasilapi.com.br/api/feriados/v1/2026")

            # New instance reads fresh disk cache without hitting HTTP.
            calls2: list[str] = []
            service2 = HolidayService(http_get_json=_make_fake_api(calls2), cache_dir=cache_dir)
            self.assertEqual(len(service2.get_holidays(2026)), len(SAMPLE_2026))
            self.assertEqual(calls2, [])

            # Expire disk cache and simulate offline failure -> falls back to stale cache.
            cache_file = cache_dir / "feriados_2026.json"
            old_ts = 1_000_000_000
            os.utime(cache_file, (old_ts, old_ts))

            def failing_get(_url: str):
                raise HolidayError("sem internet")

            service3 = HolidayService(
                http_get_json=failing_get,
                cache_dir=cache_dir,
                cache_ttl_seconds=60,
            )
            fallback = service3.get_holidays(2026)
            self.assertEqual(len(fallback), len(SAMPLE_2026))

    def test_next_holiday_and_year_rollover(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())

        holiday, bridge = service.next_holiday(datetime.date(2026, 4, 15))
        self.assertEqual(holiday.name, "Tiradentes")
        self.assertEqual(holiday.date, datetime.date(2026, 4, 21))
        self.assertIsNotNone(bridge)
        assert bridge is not None
        self.assertEqual(bridge.kind, "emenda")
        text = format_next_holiday(
            holiday,
            bridge,
            reference_date=datetime.date(2026, 4, 15),
            business_days_until=3,
        )
        self.assertIn("Tiradentes", text)
        self.assertIn("Aviso de emenda", text)
        self.assertIn("20/04", text)

        # After Dec 25, 2026 -> rolls over to Jan 1, 2027.
        next_h, next_bridge = service.next_holiday(datetime.date(2026, 12, 26))
        self.assertEqual(next_h.date, datetime.date(2027, 1, 1))
        self.assertIsNotNone(next_bridge)

    def test_check_date_detects_holiday_weekend_business_day_and_bridge_day(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())

        # Monday 20/04/2026 is a business day right before Tuesday Tiradentes -> bridge alert!
        mon_before_tue = service.check_date(datetime.date(2026, 4, 20))
        self.assertTrue(mon_before_tue.is_business_day)
        self.assertIsNotNone(mon_before_tue.bridge_for)
        assert mon_before_tue.bridge_for is not None
        self.assertEqual(mon_before_tue.bridge_for.name, "Tiradentes")
        status_text = format_date_status(mon_before_tue)
        self.assertIn("dia útil", status_text)
        self.assertIn("possibilidade de emenda", status_text)
        self.assertIn("Tiradentes", status_text)

        # Friday 05/06/2026 right after Thursday Corpus Christi -> bridge alert!
        fri_after_thu = service.check_date(datetime.date(2026, 6, 5))
        self.assertTrue(fri_after_thu.is_business_day)
        self.assertIsNotNone(fri_after_thu.bridge_for)

        # Holiday itself
        tiradentes = service.check_date(datetime.date(2026, 4, 21))
        self.assertFalse(tiradentes.is_business_day)
        self.assertIsNotNone(tiradentes.holiday)
        self.assertIn("feriado nacional", format_date_status(tiradentes))

        # Weekend
        sat = service.check_date(datetime.date(2026, 11, 28))
        self.assertFalse(sat.is_business_day)
        self.assertTrue(sat.is_weekend)

    def test_calculate_business_days_across_holidays_bridges_and_year_boundary(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())

        # Mon 2026-04-13 to Fri 2026-04-24:
        # Days in (13, 24]: Tue 14 (1), Wed 15 (2), Thu 16 (3), Fri 17 (4),
        # Sat 18, Sun 19, Mon 20 (5), Tue 21 Tiradentes (holiday), Wed 22 (6), Thu 23 (7), Fri 24 (8).
        res = service.calculate_business_days(
            datetime.date(2026, 4, 13), datetime.date(2026, 4, 24)
        )
        self.assertEqual(res.business_days, 8)
        self.assertEqual(res.calendar_days, 11)
        self.assertEqual([h.name for h in res.weekday_holidays], ["Tiradentes"])
        self.assertEqual(len(res.bridges), 1)
        self.assertEqual(res.bridges[0].holiday.name, "Tiradentes")
        formatted = format_business_days_result(res)
        self.assertIn("Faltam 8 dias úteis", formatted)
        self.assertIn("Tiradentes", formatted)
        self.assertIn("Aviso de emenda", formatted)

        # Cross-year: Wed 2026-12-23 to Mon 2027-01-04
        # 24 (1), 25 Natal (skip), 26/27 wknd, 28 (2), 29 (3), 30 (4), 31 (5),
        # 01/01 Ano Novo (skip), 02/03 wknd, 04 (6)
        cross = service.calculate_business_days(
            datetime.date(2026, 12, 23), datetime.date(2027, 1, 4)
        )
        self.assertEqual(cross.business_days, 6)
        self.assertEqual(len(cross.weekday_holidays), 2)

        # Delivery falling on holiday
        on_holiday = service.calculate_business_days(
            datetime.date(2026, 12, 23), datetime.date(2026, 12, 25)
        )
        self.assertEqual(on_holiday.business_days, 1)
        self.assertIsNotNone(on_holiday.end_holiday)
        self.assertIn("é feriado nacional (Natal)", format_business_days_result(on_holiday))

        # Past date
        past = service.calculate_business_days(
            datetime.date(2026, 11, 25), datetime.date(2026, 11, 23)
        )
        self.assertTrue(past.is_past)
        self.assertEqual(past.business_days, 2)
        self.assertIn("já passou há 2 dias úteis", format_business_days_result(past))

    def test_add_business_days_skips_weekends_and_holidays(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())

        # Start Thu 2026-12-24 + 5 business days:
        # 25 Natal (skip), 26/27 wknd, 28 (1), 29 (2), 30 (3), 31 (4), 01/01 Ano Novo (skip),
        # 02/03 wknd, 04 (5) -> Mon 2027-01-04
        deadline = service.add_business_days(datetime.date(2026, 12, 24), 5)
        self.assertEqual(deadline.target_date, datetime.date(2027, 1, 4))
        self.assertEqual(len(deadline.weekday_holidays), 2)
        text = format_delivery_deadline_result(deadline)
        self.assertIn("04/01/2027", text)
        self.assertIn("Natal", text)
        self.assertIn("Confraternização universal", text)

    def test_find_bridges_and_formatters(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())
        bridges = service.find_bridges(2026)
        emendas = [b for b in bridges if b.kind == "emenda"]
        self.assertEqual(len(emendas), 3)  # 01/01, 21/04, 04/06

        bridges_text = format_bridges_list(bridges, year=2026)
        self.assertIn("Possíveis emendas", bridges_text)
        self.assertIn("Tiradentes", bridges_text)
        self.assertIn("Feriados prolongados", bridges_text)

        list_text = format_holidays_list(service.get_holidays(2026), year=2026, month=4)
        self.assertIn("abril de 2026", list_text)
        self.assertIn("Paixão de Cristo", list_text)
        self.assertIn("emenda na segunda-feira, 20/04", list_text)

    def test_find_holiday_by_name_and_aliases(self) -> None:
        service = HolidayService(http_get_json=_make_fake_api())
        ref = datetime.date(2026, 3, 1)

        self.assertEqual(
            service.find_holiday_by_name("sexta-feira santa", reference_date=ref).date,  # type: ignore[union-attr]
            datetime.date(2026, 4, 3),
        )
        self.assertEqual(
            service.find_holiday_by_name("dia das crianças", reference_date=ref).date,  # type: ignore[union-attr]
            datetime.date(2026, 10, 12),
        )
        self.assertEqual(
            service.find_holiday_by_name("ano novo", reference_date=ref).date,  # type: ignore[union-attr]
            datetime.date(2027, 1, 1),
        )


if __name__ == "__main__":
    unittest.main()
