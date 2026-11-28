from __future__ import annotations

import datetime
import unittest

from pln_proj.parsing import (
    extract_business_days_params,
    extract_holiday_params,
    extract_weather_params,
    parse_portuguese_date,
)


class ParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        # Wednesday, 2026-11-25
        self.ref = datetime.date(2026, 11, 25)

    def test_parse_portuguese_dates(self) -> None:
        self.assertEqual(parse_portuguese_date("2026-12-25", self.ref), datetime.date(2026, 12, 25))
        self.assertEqual(parse_portuguese_date("25/12/2026", self.ref), datetime.date(2026, 12, 25))
        self.assertEqual(parse_portuguese_date("25/12", self.ref), datetime.date(2026, 12, 25))
        # Past day/month rolls over to next year
        self.assertEqual(parse_portuguese_date("15/01", self.ref), datetime.date(2027, 1, 15))
        # Leap day rollover
        self.assertEqual(parse_portuguese_date("29/02", self.ref), datetime.date(2028, 2, 29))
        # Written dates
        self.assertEqual(
            parse_portuguese_date("dia 25 de dezembro", self.ref), datetime.date(2026, 12, 25)
        )
        self.assertEqual(
            parse_portuguese_date("1º de maio de 2026", self.ref), datetime.date(2026, 5, 1)
        )
        # Relative dates
        self.assertEqual(parse_portuguese_date("hoje", self.ref), datetime.date(2026, 11, 25))
        self.assertEqual(parse_portuguese_date("amanhã", self.ref), datetime.date(2026, 11, 26))
        self.assertEqual(
            parse_portuguese_date("depois de amanhã", self.ref), datetime.date(2026, 11, 27)
        )
        self.assertEqual(parse_portuguese_date("ontem", self.ref), datetime.date(2026, 11, 24))
        self.assertEqual(
            parse_portuguese_date("daqui a 5 dias", self.ref), datetime.date(2026, 11, 30)
        )
        # Business days phrase must NOT be parsed as calendar days ahead
        self.assertIsNone(parse_portuguese_date("daqui a 5 dias úteis", self.ref))
        self.assertEqual(
            parse_portuguese_date("até o fim do mês", self.ref), datetime.date(2026, 11, 30)
        )
        self.assertEqual(
            parse_portuguese_date("final do ano", self.ref), datetime.date(2026, 12, 31)
        )
        # Next weekday from Wednesday Nov 25 -> Friday Nov 27
        self.assertEqual(
            parse_portuguese_date("na sexta-feira", self.ref), datetime.date(2026, 11, 27)
        )
        # Bare day in future of same month vs next month
        self.assertEqual(parse_portuguese_date("entrega dia 30", self.ref), datetime.date(2026, 11, 30))
        self.assertEqual(parse_portuguese_date("entrega dia 10", self.ref), datetime.date(2026, 12, 10))
        # Invalid date
        self.assertIsNone(parse_portuguese_date("31/02/2026", self.ref))

    def test_extract_weather_params(self) -> None:
        p1 = extract_weather_params("como está o tempo em São Paulo?", self.ref)
        self.assertEqual(p1.city, "São Paulo")
        self.assertFalse(p1.is_forecast)
        self.assertIsNone(p1.target_date)

        p2 = extract_weather_params("vai chover amanhã no Rio de Janeiro?", self.ref)
        self.assertEqual(p2.city, "Rio de Janeiro")
        self.assertTrue(p2.is_forecast)
        self.assertEqual(p2.target_date, datetime.date(2026, 11, 26))

        p3 = extract_weather_params(
            "previsão do tempo para os próximos 5 dias em Belo Horizonte", self.ref
        )
        self.assertEqual(p3.city, "Belo Horizonte")
        self.assertTrue(p3.is_forecast)
        self.assertEqual(p3.forecast_days, 5)
        self.assertIsNone(p3.target_date)

        p4 = extract_weather_params("clima em Campinas, SP amanhã", self.ref)
        self.assertEqual(p4.city, "Campinas, SP")
        self.assertEqual(p4.target_date, datetime.date(2026, 11, 26))

        p5 = extract_weather_params("em Curitiba vai chover amanhã?", self.ref)
        self.assertEqual(p5.city, "Curitiba")
        self.assertTrue(p5.is_forecast)
        self.assertEqual(p5.target_date, datetime.date(2026, 11, 26))

        p6 = extract_weather_params("previsão do tempo para amanhã", self.ref)
        self.assertIsNone(p6.city)
        self.assertTrue(p6.is_forecast)
        self.assertEqual(p6.target_date, datetime.date(2026, 11, 26))

        p7 = extract_weather_params("previsão do tempo de Porto Alegre", self.ref)
        self.assertEqual(p7.city, "Porto Alegre")
        self.assertTrue(p7.is_forecast)

        p8 = extract_weather_params("previsão do tempo para a semana", self.ref)
        self.assertIsNone(p8.city)
        self.assertTrue(p8.is_forecast)
        self.assertEqual(p8.forecast_days, 7)

        p9 = extract_weather_params("previsão do tempo para a semana em Fortaleza", self.ref)
        self.assertEqual(p9.city, "Fortaleza")
        self.assertTrue(p9.is_forecast)
        self.assertEqual(p9.forecast_days, 7)

    def test_extract_holiday_params(self) -> None:
        h1 = extract_holiday_params("qual o próximo feriado?", self.ref)
        self.assertEqual(h1.mode, "next")

        h2 = extract_holiday_params("feriados de 2027", self.ref)
        self.assertEqual(h2.mode, "list")
        self.assertEqual(h2.year, 2027)

        h3 = extract_holiday_params("feriados de dezembro", self.ref)
        self.assertEqual(h3.mode, "list")
        self.assertEqual(h3.month, 12)
        self.assertEqual(h3.year, 2026)

        h4 = extract_holiday_params("quais feriados têm emenda em 2026?", self.ref)
        self.assertEqual(h4.mode, "bridges")
        self.assertEqual(h4.year, 2026)

        h5 = extract_holiday_params("dia 21/04/2026 é feriado?", self.ref)
        self.assertEqual(h5.mode, "check_date")
        self.assertEqual(h5.target_date, datetime.date(2026, 4, 21))

        h6 = extract_holiday_params("quando cai Tiradentes?", self.ref)
        self.assertEqual(h6.mode, "by_name")
        self.assertEqual(h6.holiday_name_hint, "tiradentes")

    def test_extract_business_days_params(self) -> None:
        b1 = extract_business_days_params("quantos dias úteis faltam para 25/12?", self.ref)
        self.assertEqual(b1.mode, "count_until")
        self.assertEqual(b1.target_date, datetime.date(2026, 12, 25))

        b2 = extract_business_days_params("prazo de 10 dias úteis", self.ref)
        self.assertEqual(b2.mode, "add_days")
        self.assertEqual(b2.business_days_count, 10)
        self.assertIsNone(b2.target_date)

        b3 = extract_business_days_params("10 dias úteis a partir de 01/12/2026", self.ref)
        self.assertEqual(b3.mode, "add_days")
        self.assertEqual(b3.business_days_count, 10)
        self.assertEqual(b3.target_date, datetime.date(2026, 12, 1))

        b4 = extract_business_days_params("amanhã é dia útil?", self.ref)
        self.assertEqual(b4.mode, "check_date")
        self.assertEqual(b4.target_date, datetime.date(2026, 11, 26))

        b5 = extract_business_days_params("quantos dias úteis faltam para o Natal?", self.ref)
        self.assertEqual(b5.mode, "count_until")
        self.assertEqual(b5.holiday_name_hint, "natal")

        b6 = extract_business_days_params("quantos dias úteis até o próximo feriado?", self.ref)
        self.assertEqual(b6.mode, "next_holiday")


if __name__ == "__main__":
    unittest.main()
