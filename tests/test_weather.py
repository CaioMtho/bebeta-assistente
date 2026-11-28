from __future__ import annotations

import datetime
import unittest
import urllib.parse

from pln_proj.weather import (
    CityNotFoundError,
    WeatherError,
    WeatherService,
    describe_wmo_code,
    format_current_weather,
    format_day_forecast,
    format_multi_day_forecast,
)


class WeatherServiceTests(unittest.TestCase):
    def _sample_forecast_payload(self) -> dict:
        return {
            "current": {
                "temperature_2m": 24.5,
                "apparent_temperature": 26.0,
                "relative_humidity_2m": 65,
                "precipitation": 0.0,
                "weather_code": 2,
                "wind_speed_10m": 12.4,
            },
            "daily": {
                "time": ["2026-11-25", "2026-11-26", "2026-11-27"],
                "weather_code": [2, 61, 0],
                "temperature_2m_min": [18.2, 19.0, 17.5],
                "temperature_2m_max": [28.4, 24.8, 29.1],
                "precipitation_probability_max": [30, 80, 5],
                "precipitation_sum": [0.0, 6.2, 0.0],
            },
        }

    def test_describe_wmo_code(self) -> None:
        self.assertEqual(describe_wmo_code(0), "céu limpo")
        self.assertEqual(describe_wmo_code(61), "chuva leve")
        self.assertEqual(describe_wmo_code(95), "tempestade com trovoadas")
        self.assertEqual(describe_wmo_code(999), "condição indefinida")
        self.assertEqual(describe_wmo_code(None), "condição indefinida")

    def test_geocode_prefers_matching_brazilian_uf(self) -> None:
        captured_urls: list[str] = []

        def fake_get(url: str) -> dict:
            captured_urls.append(url)
            return {
                "results": [
                    {
                        "name": "Campinas",
                        "latitude": -16.67,
                        "longitude": -49.28,
                        "country": "Brasil",
                        "country_code": "BR",
                        "admin1": "Goiás",
                        "timezone": "America/Sao_Paulo",
                    },
                    {
                        "name": "Campinas",
                        "latitude": -22.9056,
                        "longitude": -47.0608,
                        "country": "Brasil",
                        "country_code": "BR",
                        "admin1": "São Paulo",
                        "timezone": "America/Sao_Paulo",
                    },
                ]
            }

        service = WeatherService(http_get_json=fake_get)
        loc = service.geocode("Campinas, SP")
        self.assertEqual(loc.name, "Campinas")
        self.assertEqual(loc.admin1, "São Paulo")
        self.assertAlmostEqual(loc.latitude, -22.9056, places=4)
        self.assertEqual(loc.display_name, "Campinas, São Paulo")
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(captured_urls[0]).query)
        self.assertEqual(parsed["name"], ["Campinas"])
        self.assertEqual(parsed["language"], ["pt"])

    def test_geocode_foreign_city_fallback(self) -> None:
        def fake_get(url: str) -> dict:
            return {
                "results": [
                    {
                        "name": "Lisboa",
                        "latitude": 38.7167,
                        "longitude": -9.1333,
                        "country": "Portugal",
                        "country_code": "PT",
                        "admin1": "Lisboa",
                        "timezone": "Europe/Lisbon",
                    }
                ]
            }

        service = WeatherService(http_get_json=fake_get)
        loc = service.geocode("Lisboa")
        self.assertEqual(loc.display_name, "Lisboa, Portugal")

    def test_geocode_not_found_raises(self) -> None:
        service = WeatherService(http_get_json=lambda _url: {})
        with self.assertRaises(CityNotFoundError):
            service.geocode("CidadeInexistenteXYZ")

    def test_get_weather_and_formatters(self) -> None:
        calls: list[str] = []

        def fake_get(url: str) -> dict:
            calls.append(url)
            if "geocoding-api.open-meteo.com" in url:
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
            return self._sample_forecast_payload()

        service = WeatherService(http_get_json=fake_get)
        report = service.get_weather("São Paulo", forecast_days=3)

        self.assertEqual(len(calls), 2)
        self.assertIn("forecast_days=3", calls[1])
        self.assertEqual(report.location.display_name, "São Paulo")
        self.assertEqual(report.current.description, "parcialmente nublado")
        self.assertEqual(len(report.daily), 3)

        current_text = format_current_weather(report)
        self.assertIn("24,5 °C", current_text)
        self.assertIn("sensação de 26 °C", current_text)
        self.assertIn("umidade de 65%", current_text)
        self.assertIn("chance de chuva de 30%", current_text)

        ref = datetime.date(2026, 11, 25)
        tomorrow_text = format_day_forecast(
            report, datetime.date(2026, 11, 26), reference_date=ref
        )
        self.assertIn("amanhã (quinta-feira, 26/11)", tomorrow_text)
        self.assertIn("chuva leve", tomorrow_text)
        self.assertIn("80%", tomorrow_text)
        self.assertIn("6,2 mm", tomorrow_text)

        multi_text = format_multi_day_forecast(report, days=3, reference_date=ref)
        self.assertIn("próximos 3 dia(s)", multi_text)
        self.assertIn("hoje (quarta-feira, 25/11)", multi_text)
        self.assertIn("depois de amanhã (sexta-feira, 27/11)", multi_text)

    def test_missing_current_payload_raises_weather_error(self) -> None:
        def fake_get(url: str) -> dict:
            if "geocoding-api.open-meteo.com" in url:
                return {
                    "results": [
                        {
                            "name": "Curitiba",
                            "latitude": -25.4284,
                            "longitude": -49.2733,
                            "country": "Brasil",
                            "country_code": "BR",
                            "admin1": "Paraná",
                        }
                    ]
                }
            return {"error": True}

        service = WeatherService(http_get_json=fake_get)
        with self.assertRaises(WeatherError):
            service.get_weather("Curitiba")


if __name__ == "__main__":
    unittest.main()
