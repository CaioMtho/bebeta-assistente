from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from pln_proj.config import AppConfig
from pln_proj.tts import (
    EDGE_DEFAULT_VOICE,
    KOKORO_DEFAULT_LANG,
    KOKORO_DEFAULT_VOICE,
    SpeechService,
    normalize_text_for_speech,
    split_speech_chunks,
)


class FakeEdgeCommunicate:
    calls: list[tuple[str, str, str, str]] = []

    def __init__(self, text: str, *, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> None:
        self.text = text
        self.voice = voice
        self.rate = rate
        self.pitch = pitch

    def save_sync(self, audio_fname: str) -> None:
        FakeEdgeCommunicate.calls.append((self.text, self.voice, self.rate, self.pitch))
        Path(audio_fname).write_bytes(b"ID3-fake-mp3-data")


class FakeKokoro:
    def __init__(self, model_path: str, voices_path: str) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self.calls: list[tuple[str, str, float, str]] = []

    def create(
        self,
        text: str,
        *,
        voice: str,
        speed: float,
        lang: str,
    ) -> tuple[np.ndarray, int]:
        self.calls.append((text, voice, speed, lang))
        t = np.linspace(0.0, 0.1, 2400, dtype=np.float32)
        samples = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        return samples, 24000


class SpeechServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeEdgeCommunicate.calls.clear()

    def test_normalize_text_for_speech(self) -> None:
        raw = (
            "Agora em São Paulo: 24,5 °C, vento a 12 km/h, chuva 6,2 mm.\n"
            "- 25/12/2026: Natal · #1 [✓] comprar café — anotação(ões)"
        )
        normalized = normalize_text_for_speech(raw)
        self.assertIn("24,5 graus Celsius", normalized)
        self.assertIn("12 quilômetros por hora", normalized)
        self.assertIn("6,2 milímetros", normalized)
        self.assertIn("25 de dezembro de 2026", normalized)
        self.assertIn("número 1", normalized)
        self.assertIn("concluída,", normalized)
        self.assertIn("anotações", normalized)
        self.assertNotIn("°C", normalized)
        self.assertNotIn("·", normalized)

    def test_split_speech_chunks_breaks_long_text_on_clauses(self) -> None:
        long_text = (
            "Posso criar, listar, editar, concluir e excluir lembretes e anotações, "
            "fazer pesquisas no Google, consultar o clima e a previsão do tempo, "
            "informar feriados nacionais e emendas, calcular dias úteis para entregas, "
            "falar as horas e informar a data por extenso."
        )
        chunks = split_speech_chunks(long_text, max_chars=130)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 130)
        self.assertEqual(" ".join(chunks), long_text)

    def test_edge_primary_uses_thalita_and_caches_mp3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = SpeechService(
                enabled=True,
                cache_dir=Path(tmp) / "cache",
                edge_communicate_factory=FakeEdgeCommunicate,
            )
            self.assertEqual(service.engine, "edge")
            self.assertEqual(service.edge_voice, EDGE_DEFAULT_VOICE)
            self.assertEqual(service.edge_voice, "pt-BR-ThalitaMultilingualNeural")

            mp3_1 = service.prepare_edge_mp3("Olá! Hoje faz 22 °C.")
            self.assertIsNotNone(mp3_1)
            assert mp3_1 is not None
            self.assertTrue(mp3_1.exists())
            self.assertEqual(mp3_1.suffix, ".mp3")
            self.assertEqual(len(FakeEdgeCommunicate.calls), 1)
            spoken, voice, rate, _ = FakeEdgeCommunicate.calls[0]
            self.assertIn("22 graus Celsius", spoken)
            self.assertEqual(voice, "pt-BR-ThalitaMultilingualNeural")
            self.assertEqual(rate, "+0%")

            # Second call hits SHA-256 disk cache.
            mp3_2 = service.prepare_edge_mp3("Olá! Hoje faz 22 °C.")
            self.assertEqual(mp3_1, mp3_2)
            self.assertEqual(len(FakeEdgeCommunicate.calls), 1)

    def test_pipelined_chunks_play_all_segments_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            played_chunks: list[Path] = []
            service = SpeechService(
                enabled=True,
                cache_dir=Path(tmp) / "cache",
                engine="edge",
                edge_communicate_factory=FakeEdgeCommunicate,
                chunk_max_chars=80,
            )
            service._play_audio_file = lambda path, *, generation: (played_chunks.append(path) or True)  # type: ignore[method-assign]

            text = (
                "Posso criar e listar anotações, fazer pesquisas no Google, "
                "consultar o clima e a previsão do tempo, e calcular dias úteis."
            )
            service.speak_sync(text)
            self.assertGreaterEqual(len(played_chunks), 2)
            self.assertEqual(len(FakeEdgeCommunicate.calls), len(played_chunks))

    def test_edge_failure_falls_back_to_local_kokoro_then_gtts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kokoro_dir = root / "kokoro"
            kokoro_dir.mkdir()
            (kokoro_dir / "kokoro-v1.0.onnx").write_bytes(b"model")
            (kokoro_dir / "voices-v1.0.bin").write_bytes(b"voices")

            class BrokenEdge:
                def __init__(self, *args, **kwargs) -> None:
                    pass

                def save_sync(self, _path: str) -> None:
                    raise OSError("sem internet")

            played: list[Path] = []
            service = SpeechService(
                enabled=True,
                cache_dir=root / "cache",
                engine="edge",
                edge_communicate_factory=BrokenEdge,
                kokoro_dir=kokoro_dir,
                kokoro_factory=FakeKokoro,
            )
            service._play_audio_file = lambda path, *, generation: (played.append(path) or True)  # type: ignore[method-assign]

            service.speak_sync("Teste offline")
            self.assertEqual(len(played), 1)
            self.assertEqual(played[0].suffix, ".wav")

    def test_kokoro_engine_downloads_synthesizes_and_caches_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kokoro_dir = root / "kokoro_models"
            cache_dir = root / "tts_cache"
            downloaded: list[tuple[str, Path]] = []
            created_instances: list[FakeKokoro] = []

            def fake_download(url: str, destination: Path) -> None:
                downloaded.append((url, destination))
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"fake-model-data")

            def fake_factory(model_path: str, voices_path: str) -> FakeKokoro:
                instance = FakeKokoro(model_path, voices_path)
                created_instances.append(instance)
                return instance

            service = SpeechService(
                enabled=True,
                cache_dir=cache_dir,
                engine="kokoro",
                kokoro_dir=kokoro_dir,
                kokoro_factory=fake_factory,
                download_fn=fake_download,
            )

            self.assertTrue(service.ensure_ready())
            self.assertEqual(len(downloaded), 2)

            wav1 = service.prepare_kokoro_wav("Olá! Hoje faz 22 °C em 25/12.")
            self.assertIsNotNone(wav1)
            assert wav1 is not None
            with wave.open(str(wav1), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 24000)
                self.assertEqual(wf.getnframes(), 2400)

            spoken, voice, speed, lang = created_instances[0].calls[0]
            self.assertIn("22 graus Celsius", spoken)
            self.assertEqual(voice, KOKORO_DEFAULT_VOICE)
            self.assertEqual(lang, KOKORO_DEFAULT_LANG)
            self.assertEqual(speed, 1.0)

            wav2 = service.prepare_kokoro_wav("Olá! Hoje faz 22 °C em 25/12.")
            self.assertEqual(wav1, wav2)
            self.assertEqual(len(created_instances[0].calls), 1)

    def test_config_reads_edge_and_kokoro_env_vars(self) -> None:
        env_keys = (
            "PLN_TTS_ENGINE",
            "PLN_TTS_VOICE",
            "PLN_TTS_RATE",
            "PLN_KOKORO_VOICE",
            "PLN_KOKORO_SPEED",
            "PLN_KOKORO_DIR",
        )
        backup = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ.pop(k, None)
            default_cfg = AppConfig.from_env()
            self.assertEqual(default_cfg.tts_engine, "edge")
            self.assertEqual(default_cfg.edge_voice, "pt-BR-ThalitaMultilingualNeural")
            self.assertEqual(default_cfg.edge_rate, "+0%")

            os.environ["PLN_TTS_ENGINE"] = "kokoro"
            os.environ["PLN_TTS_VOICE"] = "pt-BR-FranciscaNeural"
            os.environ["PLN_TTS_RATE"] = "+10%"
            os.environ["PLN_KOKORO_VOICE"] = "pf_dora"
            os.environ["PLN_KOKORO_SPEED"] = "1.1"
            os.environ["PLN_KOKORO_DIR"] = "/tmp/custom_kokoro"
            cfg = AppConfig.from_env()
            self.assertEqual(cfg.tts_engine, "kokoro")
            self.assertEqual(cfg.edge_voice, "pt-BR-FranciscaNeural")
            self.assertEqual(cfg.edge_rate, "+10%")
            self.assertEqual(cfg.kokoro_voice, "pf_dora")
            self.assertAlmostEqual(cfg.kokoro_speed, 1.1)
            self.assertEqual(cfg.kokoro_dir, Path("/tmp/custom_kokoro"))
        finally:
            for k, old in backup.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old


if __name__ == "__main__":
    unittest.main()
