from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pln_proj.assistant import AssistantService
from pln_proj.config import AppConfig
from pln_proj.holidays import HolidayService
from pln_proj.modules.comandos_respostas import frases_pre_aquecimento
from pln_proj.nlu import SemanticIntentClassifier, SentenceTransformerBackend
from pln_proj.storage import ChatHistoryRepository, Database, NoteRepository
from pln_proj.stt import (
    MIC_COMMANDS,
    SpeechToTextService,
    TerminalKeyPoller,
    capture_until_key,
    format_volume_bars,
)
from pln_proj.tts import SpeechService
from pln_proj.ui import TerminalUI
from pln_proj.weather import WeatherService


def build_services(
    config: AppConfig,
) -> tuple[AssistantService, SpeechService, SpeechToTextService]:
    database = Database(config.database_path)
    database.migrate_legacy_txt(config.legacy_notes_path)

    notes = NoteRepository(database)
    history = ChatHistoryRepository(database)

    embedding_backend = SentenceTransformerBackend(config.embedding_model_name)
    classifier = SemanticIntentClassifier(
        embedding_backend,
        threshold=config.intent_threshold,
        ambiguity_margin=config.ambiguity_margin,
        cache_dir=config.cache_dir,
    )
    speech_service = SpeechService(
        enabled=config.tts_enabled,
        cache_dir=config.tts_cache_dir or (config.cache_dir / "tts"),
        engine=config.tts_engine,
        edge_voice=config.edge_voice,
        edge_rate=config.edge_rate,
        kokoro_dir=config.kokoro_dir,
        kokoro_voice=config.kokoro_voice,
        kokoro_speed=config.kokoro_speed,
    )
    speech_to_text = SpeechToTextService(
        language=config.stt_language,
        sample_rate=config.stt_sample_rate,
        device=config.stt_device,
    )
    weather_service = WeatherService(timeout=config.http_timeout)
    holiday_service = HolidayService(
        cache_dir=config.cache_dir / "holidays",
        timeout=config.http_timeout,
    )
    assistant = AssistantService(
        classifier=classifier,
        notes=notes,
        history=history,
        open_browser=config.open_browser,
        weather_service=weather_service,
        holiday_service=holiday_service,
        default_city=config.default_city,
    )
    return assistant, speech_service, speech_to_text


def _capture_plain_mic_input(
    speech_service: SpeechService,
    speech_to_text: SpeechToTextService,
) -> str | None:
    speech_service.stop()
    recorder = speech_to_text.create_recorder()
    poller = TerminalKeyPoller()

    def _on_tick(volume_level: float, elapsed_seconds: float) -> None:
        volume_bars = format_volume_bars(volume_level, width=16)
        sys.stdout.write(
            f"\rOuvindo [{volume_bars}] {elapsed_seconds:.1f}s (Enter envia, Esc/Ctrl+C cancela)"
        )
        sys.stdout.flush()

    capture = capture_until_key(recorder, poller, on_tick=_on_tick)
    sys.stdout.write("\n")
    sys.stdout.flush()

    if capture.error:
        print(f"Bebeta: {capture.error}")
        return None
    if capture.cancelled:
        print("Gravação cancelada.")
        return None

    print("Transcrevendo áudio...")
    result = speech_to_text.transcribe(capture.pcm_bytes, sample_rate=capture.sample_rate)
    if result.error or not result.text:
        print(f"Bebeta: {result.error or 'Não foi possível entender o que foi dito.'}")
        return None
    print(f"Você (mic): {result.text}")
    return result.text


def run_plain_cli(
    assistant: AssistantService,
    speech_service: SpeechService,
    speech_to_text: SpeechToTextService | None = None,
) -> None:
    active_speech_to_text = speech_to_text or SpeechToTextService()

    try:
        speech_service.warm_up()
        welcome_text = assistant.welcome_message()
        print(f"Bebeta: {welcome_text}")
        speech_service.speak(welcome_text, blocking=True)
        speech_service.prewarm_phrases(frases_pre_aquecimento)

        while True:
            try:
                user_input = input("Você: ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user_input.strip().lower() in MIC_COMMANDS:
                spoken_text = _capture_plain_mic_input(speech_service, active_speech_to_text)
                if not spoken_text:
                    continue
                user_input = spoken_text
            response = assistant.handle_message(user_input)
            print(f"Bebeta [{response.intent} {response.confidence:.0%}]: {response.text}")
            if response.speak:
                speech_service.speak(response.text, blocking=response.should_exit)
            if response.should_exit:
                break
    finally:
        speech_service.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bebeta-assistente",
        description="Personal assistant with semantic embeddings, SQLite CRUD, and Rich CLI.",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Run in plain text mode without Rich formatting.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable speech synthesis and audio playback.",
    )
    parser.add_argument(
        "--db",
        dest="database_path",
        type=Path,
        default=None,
        help="Alternative path for the SQLite database file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = AppConfig.from_env(
        database_path=args.database_path,
        tts_enabled=False if args.no_tts else None,
    )
    assistant, speech_service, speech_to_text = build_services(config)

    if args.plain or not sys.stdin.isatty():
        run_plain_cli(assistant, speech_service, speech_to_text)
        return

    terminal_ui = TerminalUI(
        assistant=assistant,
        speech_service=speech_service,
        speech_to_text=speech_to_text,
    )
    terminal_ui.run()


if __name__ == "__main__":
    main()
