from __future__ import annotations

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from pln_proj.assistant import AssistantResponse, AssistantService
from pln_proj.intents import IntentId
from pln_proj.modules.comandos_respostas import frases_pre_aquecimento
from pln_proj.storage import Note
from pln_proj.stt import (
    MIC_COMMANDS,
    SpeechToTextService,
    TerminalKeyPoller,
    capture_until_key,
    format_volume_bars,
)
from pln_proj.tts import SpeechService

SLASH_COMMANDS: tuple[str, ...] = (
    "/ajuda",
    "/notas",
    "/mic",
    "/microfone",
    "/mudo",
    "/parar",
    "/limpar",
    "/sair",
)


class TerminalUI:
    def __init__(
        self,
        *,
        assistant: AssistantService,
        speech_service: SpeechService,
        console: Console | None = None,
        speech_to_text: SpeechToTextService | None = None,
    ) -> None:
        self.assistant = assistant
        self.speech_service = speech_service
        self.console = console or Console()
        self.speech_to_text = speech_to_text or SpeechToTextService()

    def render_banner(self) -> None:
        self.console.print("[bold cyan]Bebeta[/]")
        commands_markup = "  ".join(f"[bold]{command}[/]" for command in SLASH_COMMANDS)
        self.console.print(f"[dim]Comandos:[/] {commands_markup}\n")

    def render_help(self) -> None:
        table = Table(
            title="Menu de Comandos e Exemplos",
            border_style="cyan",
            show_lines=False,
        )
        table.add_column("Ação", style="bold cyan", no_wrap=True)
        table.add_column("Exemplos em linguagem natural", style="white")

        rows = [
            ("Criar anotação", '"me lembre de comprar café", "anotar pagar luz"'),
            ("Listar anotações", '"quais são meus lembretes?", "/notas"'),
            ("Editar anotação", '"editar lembrete 1 para comprar 12 ovos"'),
            ("Concluir anotação", '"concluir lembrete 1", "já fiz a nota dos ovos"'),
            (
                "Excluir anotação",
                '"apagar lembrete 1", "remover nota dos ovos", "limpar lembretes"',
            ),
            ("Pesquisar", '"pesquisar sobre python", "buscar receita no google"'),
            (
                "Clima e Previsão",
                '"como está o tempo em São Paulo?", "previsão amanhã no Rio", "vai chover em Curitiba?"',
            ),
            (
                "Feriados e Emendas",
                '"qual o próximo feriado?", "feriados de 2026", "quais feriados têm emenda?"',
            ),
            (
                "Dias Úteis e Prazos",
                '"quantos dias úteis faltam para 25/12?", "prazo de 10 dias úteis", "amanhã é dia útil?"',
            ),
            ("Hora e Data", '"que horas são?", "qual a data de hoje?"'),
            ("Controles do menu", "  |  ".join(SLASH_COMMANDS)),
        ]
        for action_label, example_text in rows:
            table.add_row(action_label, example_text)
        self.console.print(table)

    def render_notes_table(self, notes: list[Note] | None = None) -> None:
        note_list = self.assistant.notes.list_all() if notes is None else notes
        if not note_list:
            self.console.print(
                Panel("Nenhuma anotação salva no momento.", title="Anotações", border_style="dim")
            )
            return

        table = Table(title="Suas Anotações", border_style="blue")
        table.add_column("#", style="bold cyan", justify="right", width=4)
        table.add_column("Status", justify="center", width=6)
        table.add_column("Conteúdo", style="white")

        for note in note_list:
            status = "[green]✓[/]" if note.completed else "[yellow]•[/]"
            content = f"[strike dim]{note.content}[/]" if note.completed else note.content
            table.add_row(str(note.note_id), status, content)

        self.console.print(table)

    def render_response(self, response: AssistantResponse) -> None:
        badge = f"{response.intent} · {response.confidence:.0%}"
        if response.intent == IntentId.LER_ANOTACOES.value:
            notes = self.assistant.notes.list_all()
            if notes:
                self.console.print(f"[bold green]Bebeta[/] [dim]({badge})[/]:")
                self.render_notes_table(notes)
                return

        response_text = Text()
        response_text.append("Bebeta ", style="bold green")
        response_text.append(f"({badge})", style="dim")
        response_text.append(": ")
        response_text.append(response.text, style="white")
        self.console.print(response_text)

    def _handle_slash_command(self, raw_input: str) -> tuple[bool, bool]:
        command = raw_input.strip().lower()
        if command in {"/ajuda", "/help", "/menu"}:
            self.render_help()
            return True, False
        if command == "/notas":
            self.render_notes_table()
            return True, False
        if command == "/mudo":
            muted = self.speech_service.toggle_mute()
            audio_state = "[yellow]silenciado[/]" if muted else "[green]reativado[/]"
            self.console.print(f"[dim]Áudio {audio_state}.[/]")
            return True, False
        if command == "/parar":
            self.speech_service.stop()
            self.console.print("[dim]Reprodução de áudio interrompida.[/]")
            return True, False
        if command == "/limpar":
            self.console.clear()
            self.render_banner()
            return True, False
        if command in {"/sair", "/exit", "/quit"}:
            self.console.print("[bold green]Bebeta:[/] Até mais!")
            return True, True
        return False, False

    def _build_listening_panel(self, volume_level: float, elapsed_seconds: float) -> Panel:
        if volume_level < 0.55:
            bar_color = "green"
        elif volume_level < 0.85:
            bar_color = "yellow"
        else:
            bar_color = "red"

        volume_bars = format_volume_bars(volume_level, width=24)
        percent = int(round(min(1.0, max(0.0, volume_level)) * 100))
        content = Text.from_markup(
            f"[bold red]●[/] [bold cyan]Ouvindo...[/] [dim]({elapsed_seconds:.1f}s)[/]\n"
            f"Volume: [{bar_color}]{volume_bars}[/] [dim]{percent:3d}%[/]\n"
            "[dim]Pressione Enter para enviar · Esc ou Ctrl+C para cancelar[/]"
        )
        return Panel(content, title="Microfone", border_style="cyan")

    def _capture_mic_input(self) -> str | None:
        self.speech_service.stop()
        recorder = self.speech_to_text.create_recorder()
        poller = TerminalKeyPoller()

        if self.console.is_interactive and not self.console.is_dumb_terminal:
            with Live(
                self._build_listening_panel(0.0, 0.0),
                console=self.console,
                auto_refresh=False,
                transient=True,
            ) as live:
                capture = capture_until_key(
                    recorder,
                    poller,
                    on_tick=lambda volume_level, elapsed_seconds: live.update(
                        self._build_listening_panel(volume_level, elapsed_seconds),
                        refresh=True,
                    ),
                )
        else:
            rendered_fallback = False

            def _fallback_tick(volume_level: float, elapsed_seconds: float) -> None:
                nonlocal rendered_fallback
                if not rendered_fallback:
                    rendered_fallback = True
                    self.console.print(self._build_listening_panel(volume_level, elapsed_seconds))

            capture = capture_until_key(recorder, poller, on_tick=_fallback_tick)

        if capture.error:
            self.console.print(f"[yellow]{capture.error}[/]")
            return None
        if capture.cancelled:
            self.console.print("[dim]Gravação cancelada.[/]")
            return None

        with self.console.status("[cyan]Transcrevendo áudio...[/]", spinner="dots"):
            result = self.speech_to_text.transcribe(
                capture.pcm_bytes,
                sample_rate=capture.sample_rate,
            )

        if result.error or not result.text:
            message = result.error or "Não foi possível entender o que foi dito."
            self.console.print(f"[yellow]{message}[/]")
            return None

        self.console.print(f"[bold blue]Você (mic) >[/] {result.text}")
        return result.text

    def run(self, *, warm_up: bool = True) -> None:
        self.render_banner()
        try:
            if warm_up:
                self.speech_service.warm_up()
                with self.console.status(
                    "[cyan]Carregando modelo de embeddings local...[/]",
                    spinner="dots",
                ):
                    self.assistant.classifier.ensure_ready()
                if (
                    self.speech_service.enabled
                    and not self.speech_service.muted
                    and self.speech_service.engine == "kokoro"
                ):
                    needs_download = not (
                        self.speech_service.kokoro_model_path.exists()
                        and self.speech_service.kokoro_voices_path.exists()
                    )
                    label = (
                        "[cyan]Baixando modelo de voz Kokoro (apenas na primeira vez)...[/]"
                        if needs_download
                        else "[cyan]Carregando modelo de voz Kokoro local...[/]"
                    )
                    with self.console.status(label, spinner="dots"):
                        self.speech_service.ensure_ready()

            welcome_text = self.assistant.welcome_message()
            self.console.print(f"[bold green]Bebeta:[/] {welcome_text}")
            self.speech_service.speak(welcome_text)
            if warm_up:
                self.speech_service.prewarm_phrases(frases_pre_aquecimento)

            while True:
                prompt_label = (
                    "[bold yellow]Resposta > [/]"
                    if self.assistant.pending is not None
                    else "[bold blue]Você > [/]"
                )
                try:
                    raw_input = self.console.input(prompt_label)
                except (EOFError, KeyboardInterrupt):
                    self.console.print("\n[dim]Encerrando...[/]")
                    break

                user_message = raw_input.strip()
                if not user_message:
                    continue

                if user_message.lower() in MIC_COMMANDS:
                    spoken_text = self._capture_mic_input()
                    if not spoken_text:
                        continue
                    user_message = spoken_text
                elif user_message.startswith("/"):
                    handled, should_exit = self._handle_slash_command(user_message)
                    if should_exit:
                        break
                    if handled:
                        continue

                self.speech_service.stop()
                response = self.assistant.handle_message(user_message)
                self.render_response(response)
                if response.notes_changed and response.intent != IntentId.LER_ANOTACOES.value:
                    self.render_notes_table()
                if response.speak:
                    self.speech_service.speak(response.text, blocking=response.should_exit)
                if response.should_exit:
                    break
        finally:
            self.speech_service.close()
