from __future__ import annotations

from dataclasses import dataclass
import datetime
import random
import re
from typing import Callable
import urllib.parse
import webbrowser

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
from pln_proj.intents import IntentId
from pln_proj.modules.comandos_respostas import (
    respostas_agradecimento,
    respostas_ambiguo,
    respostas_boas_vindas,
    respostas_conclusao,
    respostas_despedida,
    respostas_identidade,
    respostas_nao_entendi,
    respostas_saudacao,
    texto_como_funciona,
    texto_funcionalidades,
)
from pln_proj.nlu import (
    ExtractedSlots,
    SemanticIntentClassifier,
    extract_slots,
    has_anotar_cue,
)
from pln_proj.parsing import extract_business_days_params, strip_city_prepositions
from pln_proj.storage import ChatHistoryRepository, Note, NoteRepository
from pln_proj.utils import MONTHS_PT, WEEKDAYS_PT, format_br_date
from pln_proj.weather import (
    WeatherError,
    WeatherService,
    format_current_weather,
    format_day_forecast,
    format_multi_day_forecast,
)

_CANCEL_WORDS = {
    "cancelar",
    "cancela",
    "deixa pra la",
    "deixa pra lá",
    "nada",
    "esquece",
}
_CONFIRM_WORDS = {
    "sim",
    "s",
    "confirmo",
    "confirmar",
    "pode",
    "pode apagar",
    "ok",
    "claro",
}
_DELETE_ALL_CONFIRMATION_MESSAGE = (
    "Tem certeza que deseja apagar TODAS as anotações? Responda 'sim' para confirmar."
)
_NUMERIC_ID_RE = re.compile(r"\b(\d+)\b")


def format_long_date(reference_date: datetime.date | None = None) -> str:
    today = reference_date or datetime.date.today()
    weekday_name = WEEKDAYS_PT[today.weekday()]
    month_name = MONTHS_PT[today.month - 1]
    return f"{weekday_name}, {today.day} de {month_name} de {today.year}"


def format_current_time(reference_time: datetime.datetime | None = None) -> str:
    current_time = reference_time or datetime.datetime.now()
    hour_label = "hora" if current_time.hour == 1 else "horas"
    minute_label = "minuto" if current_time.minute == 1 else "minutos"
    return (
        f"Agora são {current_time.hour} {hour_label} e "
        f"{current_time.minute} {minute_label}."
    )


def _slots_from_reference_text(text: str) -> ExtractedSlots:
    note_id_match = _NUMERIC_ID_RE.search(text)
    if note_id_match:
        return ExtractedSlots(note_id=int(note_id_match.group(1)))
    return ExtractedSlots(query=text)


@dataclass(frozen=True)
class PendingAction:
    action_kind: str
    note_id: int | None = None
    target_date: datetime.date | None = None
    forecast_days: int | None = None
    is_forecast: bool = False


@dataclass(frozen=True)
class AssistantResponse:
    text: str
    intent: str
    confidence: float
    notes_changed: bool = False
    should_exit: bool = False
    speak: bool = True


class AssistantService:
    def __init__(
        self,
        *,
        classifier: SemanticIntentClassifier,
        notes: NoteRepository,
        history: ChatHistoryRepository | None = None,
        open_browser: bool = True,
        weather_service: WeatherService | None = None,
        holiday_service: HolidayService | None = None,
        default_city: str | None = None,
        today_provider: Callable[[], datetime.date] | None = None,
    ) -> None:
        self.classifier = classifier
        self.notes = notes
        self.history = history
        self.open_browser = open_browser
        self.weather_service = weather_service or WeatherService()
        self.holiday_service = holiday_service or HolidayService()
        self.default_city = default_city
        self._today_provider = today_provider or datetime.date.today
        self.pending: PendingAction | None = None

        self._pending_handlers: dict[
            str, Callable[[str, PendingAction], AssistantResponse]
        ] = {
            "create_note": self._pending_create_note,
            "search_query": self._pending_search_query,
            "update_target": self._pending_update_target,
            "update_content": self._pending_update_content,
            "complete_target": self._pending_complete_target,
            "delete_target": self._pending_delete_target,
            "confirm_clear_all": self._pending_confirm_clear_all,
            "weather_city": self._pending_weather_city,
            "business_days_target": self._pending_business_days_target,
        }

        self._intent_handlers: dict[
            IntentId, Callable[[float, ExtractedSlots, str], AssistantResponse]
        ] = {
            IntentId.ENCERRAR: self._intent_exit,
            IntentId.FUNCOES: self._intent_functions,
            IntentId.COMO_FUNCIONA: self._intent_how_it_works,
            IntentId.ANOTAR: self._intent_create_note,
            IntentId.LER_ANOTACOES: self._intent_list_notes,
            IntentId.ATUALIZAR_ANOTACAO: self._intent_update_note,
            IntentId.CONCLUIR_ANOTACAO: self._intent_complete_note,
            IntentId.EXCLUIR_ANOTACAO: self._intent_delete_note,
            IntentId.PESQUISAR: self._intent_search,
            IntentId.HORAS: self._intent_current_time,
            IntentId.DATA: self._intent_current_date,
            IntentId.CLIMA: self._intent_weather,
            IntentId.FERIADOS: self._intent_holidays,
            IntentId.DIAS_UTEIS: self._intent_business_days,
            IntentId.IDENTIDADE: self._intent_identity,
            IntentId.SAUDACAO: self._intent_greeting,
            IntentId.AGRADECIMENTO: self._intent_thanks,
        }

    def welcome_message(self) -> str:
        return random.choice(respostas_boas_vindas)

    def handle_message(self, raw_text: str) -> AssistantResponse:
        text = raw_text.strip()
        if not text:
            return AssistantResponse(
                text="Digite um comando ou mensagem para continuar.",
                intent=IntentId.DESCONHECIDO.value,
                confidence=0.0,
                speak=False,
            )

        if self.pending is not None:
            response = self._handle_pending(text)
            self._record_turn(text, response)
            return response

        match = self.classifier.classify(text)
        if match.is_ambiguous:
            response = self._ambiguous_response(match.confidence)
        else:
            slots = extract_slots(
                match.intent, text, reference_date=self._today_provider()
            )
            response = self._dispatch_intent(
                match.intent,
                match.confidence,
                slots,
                raw_text=text,
            )
        self._record_turn(text, response)
        return response

    def _ambiguous_response(self, confidence: float) -> AssistantResponse:
        return AssistantResponse(
            text=random.choice(respostas_ambiguo),
            intent=IntentId.DESCONHECIDO.value,
            confidence=confidence,
        )

    def _record_turn(self, user_text: str, response: AssistantResponse) -> None:
        if self.history is None:
            return
        self.history.add(
            "user",
            user_text,
            intent=response.intent,
            confidence=response.confidence,
        )
        self.history.add(
            "assistant",
            response.text,
            intent=response.intent,
            confidence=response.confidence,
        )

    def _resolve_note(self, slots: ExtractedSlots) -> tuple[Note | None, str | None]:
        if slots.note_id is not None:
            note = self.notes.get_by_id(slots.note_id)
            if note is None:
                return (
                    None,
                    f"Não encontrei nenhuma anotação com o ID #{slots.note_id}.",
                )
            return note, None

        if not slots.query:
            return None, None

        text_matches = self.notes.find_matches(slots.query)
        if text_matches:
            return text_matches[0], None

        all_notes = self.notes.list_all()
        if not all_notes:
            return None, "Sua lista de anotações está vazia."

        ranked = self.classifier.rank_texts(
            slots.query, [note.content for note in all_notes]
        )
        if ranked and ranked[0][1] >= 0.45:
            return all_notes[ranked[0][0]], None

        return None, f"Não encontrei nenhuma anotação parecida com '{slots.query}'."

    def _resolve_holiday_by_name(
        self,
        holiday_name_hint: str,
        *,
        reference_date: datetime.date,
        year: int | None = None,
    ) -> tuple[Holiday | None, str | None]:
        found_holiday = self.holiday_service.find_holiday_by_name(
            holiday_name_hint,
            reference_date=reference_date,
            year=year,
        )
        if found_holiday is None:
            return (
                None,
                f"Não encontrei '{holiday_name_hint}' na lista de feriados nacionais da BrasilAPI.",
            )
        return found_holiday, None

    def _handle_pending(self, text: str) -> AssistantResponse:
        pending_action = self.pending
        if pending_action is None:
            return AssistantResponse(
                text=random.choice(respostas_nao_entendi),
                intent=IntentId.DESCONHECIDO.value,
                confidence=0.0,
            )

        if text.lower() in _CANCEL_WORDS:
            self.pending = None
            return AssistantResponse(
                text="Tudo bem, ação cancelada.",
                intent="cancelado",
                confidence=1.0,
            )

        handler = self._pending_handlers.get(pending_action.action_kind)
        if handler is None:
            self.pending = None
            return AssistantResponse(
                text=random.choice(respostas_nao_entendi),
                intent=IntentId.DESCONHECIDO.value,
                confidence=0.0,
            )
        return handler(text, pending_action)

    def _pending_create_note(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        note = self.notes.create(text)
        return AssistantResponse(
            text=f"{random.choice(respostas_conclusao)} Lembrete #{note.note_id} anotado: {note.content}",
            intent=IntentId.ANOTAR.value,
            confidence=1.0,
            notes_changed=True,
        )

    def _pending_search_query(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        return self._perform_search(text, confidence=1.0)

    def _pending_update_target(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        slots = _slots_from_reference_text(text)
        note, error_message = self._resolve_note(slots)
        if error_message or note is None:
            return AssistantResponse(
                text=error_message
                or "Informe o ID ou trecho da anotação que deseja editar.",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=1.0,
            )
        self.pending = PendingAction(action_kind="update_content", note_id=note.note_id)
        return AssistantResponse(
            text=f"Qual deve ser o novo texto da anotação #{note.note_id} ('{note.content}')?",
            intent=IntentId.ATUALIZAR_ANOTACAO.value,
            confidence=1.0,
        )

    def _pending_update_content(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        note_id = pending_action.note_id
        self.pending = None
        if note_id is None:
            return AssistantResponse(
                text="Não foi possível identificar a anotação para atualização.",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=1.0,
            )
        updated_note = self.notes.update(note_id, content=text)
        if updated_note is None:
            return AssistantResponse(
                text=f"A anotação #{note_id} não existe mais.",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=1.0,
            )
        return AssistantResponse(
            text=f"Anotação #{updated_note.note_id} atualizada para: {updated_note.content}",
            intent=IntentId.ATUALIZAR_ANOTACAO.value,
            confidence=1.0,
            notes_changed=True,
        )

    def _pending_complete_target(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        return self._complete_note(_slots_from_reference_text(text), confidence=1.0)

    def _pending_delete_target(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        if text.lower() in {"todos", "todas", "tudo"}:
            self.pending = PendingAction(action_kind="confirm_clear_all")
            return AssistantResponse(
                text=_DELETE_ALL_CONFIRMATION_MESSAGE,
                intent=IntentId.EXCLUIR_ANOTACAO.value,
                confidence=1.0,
            )
        return self._delete_note(_slots_from_reference_text(text), confidence=1.0)

    def _pending_confirm_clear_all(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        if text.lower() in _CONFIRM_WORDS:
            removed_count = self.notes.clear_all()
            return AssistantResponse(
                text=f"Pronto! {removed_count} anotação(ões) removida(s).",
                intent=IntentId.EXCLUIR_ANOTACAO.value,
                confidence=1.0,
                notes_changed=removed_count > 0,
            )
        return AssistantResponse(
            text="Limpeza cancelada. Suas anotações foram mantidas.",
            intent=IntentId.EXCLUIR_ANOTACAO.value,
            confidence=1.0,
        )

    def _pending_weather_city(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        city = strip_city_prepositions(text)
        if not city:
            return AssistantResponse(
                text="Não entendi o nome da cidade. Tente perguntar novamente informando a cidade.",
                intent=IntentId.CLIMA.value,
                confidence=1.0,
            )
        slots = ExtractedSlots(
            city=city,
            target_date=pending_action.target_date,
            forecast_days=pending_action.forecast_days,
            is_forecast=pending_action.is_forecast,
        )
        return self._handle_weather(slots, confidence=1.0)

    def _pending_business_days_target(
        self, text: str, pending_action: PendingAction
    ) -> AssistantResponse:
        self.pending = None
        params = extract_business_days_params(
            text, reference_date=self._today_provider()
        )
        slots = ExtractedSlots(
            holiday_mode=params.mode,
            target_date=params.target_date,
            business_days_count=params.business_days_count,
            holiday_name_hint=params.holiday_name_hint,
        )
        if (
            slots.target_date is None
            and slots.business_days_count is None
            and slots.holiday_name_hint is None
            and slots.holiday_mode != "next_holiday"
        ):
            return AssistantResponse(
                text=(
                    "Não consegui identificar uma data ou prazo. "
                    "Informe algo como '25/12', '10 dias úteis' ou 'Natal'."
                ),
                intent=IntentId.DIAS_UTEIS.value,
                confidence=1.0,
            )
        return self._handle_business_days(slots, confidence=1.0)

    def _handle_weather(
        self, slots: ExtractedSlots, *, confidence: float
    ) -> AssistantResponse:
        city = slots.city or self.default_city
        if not city:
            self.pending = PendingAction(
                action_kind="weather_city",
                target_date=slots.target_date,
                forecast_days=slots.forecast_days,
                is_forecast=slots.is_forecast,
            )
            return AssistantResponse(
                text="Para qual cidade você gostaria de consultar o clima?",
                intent=IntentId.CLIMA.value,
                confidence=confidence,
            )

        today = self._today_provider()
        if slots.target_date is not None:
            days_ahead = (slots.target_date - today).days
            if days_ahead < 0:
                return AssistantResponse(
                    text="A previsão do tempo está disponível apenas para hoje e os próximos dias.",
                    intent=IntentId.CLIMA.value,
                    confidence=confidence,
                )
            if days_ahead >= 16:
                return AssistantResponse(
                    text=(
                        f"Não há previsão disponível para {format_br_date(slots.target_date)}. "
                        "O Open-Meteo oferece previsão para até 16 dias."
                    ),
                    intent=IntentId.CLIMA.value,
                    confidence=confidence,
                )
            days_to_fetch = max(5, days_ahead + 1)
        elif slots.forecast_days is not None:
            days_to_fetch = slots.forecast_days
        else:
            days_to_fetch = 5

        try:
            report = self.weather_service.get_weather(city, forecast_days=days_to_fetch)
        except WeatherError as error:
            return AssistantResponse(
                text=str(error),
                intent=IntentId.CLIMA.value,
                confidence=confidence,
            )

        if slots.target_date is not None:
            reply = format_day_forecast(report, slots.target_date, reference_date=today)
        elif slots.is_forecast:
            reply = format_multi_day_forecast(
                report,
                days=slots.forecast_days or 5,
                reference_date=today,
            )
        else:
            reply = format_current_weather(report)

        return AssistantResponse(
            text=reply,
            intent=IntentId.CLIMA.value,
            confidence=confidence,
        )

    def _handle_holidays(
        self, slots: ExtractedSlots, *, confidence: float
    ) -> AssistantResponse:
        today = self._today_provider()
        mode = slots.holiday_mode or "next"

        try:
            if mode == "check_date" and slots.target_date is not None:
                date_status = self.holiday_service.check_date(slots.target_date)
                reply = format_date_status(date_status)
            elif mode == "bridges":
                if slots.year is not None:
                    bridges = self.holiday_service.find_bridges(slots.year)
                    reply = format_bridges_list(bridges, year=slots.year)
                else:
                    bridges = self.holiday_service.find_bridges(
                        today.year, from_date=today
                    )
                    if bridges:
                        reply = format_bridges_list(
                            bridges, year=today.year, from_date=today
                        )
                    else:
                        next_year = today.year + 1
                        next_bridges = self.holiday_service.find_bridges(next_year)
                        reply = (
                            "Não há mais emendas ou feriados prolongados este ano.\n"
                            + format_bridges_list(next_bridges, year=next_year)
                        )
            elif mode == "by_name" and slots.holiday_name_hint:
                found_holiday, not_found_message = self._resolve_holiday_by_name(
                    slots.holiday_name_hint,
                    reference_date=today,
                    year=slots.year,
                )
                if found_holiday is None:
                    reply = not_found_message or ""
                else:
                    year_holidays = self.holiday_service.get_holidays(
                        found_holiday.date.year
                    )
                    bridge = classify_holiday_bridge(
                        found_holiday, {holiday.date for holiday in year_holidays}
                    )
                    if found_holiday.date >= today:
                        business_days_result = (
                            self.holiday_service.calculate_business_days(
                                today, found_holiday.date
                            )
                        )
                        reply = format_next_holiday(
                            found_holiday,
                            bridge,
                            reference_date=today,
                            business_days_until=business_days_result.business_days,
                        )
                    else:
                        reply = format_date_status(
                            self.holiday_service.check_date(found_holiday.date)
                        )
            elif mode == "list":
                year = slots.year or today.year
                year_holidays = self.holiday_service.get_holidays(year)
                reply = format_holidays_list(
                    year_holidays, year=year, month=slots.month
                )
            else:
                holiday, bridge = self.holiday_service.next_holiday(today)
                business_days_result = self.holiday_service.calculate_business_days(
                    today, holiday.date
                )
                reply = format_next_holiday(
                    holiday,
                    bridge,
                    reference_date=today,
                    business_days_until=business_days_result.business_days,
                )
        except HolidayError as error:
            return AssistantResponse(
                text=str(error),
                intent=IntentId.FERIADOS.value,
                confidence=confidence,
            )

        return AssistantResponse(
            text=reply,
            intent=IntentId.FERIADOS.value,
            confidence=confidence,
        )

    def _handle_business_days(
        self,
        slots: ExtractedSlots,
        *,
        confidence: float,
    ) -> AssistantResponse:
        today = self._today_provider()
        mode = slots.holiday_mode or "count_until"

        try:
            if mode == "add_days" and slots.business_days_count is not None:
                start_date = slots.target_date or today
                deadline = self.holiday_service.add_business_days(
                    start_date, slots.business_days_count
                )
                reply = format_delivery_deadline_result(deadline)
            elif mode == "check_date" and slots.target_date is not None:
                date_status = self.holiday_service.check_date(slots.target_date)
                reply = format_date_status(date_status)
            elif mode == "next_holiday":
                holiday, bridge = self.holiday_service.next_holiday(today)
                business_days_result = self.holiday_service.calculate_business_days(
                    today, holiday.date
                )
                reply = (
                    f"Próximo feriado nacional: {holiday.name}.\n"
                    + format_business_days_result(business_days_result)
                )
                if (
                    bridge is not None
                    and bridge.kind == "emenda"
                    and all(
                        result_bridge.holiday.date != holiday.date
                        for result_bridge in business_days_result.bridges
                    )
                ):
                    reply += f"\nAviso de emenda: {bridge.short_note()}."
            elif slots.target_date is not None:
                business_days_result = self.holiday_service.calculate_business_days(
                    today, slots.target_date
                )
                reply = format_business_days_result(business_days_result)
            elif slots.holiday_name_hint:
                found_holiday, not_found_message = self._resolve_holiday_by_name(
                    slots.holiday_name_hint,
                    reference_date=today,
                )
                if found_holiday is None:
                    reply = not_found_message or ""
                else:
                    business_days_result = self.holiday_service.calculate_business_days(
                        today, found_holiday.date
                    )
                    reply = f"{found_holiday.name}:\n" + format_business_days_result(
                        business_days_result
                    )
            else:
                self.pending = PendingAction(action_kind="business_days_target")
                reply = (
                    "Para qual data (ex.: 25/12) ou prazo (ex.: 10 dias úteis) "
                    "você gostaria de calcular?"
                )
        except HolidayError as error:
            return AssistantResponse(
                text=str(error),
                intent=IntentId.DIAS_UTEIS.value,
                confidence=confidence,
            )

        return AssistantResponse(
            text=reply,
            intent=IntentId.DIAS_UTEIS.value,
            confidence=confidence,
        )

    def _perform_search(self, query: str, *, confidence: float) -> AssistantResponse:
        search_url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
        if self.open_browser:
            try:
                webbrowser.open(search_url)
            except Exception:
                pass
        return AssistantResponse(
            text=f"Pesquisando por '{query}' no Google.",
            intent=IntentId.PESQUISAR.value,
            confidence=confidence,
        )

    def _complete_note(
        self, slots: ExtractedSlots, *, confidence: float
    ) -> AssistantResponse:
        note, error_message = self._resolve_note(slots)
        if error_message:
            return AssistantResponse(
                text=error_message,
                intent=IntentId.CONCLUIR_ANOTACAO.value,
                confidence=confidence,
            )
        if note is None:
            pending_notes = [
                saved_note
                for saved_note in self.notes.list_all()
                if not saved_note.completed
            ]
            if not pending_notes:
                return AssistantResponse(
                    text="Não há anotações pendentes para concluir.",
                    intent=IntentId.CONCLUIR_ANOTACAO.value,
                    confidence=confidence,
                )
            self.pending = PendingAction(action_kind="complete_target")
            return AssistantResponse(
                text="Qual anotação você deseja concluir? Informe o ID ou parte do texto.",
                intent=IntentId.CONCLUIR_ANOTACAO.value,
                confidence=confidence,
            )

        updated_note = self.notes.update(note.note_id, completed=not note.completed)
        if updated_note is None:
            return AssistantResponse(
                text=f"A anotação #{note.note_id} não existe mais.",
                intent=IntentId.CONCLUIR_ANOTACAO.value,
                confidence=confidence,
            )
        status_label = "concluída" if updated_note.completed else "reaberta"
        return AssistantResponse(
            text=f"Anotação #{updated_note.note_id} marcada como {status_label}: {updated_note.content}",
            intent=IntentId.CONCLUIR_ANOTACAO.value,
            confidence=confidence,
            notes_changed=True,
        )

    def _delete_note(
        self, slots: ExtractedSlots, *, confidence: float
    ) -> AssistantResponse:
        if slots.clear_all:
            if not self.notes.list_all():
                return AssistantResponse(
                    text="Sua lista de anotações já está vazia.",
                    intent=IntentId.EXCLUIR_ANOTACAO.value,
                    confidence=confidence,
                )
            self.pending = PendingAction(action_kind="confirm_clear_all")
            return AssistantResponse(
                text=_DELETE_ALL_CONFIRMATION_MESSAGE,
                intent=IntentId.EXCLUIR_ANOTACAO.value,
                confidence=confidence,
            )

        note, error_message = self._resolve_note(slots)
        if error_message:
            return AssistantResponse(
                text=error_message,
                intent=IntentId.EXCLUIR_ANOTACAO.value,
                confidence=confidence,
            )
        if note is None:
            if not self.notes.list_all():
                return AssistantResponse(
                    text="Sua lista de anotações está vazia.",
                    intent=IntentId.EXCLUIR_ANOTACAO.value,
                    confidence=confidence,
                )
            self.pending = PendingAction(action_kind="delete_target")
            return AssistantResponse(
                text="Qual anotação deseja apagar? Informe o ID ou parte do texto.",
                intent=IntentId.EXCLUIR_ANOTACAO.value,
                confidence=confidence,
            )

        self.notes.delete(note.note_id)
        return AssistantResponse(
            text=f"Anotação #{note.note_id} removida: {note.content}",
            intent=IntentId.EXCLUIR_ANOTACAO.value,
            confidence=confidence,
            notes_changed=True,
        )

    def _intent_exit(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=random.choice(respostas_despedida),
            intent=IntentId.ENCERRAR.value,
            confidence=confidence,
            should_exit=True,
        )

    def _intent_functions(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=texto_funcionalidades,
            intent=IntentId.FUNCOES.value,
            confidence=confidence,
        )

    def _intent_how_it_works(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=texto_como_funciona,
            intent=IntentId.COMO_FUNCIONA.value,
            confidence=confidence,
        )

    def _intent_create_note(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        if slots.content:
            if not has_anotar_cue(raw_text) and (
                raw_text.rstrip().endswith("?") or confidence < 0.70
            ):
                return self._ambiguous_response(confidence)
            note = self.notes.create(slots.content)
            return AssistantResponse(
                text=f"{random.choice(respostas_conclusao)} Lembrete #{note.note_id} anotado: {note.content}",
                intent=IntentId.ANOTAR.value,
                confidence=confidence,
                notes_changed=True,
            )
        self.pending = PendingAction(action_kind="create_note")
        return AssistantResponse(
            text="O que você gostaria de anotar?",
            intent=IntentId.ANOTAR.value,
            confidence=confidence,
        )

    def _intent_list_notes(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        all_notes = self.notes.list_all()
        if not all_notes:
            return AssistantResponse(
                text="Você ainda não tem nenhuma anotação salva.",
                intent=IntentId.LER_ANOTACOES.value,
                confidence=confidence,
            )
        formatted_lines = [
            f"#{note.note_id} [{'✓' if note.completed else ' '}] {note.content}"
            for note in all_notes
        ]
        summary = f"Você tem {len(all_notes)} anotação(ões):\n" + "\n".join(
            formatted_lines
        )
        return AssistantResponse(
            text=summary,
            intent=IntentId.LER_ANOTACOES.value,
            confidence=confidence,
        )

    def _intent_update_note(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        if not self.notes.list_all():
            return AssistantResponse(
                text="Você não tem anotações para editar.",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=confidence,
            )
        note, error_message = self._resolve_note(slots)
        if error_message:
            return AssistantResponse(
                text=error_message,
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=confidence,
            )
        if note is None:
            self.pending = PendingAction(action_kind="update_target")
            return AssistantResponse(
                text="Qual anotação você quer editar? Informe o ID ou parte do texto.",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=confidence,
            )
        if slots.new_content:
            updated_note = self.notes.update(note.note_id, content=slots.new_content)
            if updated_note is None:
                return AssistantResponse(
                    text=f"A anotação #{note.note_id} não existe mais.",
                    intent=IntentId.ATUALIZAR_ANOTACAO.value,
                    confidence=confidence,
                )
            return AssistantResponse(
                text=f"Anotação #{updated_note.note_id} atualizada para: {updated_note.content}",
                intent=IntentId.ATUALIZAR_ANOTACAO.value,
                confidence=confidence,
                notes_changed=True,
            )
        self.pending = PendingAction(action_kind="update_content", note_id=note.note_id)
        return AssistantResponse(
            text=f"Qual deve ser o novo texto da anotação #{note.note_id} ('{note.content}')?",
            intent=IntentId.ATUALIZAR_ANOTACAO.value,
            confidence=confidence,
        )

    def _intent_complete_note(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return self._complete_note(slots, confidence=confidence)

    def _intent_delete_note(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return self._delete_note(slots, confidence=confidence)

    def _intent_search(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        if slots.query:
            return self._perform_search(slots.query, confidence=confidence)
        self.pending = PendingAction(action_kind="search_query")
        return AssistantResponse(
            text="O que você gostaria de pesquisar?",
            intent=IntentId.PESQUISAR.value,
            confidence=confidence,
        )

    def _intent_current_time(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=format_current_time(),
            intent=IntentId.HORAS.value,
            confidence=confidence,
        )

    def _intent_current_date(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=f"Hoje é {format_long_date(self._today_provider())}.",
            intent=IntentId.DATA.value,
            confidence=confidence,
        )

    def _intent_weather(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return self._handle_weather(slots, confidence=confidence)

    def _intent_holidays(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return self._handle_holidays(slots, confidence=confidence)

    def _intent_business_days(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return self._handle_business_days(slots, confidence=confidence)

    def _intent_identity(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=random.choice(respostas_identidade),
            intent=IntentId.IDENTIDADE.value,
            confidence=confidence,
        )

    def _intent_greeting(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=random.choice(respostas_saudacao),
            intent=IntentId.SAUDACAO.value,
            confidence=confidence,
        )

    def _intent_thanks(
        self, confidence: float, slots: ExtractedSlots, raw_text: str
    ) -> AssistantResponse:
        return AssistantResponse(
            text=random.choice(respostas_agradecimento),
            intent=IntentId.AGRADECIMENTO.value,
            confidence=confidence,
        )

    def _dispatch_intent(
        self,
        intent: IntentId,
        confidence: float,
        slots: ExtractedSlots,
        *,
        raw_text: str = "",
    ) -> AssistantResponse:
        handler = self._intent_handlers.get(intent)
        if handler is None:
            return AssistantResponse(
                text=random.choice(respostas_nao_entendi),
                intent=IntentId.DESCONHECIDO.value,
                confidence=confidence,
            )
        return handler(confidence, slots, raw_text)
