from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pln_proj.modules.comandos_respostas import (
    comandos_agradecimento,
    comandos_anotar,
    comandos_atualizar_anotacao,
    comandos_clima,
    comandos_como_funciona,
    comandos_concluir_anotacao,
    comandos_data,
    comandos_dias_uteis,
    comandos_encerrar,
    comandos_excluir_anotacao,
    comandos_feriados,
    comandos_funcoes,
    comandos_horas,
    comandos_identidade,
    comandos_ler_anotacoes,
    comandos_pesquisar,
    comandos_saudacao,
)


class IntentId(StrEnum):
    FUNCOES = "funcoes"
    COMO_FUNCIONA = "como_funciona"
    ANOTAR = "anotar"
    LER_ANOTACOES = "ler_anotacoes"
    ATUALIZAR_ANOTACAO = "atualizar_anotacao"
    CONCLUIR_ANOTACAO = "concluir_anotacao"
    EXCLUIR_ANOTACAO = "excluir_anotacao"
    PESQUISAR = "pesquisar"
    HORAS = "horas"
    DATA = "data"
    CLIMA = "clima"
    FERIADOS = "feriados"
    DIAS_UTEIS = "dias_uteis"
    IDENTIDADE = "identidade"
    SAUDACAO = "saudacao"
    AGRADECIMENTO = "agradecimento"
    ENCERRAR = "encerrar"
    DESCONHECIDO = "desconhecido"


@dataclass(frozen=True)
class IntentSpec:
    intent_id: IntentId
    anchors: tuple[str, ...]


INTENT_SPECS: tuple[IntentSpec, ...] = (
    IntentSpec(
        intent_id=IntentId.FUNCOES,
        anchors=tuple(comandos_funcoes),
    ),
    IntentSpec(
        intent_id=IntentId.COMO_FUNCIONA,
        anchors=tuple(comandos_como_funciona),
    ),
    IntentSpec(
        intent_id=IntentId.ANOTAR,
        anchors=tuple(comandos_anotar),
    ),
    IntentSpec(
        intent_id=IntentId.LER_ANOTACOES,
        anchors=tuple(comandos_ler_anotacoes),
    ),
    IntentSpec(
        intent_id=IntentId.ATUALIZAR_ANOTACAO,
        anchors=tuple(comandos_atualizar_anotacao),
    ),
    IntentSpec(
        intent_id=IntentId.CONCLUIR_ANOTACAO,
        anchors=tuple(comandos_concluir_anotacao),
    ),
    IntentSpec(
        intent_id=IntentId.EXCLUIR_ANOTACAO,
        anchors=tuple(comandos_excluir_anotacao),
    ),
    IntentSpec(
        intent_id=IntentId.PESQUISAR,
        anchors=tuple(comandos_pesquisar),
    ),
    IntentSpec(
        intent_id=IntentId.HORAS,
        anchors=tuple(comandos_horas),
    ),
    IntentSpec(
        intent_id=IntentId.DATA,
        anchors=tuple(comandos_data),
    ),
    IntentSpec(
        intent_id=IntentId.CLIMA,
        anchors=tuple(comandos_clima),
    ),
    IntentSpec(
        intent_id=IntentId.FERIADOS,
        anchors=tuple(comandos_feriados),
    ),
    IntentSpec(
        intent_id=IntentId.DIAS_UTEIS,
        anchors=tuple(comandos_dias_uteis),
    ),
    IntentSpec(
        intent_id=IntentId.IDENTIDADE,
        anchors=tuple(comandos_identidade),
    ),
    IntentSpec(
        intent_id=IntentId.SAUDACAO,
        anchors=tuple(comandos_saudacao),
    ),
    IntentSpec(
        intent_id=IntentId.AGRADECIMENTO,
        anchors=tuple(comandos_agradecimento),
    ),
    IntentSpec(
        intent_id=IntentId.ENCERRAR,
        anchors=tuple(comandos_encerrar),
    ),
)
