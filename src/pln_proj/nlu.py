from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Protocol

import numpy as np

from pln_proj.intents import INTENT_SPECS, IntentId, IntentSpec
from pln_proj.parsing import (
    extract_business_days_params,
    extract_holiday_params,
    extract_weather_params,
)
from pln_proj.utils import normalize_text


class EmbeddingBackend(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class SentenceTransformerBackend:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def warm_up(self) -> None:
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception:
            pass

        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        self.warm_up()
        model = self._model
        if model is None:
            raise RuntimeError("Embedding model failed to initialize.")
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding_array = np.asarray(vectors, dtype=np.float32)
        if embedding_array.ndim == 1:
            embedding_array = embedding_array.reshape(1, -1)
        return embedding_array


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    vector_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vector_norms = np.where(vector_norms == 0.0, 1.0, vector_norms)
    return (vectors / vector_norms).astype(np.float32)


@dataclass(frozen=True)
class IntentCandidate:
    intent: IntentId
    score: float
    best_anchor: str


@dataclass(frozen=True)
class IntentMatch:
    intent: IntentId
    confidence: float
    best_anchor: str
    candidates: tuple[IntentCandidate, ...] = field(default_factory=tuple)
    is_ambiguous: bool = False


@dataclass(frozen=True)
class ExtractedSlots:
    content: str | None = None
    query: str | None = None
    note_id: int | None = None
    new_content: str | None = None
    clear_all: bool = False
    city: str | None = None
    forecast_days: int | None = None
    is_forecast: bool = False
    target_date: datetime.date | None = None
    year: int | None = None
    month: int | None = None
    business_days_count: int | None = None
    holiday_mode: str | None = None
    holiday_name_hint: str | None = None


class SemanticIntentClassifier:
    def __init__(
        self,
        backend: EmbeddingBackend,
        *,
        intent_specs: tuple[IntentSpec, ...] = INTENT_SPECS,
        threshold: float = 0.58,
        ambiguity_margin: float = 0.03,
        cache_dir: Path | None = None,
    ) -> None:
        self.backend = backend
        self.intent_specs = intent_specs
        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin
        self.cache_dir = cache_dir

        self._anchor_intents: list[IntentId] = []
        self._anchor_texts: list[str] = []
        for intent_spec in intent_specs:
            for anchor in intent_spec.anchors:
                self._anchor_intents.append(intent_spec.intent_id)
                self._anchor_texts.append(anchor)

        self._anchor_matrix: np.ndarray | None = None

    def _encode_normalized(self, texts: list[str]) -> np.ndarray:
        embedding_array = self.backend.encode(texts)
        if isinstance(self.backend, SentenceTransformerBackend):
            return embedding_array
        return _l2_normalize(embedding_array)

    def _cache_paths(self) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        payload = json.dumps(
            {
                "model": self.backend.model_name,
                "anchors": [
                    (intent.value, anchor_text)
                    for intent, anchor_text in zip(
                        self._anchor_intents, self._anchor_texts
                    )
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return (
            self.cache_dir / f"anchors_{digest}.npy",
            self.cache_dir / f"anchors_{digest}.json",
        )

    def ensure_ready(self) -> None:
        cache_dir = self.cache_dir
        cache_paths = self._cache_paths()

        if self._anchor_matrix is None and cache_paths is not None:
            embeddings_cache_path, metadata_cache_path = cache_paths
            if embeddings_cache_path.exists() and metadata_cache_path.exists():
                try:
                    loaded_embeddings = np.load(embeddings_cache_path)
                    if loaded_embeddings.shape[0] == len(self._anchor_texts):
                        self._anchor_matrix = _l2_normalize(loaded_embeddings)
                except Exception:
                    pass

        if self._anchor_matrix is None:
            anchor_matrix = self._encode_normalized(self._anchor_texts)
            self._anchor_matrix = anchor_matrix

            if (
                cache_dir is not None
                and cache_paths is not None
                and anchor_matrix.size > 0
            ):
                embeddings_cache_path, metadata_cache_path = cache_paths
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    np.save(embeddings_cache_path, anchor_matrix)
                    metadata_cache_path.write_text(
                        json.dumps(
                            {
                                "model": self.backend.model_name,
                                "count": len(self._anchor_texts),
                            }
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass

        warm_up = getattr(self.backend, "warm_up", None)
        if callable(warm_up):
            warm_up()

    def classify(self, text: str) -> IntentMatch:
        cleaned_text = text.strip()
        if not cleaned_text:
            return IntentMatch(
                intent=IntentId.DESCONHECIDO,
                confidence=0.0,
                best_anchor="",
            )

        self.ensure_ready()
        anchor_matrix = self._anchor_matrix
        if anchor_matrix is None:
            return IntentMatch(
                intent=IntentId.DESCONHECIDO,
                confidence=0.0,
                best_anchor="",
            )

        words = cleaned_text.split()
        variants: list[tuple[str, float]] = [(cleaned_text, 1.0)]
        if len(words) > 4:
            variants.append((" ".join(words[:4]), 0.95))
        if len(words) > 3:
            variants.append((" ".join(words[:3]), 0.92))
        if len(words) >= 3:
            variants.append((" ".join(words[:2]), 0.76))

        variant_vectors = self._encode_normalized(
            [window_text for window_text, window_weight in variants]
        )
        weights = np.array(
            [window_weight for window_text, window_weight in variants],
            dtype=np.float32,
        )[:, None]
        similarity_matrix = (variant_vectors @ anchor_matrix.T) * weights
        similarities = np.max(similarity_matrix, axis=0)

        best_by_intent: dict[IntentId, tuple[float, str]] = {}
        for index, window_score in enumerate(similarities):
            weighted_score = float(window_score)
            intent = self._anchor_intents[index]
            anchor = self._anchor_texts[index]
            previous = best_by_intent.get(intent)
            if previous is None or weighted_score > previous[0]:
                best_by_intent[intent] = (weighted_score, anchor)

        ranked = sorted(
            (
                IntentCandidate(
                    intent=intent, score=weighted_score, best_anchor=anchor
                )
                for intent, (weighted_score, anchor) in best_by_intent.items()
            ),
            key=lambda candidate: candidate.score,
            reverse=True,
        )

        if not ranked:
            return IntentMatch(IntentId.DESCONHECIDO, 0.0, "")

        top_candidate = ranked[0]
        if top_candidate.score < self.threshold:
            return IntentMatch(
                intent=IntentId.DESCONHECIDO,
                confidence=top_candidate.score,
                best_anchor=top_candidate.best_anchor,
                candidates=tuple(ranked[:3]),
            )

        if (
            len(ranked) > 1
            and top_candidate.score < self.threshold + 0.10
            and (top_candidate.score - ranked[1].score) < self.ambiguity_margin
        ):
            return IntentMatch(
                intent=IntentId.DESCONHECIDO,
                confidence=top_candidate.score,
                best_anchor=top_candidate.best_anchor,
                candidates=tuple(ranked[:3]),
                is_ambiguous=True,
            )

        return IntentMatch(
            intent=top_candidate.intent,
            confidence=top_candidate.score,
            best_anchor=top_candidate.best_anchor,
            candidates=tuple(ranked[:3]),
        )

    def rank_texts(self, query: str, candidates: list[str]) -> list[tuple[int, float]]:
        cleaned_query = query.strip()
        if not cleaned_query or not candidates:
            return []
        query_vector = self._encode_normalized([cleaned_query])[0]
        candidate_matrix = self._encode_normalized(candidates)
        similarities = candidate_matrix @ query_vector
        ranked = [
            (index, float(similarity_score))
            for index, similarity_score in enumerate(similarities)
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked


_ID_PATTERN = re.compile(r"(?:#|n[úu]mero\s+|num\s+|id\s+)?\b(\d+)\b", re.IGNORECASE)

_ANOTAR_PREFIXES = (
    r"^(?:por favor\s+)?(?:não me deixe esquecer(?:\s+de\b)?|"
    r"preciso (?:anotar|lembrar)(?:\s+de\b)?|"
    r"quero (?:anotar|criar|fazer|adicionar|salvar|registrar|escrever)(?:\s+(?:um|uma)\b)?(?:\s+(?:novo|nova)\b)?(?:\s+(?:lembrete|anotação|anotacao|nota)\b)?(?:\s+(?:de|sobre|que|para|pra)\b)?|"
    r"(?:me\s+)?lembr(?:ar|e|a)(?:\s+de\b)?|"
    r"(?:anot(?:ar|e|a)|adicion(?:ar|e|a)|cri(?:ar|e|a)|salv(?:ar|e|a)|guard(?:ar|e|a)|registr(?:ar|e|a)|escrev(?:er|a|e))(?:\s+isso\b)?(?:\s+(?:um|uma)\b)?(?:\s+(?:novo|nova)\b)?(?:\s+(?:lembrete|anotação|anotacao|nota)\b)?(?:\s+(?:de|sobre|que|para|pra)\b)?|"
    r"(?:novo|nova)\s+(?:lembrete|anotação|anotacao|nota)\b(?:\s+(?:de|sobre|para|pra)\b)?)\s*[:\-–]?\s*"
)

_PESQUISAR_PREFIXES = (
    r"^(?:por favor\s+)?(?:me\s+ajud[ae]\s+a\s+pesquisar(?:\s+(?:sobre|por))?|"
    r"(?:quero|preciso|pode|fazer\s+(?:uma)?)\s+pesquis(?:ar|a)(?:\s+no\s+google)?(?:\s+(?:sobre|por))?|"
    r"(?:pesquis(?:ar|e|a)|busc(?:ar|a|e)|procur(?:ar|a|e)|google)(?:\s+na\s+internet)?(?:\s+no\s+google)?(?:\s+(?:sobre|por|de))?)\s*[:\-–]?\s*"
)

_PESQUISAR_SUFFIX_RE = re.compile(
    r"\s+(?:no\s+google|na\s+internet)\s*$",
    re.IGNORECASE,
)

_CLEAR_ALL_RE = re.compile(
    r"\b(todas?\s+(?:as\s+)?(?:notas|anotações)|todos?\s+(?:os\s+)?lembretes|tudo|limpar\s+(?:tudo|lembretes|notas|anotações))\b",
    re.IGNORECASE,
)

_UPDATE_SPLIT_RE = re.compile(
    r"\s+(?:para|pra|por)\s+|(?:\s*[:=]\s*)",
    re.IGNORECASE,
)

_CRUD_STOP_PREFIX = re.compile(
    r"^(?:por favor\s+)?(?:pode\s+)?(?:editar|alterar|atualizar|mudar|corrigir|modificar|substituir|trocar(?:\s+o\s+texto)?|renomear|"
    r"concluir|marcar|finalizar|completar|riscar|dar\s+baixa(?:\s+em|\s+na|\s+no)?|j[áa]\s+fiz|"
    r"apagar|excluir|remover|deletar|tirar|descartar)"
    r"(?:\s+(?:o|a|os|as)\b)?"
    r"(?:\s+(?:lembrete|anotação|anotacao|nota|tarefa)\b)?"
    r"(?:\s+(?:com\s+o\s+texto|sobre|dos|das|do|da|de|número|numero|id|#)(?=\s|$))?\s*",
    re.IGNORECASE,
)

_TRAILING_STATUS_RE = re.compile(
    r"\s+(?:como\s+(?:feita|feito|conclu[ií]da|conclu[ií]do)|da\s+lista)\s*$",
    re.IGNORECASE,
)


def has_anotar_cue(text: str) -> bool:
    return bool(re.match(_ANOTAR_PREFIXES, text.strip(), flags=re.IGNORECASE))


def _extract_note_reference_slots(
    intent: IntentId, cleaned_text: str
) -> ExtractedSlots:
    if intent == IntentId.EXCLUIR_ANOTACAO and _CLEAR_ALL_RE.search(
        normalize_text(cleaned_text)
    ):
        return ExtractedSlots(clear_all=True)

    id_match = _ID_PATTERN.search(cleaned_text)
    if id_match:
        return ExtractedSlots(note_id=int(id_match.group(1)))

    cleaned_query = _CRUD_STOP_PREFIX.sub("", cleaned_text, count=1)
    cleaned_query = _TRAILING_STATUS_RE.sub("", cleaned_query).strip(" .:-?!")
    if cleaned_query and normalize_text(cleaned_query) not in {
        "lembrete",
        "anotacao",
        "nota",
        "tarefa",
    }:
        return ExtractedSlots(query=cleaned_query)
    return ExtractedSlots()


def _extract_update_note_slots(cleaned_text: str) -> ExtractedSlots:
    after_prefix = _CRUD_STOP_PREFIX.sub("", cleaned_text, count=1).strip()
    split_segments = _UPDATE_SPLIT_RE.split(after_prefix, maxsplit=1)
    if len(split_segments) == 2:
        target_segment = split_segments[0].strip(" .:-")
        new_segment = split_segments[1].strip(" .:-")
        target_id_match = _ID_PATTERN.search(target_segment)
        resolved_id = int(target_id_match.group(1)) if target_id_match else None
        query = target_segment or None if resolved_id is None else None
        return ExtractedSlots(
            note_id=resolved_id,
            query=query,
            new_content=new_segment or None,
        )

    id_match = _ID_PATTERN.search(after_prefix) or _ID_PATTERN.search(cleaned_text)
    if id_match is not None:
        return ExtractedSlots(note_id=int(id_match.group(1)))
    if after_prefix:
        return ExtractedSlots(query=after_prefix.strip(" .:-"))
    return ExtractedSlots()


def extract_slots(
    intent: IntentId,
    text: str,
    *,
    reference_date: datetime.date | None = None,
) -> ExtractedSlots:
    cleaned_text = text.strip()
    if not cleaned_text:
        return ExtractedSlots()

    if intent == IntentId.CLIMA:
        weather_params = extract_weather_params(
            cleaned_text, reference_date=reference_date
        )
        return ExtractedSlots(
            city=weather_params.city,
            target_date=weather_params.target_date,
            forecast_days=weather_params.forecast_days,
            is_forecast=weather_params.is_forecast,
        )

    if intent == IntentId.FERIADOS:
        holiday_params = extract_holiday_params(
            cleaned_text, reference_date=reference_date
        )
        return ExtractedSlots(
            holiday_mode=holiday_params.mode,
            target_date=holiday_params.target_date,
            year=holiday_params.year,
            month=holiday_params.month,
            holiday_name_hint=holiday_params.holiday_name_hint,
        )

    if intent == IntentId.DIAS_UTEIS:
        business_days_params = extract_business_days_params(
            cleaned_text, reference_date=reference_date
        )
        return ExtractedSlots(
            holiday_mode=business_days_params.mode,
            target_date=business_days_params.target_date,
            business_days_count=business_days_params.business_days_count,
            holiday_name_hint=business_days_params.holiday_name_hint,
        )

    if intent == IntentId.ANOTAR:
        content = re.sub(
            _ANOTAR_PREFIXES, "", cleaned_text, count=1, flags=re.IGNORECASE
        ).strip(" .:-")
        if content and normalize_text(content) not in {
            "lembrete",
            "anotacao",
            "nota",
            "isso",
        }:
            return ExtractedSlots(content=content)
        return ExtractedSlots()

    if intent == IntentId.PESQUISAR:
        query = re.sub(
            _PESQUISAR_PREFIXES, "", cleaned_text, count=1, flags=re.IGNORECASE
        ).strip(" ?.!")
        query = _PESQUISAR_SUFFIX_RE.sub("", query).strip(" ?.!")
        if query and normalize_text(query) not in {
            "google",
            "pesquisa",
            "duvida",
            "ajuda",
        }:
            return ExtractedSlots(query=query)
        return ExtractedSlots()

    if intent in {IntentId.EXCLUIR_ANOTACAO, IntentId.CONCLUIR_ANOTACAO}:
        return _extract_note_reference_slots(intent, cleaned_text)

    if intent == IntentId.ATUALIZAR_ANOTACAO:
        return _extract_update_note_slots(cleaned_text)

    return ExtractedSlots()
