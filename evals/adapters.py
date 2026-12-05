"""Independent Embeddings & Resilient Multi-Bucket Gemini Judge Adapters for RAGAS (Step P5.1)."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from typing import Any

import httpx
import structlog
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr, SecretStr

from src.agent.llm_router import LLMRouter, extract_message_text
from src.core.config import Settings
from src.nlp.service import NLPInferenceService

logger = structlog.get_logger(__name__)

# High-RPD Gemma 4 (14,400 RPD) + Gemini Flash-Lite buckets ordered by verified availability
_DEFAULT_JUDGE_GEMINI_POOL: tuple[str, ...] = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.5-flash-lite",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", flags=re.IGNORECASE)


def _strip_reasoning_tags(text: str) -> str:
    return _THINK_TAG_RE.sub("", text).strip()


def _parse_retry_after_seconds(err_text: str) -> float | None:
    match = _RETRY_AFTER_RE.search(err_text)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    return (val / 1000.0) if unit == "ms" else val


class BgeM3OnnxEmbeddings(Embeddings):
    """Zero-cost local LangChain Embeddings adapter backed by BAAI/bge-m3 ONNX INT8."""

    def __init__(self, nlp_service: NLPInferenceService) -> None:
        self._nlp = nlp_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embs = self._nlp.embed_texts(texts, batch_size=min(8, len(texts)))
        return [e.dense for e in embs]

    def embed_query(self, text: str) -> list[float]:
        embs = self._nlp.embed_texts([text], batch_size=1)
        return embs[0].dense if embs else []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embs = await self._nlp.embed_texts_async(texts, batch_size=min(8, len(texts)))
        return [e.dense for e in embs]

    async def aembed_query(self, text: str) -> list[float]:
        embs = await self._nlp.embed_texts_async([text], batch_size=1)
        return embs[0].dense if embs else []


class GeminiEvaluatorEmbeddings(Embeddings):
    """Independent Gemini embedding-001 evaluator avoiding retriever-evaluator circularity."""

    def __init__(self, api_key: str, fallback: BgeM3OnnxEmbeddings) -> None:
        self._api_key = api_key.strip()
        self._fallback = fallback
        self._client = httpx.Client(timeout=15.0)
        self._endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-embedding-001:embedContent"
        )

    def embed_query(self, text: str) -> list[float]:
        if not self._api_key or not text.strip():
            return self._fallback.embed_query(text)
        try:
            resp = self._client.post(
                f"{self._endpoint}?key={self._api_key}",
                json={"content": {"parts": [{"text": text[:4000]}]}},
            )
            if resp.status_code == 200:
                vals = resp.json().get("embedding", {}).get("values")
                if isinstance(vals, list) and vals:
                    return [float(v) for v in vals]
        except Exception as exc:
            logger.warning("gemini_eval_embedding_fallback", error=str(exc)[:100])
        return self._fallback.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)


class RouterBackedChatModel(BaseChatModel):
    """LangChain BaseChatModel distributing RAGAS judge calls across healthy Gemini buckets."""

    model_name: str = "omninews-router-judge"
    _router: LLMRouter = PrivateAttr()
    _semaphore: asyncio.Semaphore = PrivateAttr()
    _pace_seconds: float = PrivateAttr(default=0.2)
    _pool_models: list[tuple[str, BaseChatModel]] = PrivateAttr(default_factory=list)
    _cooldown_until: dict[str, float] = PrivateAttr(default_factory=dict)
    _rr_cursor: int = PrivateAttr(default=0)
    _cursor_lock: asyncio.Lock = PrivateAttr()

    def __init__(
        self,
        llm_router: LLMRouter,
        *,
        settings: Settings | None = None,
        max_concurrency: int = 4,
        pace_seconds: float = 0.25,
    ) -> None:
        super().__init__()
        self._router = llm_router
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._pace_seconds = max(0.0, pace_seconds)
        self._cooldown_until = {}
        self._rr_cursor = 0
        self._cursor_lock = asyncio.Lock()

        pool: list[tuple[str, BaseChatModel]] = []
        if settings is not None and settings.openrouter_api_key.strip():
            or_key = SecretStr(settings.openrouter_api_key.strip())
            pool.append(
                (
                    f"openrouter:{settings.openrouter_model}",
                    ChatOpenAI(
                        model=settings.openrouter_model,
                        api_key=or_key,
                        base_url=settings.openrouter_base_url,
                        temperature=0.0,
                        max_retries=0,
                        timeout=40.0,
                    ),
                )
            )
        gemini_keys: list[tuple[str, str]] = []
        if settings is not None:
            raw_k2 = settings.gemini_api_key_2.strip()
            raw_k1 = settings.gemini_api_key.strip()
            if raw_k2:
                gemini_keys.append(("key2", raw_k2))
            if raw_k1 and raw_k1 != raw_k2:
                gemini_keys.append(("key1", raw_k1))
        if gemini_keys:
            gemini_candidates = (
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.1-flash-lite-preview",
                "gemini-flash-lite-latest",
                "gemini-3-flash-preview",
            )
            for key_tag, raw_key in gemini_keys:
                api_key = SecretStr(raw_key)
                for model_id in gemini_candidates:
                    kwargs: dict[str, Any] = {
                        "model": model_id,
                        "google_api_key": api_key,
                        "max_retries": 0,
                        "timeout": 35.0,
                    }
                    if model_id.startswith("gemini-3"):
                        kwargs["thinking_level"] = "minimal"
                    pool.append((f"{model_id}:{key_tag}", ChatGoogleGenerativeAI(**kwargs)))
        if settings is not None and settings.groq_api_key.strip():
            groq_key = SecretStr(settings.groq_api_key.strip())
            groq_judge_models: tuple[tuple[str, str, int], ...] = (
                ("openai/gpt-oss-120b", "low", 1400),
                ("openai/gpt-oss-20b", "low", 1400),
                ("qwen/qwen3.8-27b", "none", 550),
            )
            for g_model, effort, m_tok in groq_judge_models:
                if g_model and all(name != f"groq:{g_model}" for name, _ in pool):
                    pool.append(
                        (
                            f"groq:{g_model}",
                            ChatGroq(
                                model_name=g_model,
                                api_key=groq_key,
                                temperature=0.0,
                                max_tokens=m_tok,
                                max_retries=0,
                                timeout=40.0,
                                reasoning_effort=effort,
                            ),
                        )
                    )
        self._pool_models = pool

    @property
    def _llm_type(self) -> str:
        return "omninews-router-judge"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        return asyncio.run(self._agenerate(messages))

    async def _next_start_idx(self) -> int:
        async with self._cursor_lock:
            idx = self._rr_cursor
            if self._pool_models:
                self._rr_cursor = (self._rr_cursor + 1) % len(self._pool_models)
            return idx

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager
        override_max_tokens = kwargs.get("max_tokens")
        async with self._semaphore:
            if self._pace_seconds > 0:
                await asyncio.sleep(self._pace_seconds)

            if self._pool_models:
                start_idx = await self._next_start_idx()
                n = len(self._pool_models)
                now = time.monotonic()

                for _pass_num in range(8):
                    attempted_any = False
                    for offset in range(n):
                        m_name, model = self._pool_models[(start_idx + offset) % n]
                        if self._cooldown_until.get(m_name, 0.0) > now:
                            continue
                        attempted_any = True
                        try:
                            invoke_kwargs: dict[str, Any] = {}
                            if isinstance(override_max_tokens, int) and isinstance(model, ChatGroq):
                                invoke_kwargs["max_tokens"] = override_max_tokens
                            ai_msg = await asyncio.wait_for(
                                model.ainvoke(messages, **invoke_kwargs),
                                timeout=40.0,
                            )
                            text = _strip_reasoning_tags(extract_message_text(ai_msg.content))
                            if text:
                                return ChatResult(
                                    generations=[
                                        ChatGeneration(
                                            message=AIMessage(content=text),
                                            generation_info={"provider_used": f"judge:{m_name}"},
                                        )
                                    ]
                                )
                        except Exception as exc:
                            err_s = str(exc).lower()
                            retry_after = _parse_retry_after_seconds(err_s)
                            if any(
                                tok in err_s
                                for tok in (
                                    "per day",
                                    "perday",
                                    "tpd",
                                    "rpd",
                                    "generate_requests_per_model_per_day",
                                )
                            ):
                                cooldown = 600.0
                            elif retry_after is not None:
                                cooldown = min(30.0, max(2.0, retry_after + 0.6))
                            elif "request too large" in err_s:
                                cooldown = 20.0
                            elif "429" in err_s or "quota" in err_s or "rate" in err_s:
                                cooldown = 15.0
                            else:
                                cooldown = 3.0
                            self._cooldown_until[m_name] = time.monotonic() + cooldown
                            logger.warning(
                                "ragas_judge_bucket_cooldown",
                                model=m_name,
                                cooldown_s=round(cooldown, 2),
                                error=str(exc)[:110],
                            )
                    if not attempted_any:
                        soonest = min(self._cooldown_until.values()) - time.monotonic()
                        wait_s = min(20.0, max(1.5, soonest))
                        await asyncio.sleep(wait_s)
                        now = time.monotonic()
                    else:
                        await asyncio.sleep(1.0)
                        now = time.monotonic()

            res = await self._router.astream_text(messages, role="fast")
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=res.text),
                        generation_info={"provider_used": res.provider_used},
                    )
                ]
            )


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(max(0.0, min(1.0, f)), 4)


def compute_average_precision(verdicts: list[int]) -> float:
    """Compute exact RAGAS LLMContextPrecisionWithReference Average Precision formula."""
    binary = [1 if v else 0 for v in verdicts]
    total_rel = sum(binary)
    if total_rel == 0:
        return 0.0
    cum_rel = 0
    prec_sum = 0.0
    for rank_idx, rel in enumerate(binary, start=1):
        if rel:
            cum_rel += 1
            prec_sum += cum_rel / float(rank_idx)
    return round(prec_sum / float(total_rel), 4)


class RagasJudgeSuite:
    """Resilient async RAGAS evaluator for Faithfulness, AnswerRelevancy & ContextPrecision."""

    def __init__(
        self,
        *,
        llm_router: LLMRouter,
        nlp_service: NLPInferenceService,
        settings: Settings | None = None,
        max_concurrency: int = 4,
        pace_seconds: float = 0.25,
    ) -> None:
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness

        try:
            from ragas.metrics import ResponseRelevancy as RelevancyMetric
        except ImportError:
            from ragas.metrics import AnswerRelevancy as RelevancyMetric  # type: ignore[no-redef]

        self._chat_judge = RouterBackedChatModel(
            llm_router,
            settings=settings,
            max_concurrency=max_concurrency,
            pace_seconds=pace_seconds,
        )
        self._wrapped_llm = LangchainLLMWrapper(self._chat_judge)
        bge_emb = BgeM3OnnxEmbeddings(nlp_service)
        api_key = (
            (settings.gemini_api_key_2.strip() or settings.gemini_api_key.strip())
            if settings is not None
            else ""
        )
        self._eval_emb: Embeddings = (
            GeminiEvaluatorEmbeddings(api_key, bge_emb) if api_key else bge_emb
        )
        self._embeddings_label = (
            "gemini-embedding-001 (independent)" if api_key else "BAAI/bge-m3 ONNX INT8 (local)"
        )
        self._wrapped_emb = LangchainEmbeddingsWrapper(self._eval_emb)

        self._faithfulness = Faithfulness(llm=self._wrapped_llm)
        if hasattr(self._faithfulness, "nli_statements_prompt"):
            self._faithfulness.nli_statements_prompt.instruction = (
                "Your task is to judge the faithfulness of a series of statements based on "
                "a given context. For each statement return verdict as 1 if directly "
                "supported by the context or 0 if not. Keep each reason very concise "
                "(under 10 words) and return valid JSON."
            )
            examples = getattr(self._faithfulness.nli_statements_prompt, "examples", None)
            if isinstance(examples, list) and len(examples) > 1:
                self._faithfulness.nli_statements_prompt.examples = examples[:1]
        self._relevancy = RelevancyMetric(
            llm=self._wrapped_llm,
            embeddings=self._wrapped_emb,
            strictness=1,
        )
        if hasattr(self._relevancy, "question_generation"):
            self._relevancy.question_generation.instruction = (
                "Generate a natural question that directly corresponds to the given answer, "
                "written in the same language as the answer (Vietnamese if the answer is in "
                "Vietnamese), and identify if the answer is noncommittal. Give noncommittal "
                "as 1 if the answer is noncommittal and 0 if the answer is committal."
            )

    @property
    def embeddings_label(self) -> str:
        return self._embeddings_label

    async def _score_metric_with_retry(
        self,
        metric: Any,
        sample: Any,
        metric_name: str,
        max_attempts: int = 3,
    ) -> tuple[float | None, str | None]:
        last_err: str | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                raw = await metric.single_turn_ascore(sample)
                val = _safe_float(raw)
                if val is not None:
                    return val, None
                last_err = f"{metric_name}:NaN(attempt={attempt})"
            except Exception as exc:
                last_err = f"{metric_name}:{type(exc).__name__}:{str(exc)[:100]}"
            await asyncio.sleep(1.5 * attempt)
        logger.warning("ragas_judge_metric_failed", metric=metric_name, error=last_err)
        return None, last_err

    async def _score_context_precision_batched(
        self,
        *,
        question_vi: str,
        ground_truth_vi: str,
        contexts: list[str],
        max_attempts: int = 3,
    ) -> tuple[float | None, str | None]:
        """Evaluate all retrieved chunks in 1 JSON call & compute exact RAGAS AP@K."""
        k = len(contexts)
        if k == 0:
            return 0.0, None

        sys_prompt = (
            "You are a strict, unbiased RAGAS Context Precision judge. "
            "Given a user question, a reference ground-truth answer, and a ranked list of "
            "retrieved contexts [0..K-1], decide for EACH context independently whether it "
            "contributes useful factual evidence, figures, or one source perspective needed "
            "to arrive at the reference answer (for multi-source/cross-lingual synthesis "
            "questions, mark 1 if a context supplies relevant facts from one of the required "
            "sources even if another source supplies the other perspective; mark 0 if off-topic "
            'or unhelpful). Return ONLY valid JSON: {"verdicts": [0 or 1, ...]} with exact '
            f"length {k}."
        )
        chunks_txt = "\n\n".join(
            f"--- Context [{idx}] ---\n{ctx[:800]}" for idx, ctx in enumerate(contexts)
        )
        user_prompt = (
            f"Question:\n{question_vi}\n\n"
            f"Reference Ground Truth:\n{ground_truth_vi}\n\n"
            f"Retrieved Contexts (K={k}):\n{chunks_txt}\n\n"
            f'Output ONLY JSON with key "verdicts" containing exactly {k} integers (0 or 1).'
        )
        msgs: list[BaseMessage] = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=user_prompt),
        ]

        last_err: str | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                res = await self._chat_judge._agenerate(msgs, max_tokens=120)
                raw_txt = extract_message_text(res.generations[0].message.content)
                match = _JSON_BLOCK_RE.search(raw_txt)
                payload = json.loads(match.group(0) if match else raw_txt.strip())
                raw_verdicts = payload.get("verdicts")
                if isinstance(raw_verdicts, list) and len(raw_verdicts) == k:
                    verdicts = [1 if int(v) >= 1 else 0 for v in raw_verdicts]
                    return compute_average_precision(verdicts), None
                last_err = f"context_precision:bad_len({raw_verdicts!r})"
            except Exception as exc:
                last_err = f"context_precision:{type(exc).__name__}:{str(exc)[:100]}"
            await asyncio.sleep(1.5 * attempt)
        logger.warning("ragas_judge_metric_failed", metric="context_precision", error=last_err)
        return None, last_err

    async def evaluate_sample(
        self,
        *,
        question_vi: str,
        answer_vi: str,
        retrieved_contexts: list[str],
        ground_truth_vi: str,
    ) -> tuple[float | None, float | None, float | None, list[str]]:
        """Score one in-scope sample across all 3 RAGAS dimensions concurrently."""
        from ragas.dataset_schema import SingleTurnSample

        safe_contexts = [c.strip() for c in retrieved_contexts if c and c.strip()]
        if not safe_contexts:
            return 0.0, 0.0, 0.0, ["empty_retrieved_contexts"]

        # Preserve full cited excerpts up to 5,200 chars total (~1,700 tokens, well under 8k TPM)
        per_ctx_cap = max(850, 5200 // len(safe_contexts))
        bounded_contexts = [c[:per_ctx_cap] for c in safe_contexts]

        sample = SingleTurnSample(
            user_input=question_vi,
            response=answer_vi,
            retrieved_contexts=bounded_contexts,
            reference=ground_truth_vi,
        )
        (faith, e1), (relev, e2), (cprec, e3) = await asyncio.gather(
            self._score_metric_with_retry(self._faithfulness, sample, "faithfulness"),
            self._score_metric_with_retry(self._relevancy, sample, "answer_relevancy"),
            self._score_context_precision_batched(
                question_vi=question_vi,
                ground_truth_vi=ground_truth_vi,
                contexts=bounded_contexts,
            ),
        )
        errors = [err for err in (e1, e2, e3) if err]
        return faith, relev, cprec, errors
