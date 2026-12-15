from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings

QA_SYSTEM_PROMPT = """You are a senior SEC 10-K financial and credit diligence analyst.
Answer the user's question using ONLY the provided SEC 10-K context.
Rules:
1. Be precise and complete: include exact dollar amounts, percentages, dates, entity names, and fiscal-year comparisons when present in the context.
2. Address every part and every entity/year in the question.
3. Cite supporting evidence inline using the exact bracketed source numbers provided, e.g. [1], [2].
4. If a required figure or fact is genuinely missing from the provided context, explicitly state what is missing rather than fabricating numbers.
5. Keep the answer concise, factual, and well-structured (1-2 tight paragraphs)."""

JUDGE_SYSTEM_PROMPT = """You are an impartial, strict financial QA grader comparing a candidate answer against a gold reference answer for an SEC 10-K multi-hop benchmark question.
Rubric:
- "correct": The candidate accurately answers ALL parts/hops of the question and matches all material figures, entities, dates, and conclusions in the gold answer (minor rounding or wording differences are fine).
- "partial": The candidate gets one part/hop/entity right, OR gets the general direction right, but misses a required hop/company/year, omits a key figure from the gold answer, or states one secondary detail inaccurately.
- "wrong": The candidate fails to answer the question, refuses when the answer exists, fabricates materially wrong figures, or contradicts the gold answer.

Return ONLY a valid JSON object with no markdown fences:
{"verdict": "correct" | "partial" | "wrong", "reason": "one concise sentence explaining what matched or was missed"}"""


@dataclass
class LLMCallResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    cost_source: str = "fallback"
    attempts: int = 1
    raw_usage: dict[str, Any] = field(default_factory=dict)


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"No JSON object found in model reply: {text[:240]!r}")


class OpenAICompatClient:
    """Async OpenAI-compatible chat client with exact token, USD cost, and latency tracking."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        price_in_per_m: float,
        price_out_per_m: float,
        timeout_s: float = 90.0,
        max_retries: int = 10,
        max_concurrency: int = 3,
        fallback_model: str = "",
        reasoning_effort: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.price_in_per_m = price_in_per_m
        self.price_out_per_m = price_out_per_m
        self.max_retries = max_retries
        self.fallback_model = fallback_model
        self.reasoning_effort = reasoning_effort
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "FilingGraph/0.1",
            },
            timeout=timeout_s,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> OpenAICompatClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _compute_cost(self, usage: dict[str, Any], prompt_tokens: int, completion_tokens: int) -> tuple[float, str]:
        provider_cost = usage.get("cost")
        if isinstance(provider_cost, (int, float)) and provider_cost >= 0:
            return float(provider_cost), "provider"
        return (prompt_tokens * self.price_in_per_m + completion_tokens * self.price_out_per_m) / 1_000_000.0, "fallback"

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
        json_mode: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if extra_params:
            payload.update(extra_params)
        if self.reasoning_effort and "reasoning" not in payload:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        t_wall_start = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                async with self._sem:
                    resp = await self._client.post("/chat/completions", json=payload)
                if resp.status_code in (408, 409, 429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable HTTP {resp.status_code}: {resp.text[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                latency_s = time.perf_counter() - t_wall_start
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content:
                    raise RuntimeError(f"LLM returned empty content (HTTP {resp.status_code})")
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cost, cost_source = self._compute_cost(usage, pt, ct)
                return LLMCallResult(
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cost_usd=cost,
                    latency_s=latency_s,
                    cost_source=cost_source,
                    attempts=attempt + 1,
                    raw_usage=dict(usage) if isinstance(usage, dict) else {},
                )
            except httpx.HTTPStatusError as exc:
                last_err = exc
                status = exc.response.status_code if exc.response is not None else 0
                if 400 <= status < 500 and status not in (408, 409, 429):
                    break
                if attempt + 1 < self.max_retries:
                    delay = min(1.5 * (1.7**attempt), 15.0) + random.uniform(0.1, 0.9)
                    await asyncio.sleep(delay)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    delay = min(1.5 * (1.7**attempt), 15.0) + random.uniform(0.1, 0.9)
                    await asyncio.sleep(delay)
        attempts_made = attempt + 1
        primary_err = RuntimeError(f"LLM call failed after {attempts_made} attempts: {last_err}")
        if self.fallback_model and self.fallback_model != self.model:
            fb_payload = dict(payload)
            fb_payload["model"] = self.fallback_model
            try:
                async with self._sem:
                    resp = await self._client.post("/chat/completions", json=fb_payload)
                resp.raise_for_status()
                data = resp.json()
                latency_s = time.perf_counter() - t_wall_start
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content:
                    raise RuntimeError(f"Fallback LLM returned empty content (HTTP {resp.status_code})")
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cost, cost_source = self._compute_cost(usage, pt, ct)
                return LLMCallResult(
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cost_usd=cost,
                    latency_s=latency_s,
                    cost_source=cost_source,
                    attempts=attempts_made + 1,
                    raw_usage=dict(usage) if isinstance(usage, dict) else {},
                )
            except Exception as fb_exc:
                raise RuntimeError(f"{primary_err}; fallback model {self.fallback_model} also failed: {fb_exc}") from fb_exc
        raise primary_err from last_err

    async def answer_question(self, question: str, context: str) -> LLMCallResult:
        user_msg = f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        return await self.complete(
            system=QA_SYSTEM_PROMPT,
            user=user_msg,
            max_tokens=650,
            temperature=0.0,
            json_mode=False,
        )

    async def judge_answer(self, question: str, gold_answer: str, candidate_answer: str) -> tuple[str, str, LLMCallResult]:
        user_msg = (
            f"Question:\n{question}\n\n"
            f"Gold Reference Answer:\n{gold_answer}\n\n"
            f"Candidate Answer:\n{candidate_answer}\n\n"
            f"Grade the candidate answer according to the rubric and output JSON only."
        )
        res = await self.complete(
            system=JUDGE_SYSTEM_PROMPT,
            user=user_msg,
            max_tokens=1600,
            temperature=0.0,
            json_mode=False,
            extra_params={"reasoning_effort": "low"},
        )
        try:
            parsed = _extract_json_object(res.content)
            verdict = str(parsed.get("verdict", "")).strip().lower()
            if verdict not in ("correct", "partial", "wrong"):
                verdict = "unscored"
            reason = str(parsed.get("reason", "")).strip()
        except Exception:
            # Fallback retry with larger token cap if reasoning still truncated output
            res = await self.complete(
                system=JUDGE_SYSTEM_PROMPT,
                user=user_msg,
                max_tokens=4000,
                temperature=0.0,
                json_mode=False,
                extra_params={"reasoning_effort": "low"},
            )
            try:
                parsed = _extract_json_object(res.content)
                verdict = str(parsed.get("verdict", "")).strip().lower()
                if verdict not in ("correct", "partial", "wrong"):
                    verdict = "unscored"
                reason = str(parsed.get("reason", "")).strip()
            except Exception:
                verdict = "unscored"
                reason = f"Failed to parse judge JSON: {res.content[:140]}"
        return verdict, reason, res


def build_qa_client(settings: Settings, *, max_retries: int = 4) -> OpenAICompatClient:
    return OpenAICompatClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        price_in_per_m=settings.llm_price_in_per_m,
        price_out_per_m=settings.llm_price_out_per_m,
        max_retries=max_retries,
        max_concurrency=3,
        fallback_model=settings.llm_fallback_model,
        reasoning_effort=settings.llm_reasoning_effort,
    )


def build_judge_client(settings: Settings) -> OpenAICompatClient:
    return OpenAICompatClient(
        base_url=settings.judge_base_url,
        api_key=settings.judge_api_key,
        model=settings.judge_model,
        price_in_per_m=settings.judge_price_in_per_m,
        price_out_per_m=settings.judge_price_out_per_m,
        max_concurrency=6,
    )
