"""LiteLLM AI Gateway model backend for lm-evaluation-harness.

Provides a unified interface to 100+ LLM providers through the LiteLLM SDK.

Usage::

    lm_eval --model litellm \
        --model_args model=anthropic/claude-3-sonnet \
        --tasks hellaswag \
        --num_fewshot 0 \
        --apply_chat_template

See https://docs.litellm.ai/docs/providers for supported providers.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING

from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion


if TYPE_CHECKING:
    import asyncio


eval_logger = logging.getLogger(__name__)


@register_model("litellm", "litellm-chat", "litellm-chat-completions")
class LiteLLMChatCompletion(LocalChatCompletion):
    """LiteLLM chat completion model backend.

    Uses ``litellm.completion()`` to route requests to 100+ LLM providers.
    LiteLLM reads provider API keys from environment variables automatically
    (OPENAI_API_KEY, ANTHROPIC_API_KEY, COHERE_API_KEY, etc.).

    Model identifiers use provider prefixes::

        gpt-4o                              # OpenAI
        anthropic/claude-3-sonnet           # Anthropic
        gemini/gemini-pro                   # Google
        bedrock/anthropic.claude-3-sonnet   # AWS Bedrock
        azure/my-deployment                 # Azure OpenAI
    """

    def __init__(
        self,
        base_url=None,
        tokenizer_backend=None,
        tokenized_requests=None,
        drop_temperature=False,
        thinking=None,
        reasoning_effort=None,
        user=None,
        request_metadata=None,
        **kwargs,
    ):
        try:
            import litellm
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "attempted to use 'litellm' LM type, but package `litellm` "
                "is not installed. Please install via "
                "`pip install 'lm-eval[litellm]'` or `pip install litellm`",
            ) from None

        super().__init__(
            base_url=base_url,
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )
        self._litellm = litellm
        # Drop provider-unsupported params (e.g. seed on Azure AI) instead of erroring
        self._litellm.drop_params = True
        self._drop_temperature = drop_temperature
        # Extended thinking support
        # thinking can be "adaptive" (shorthand) or a dict like {"type": "adaptive"}
        if isinstance(thinking, str):
            if thinking == "adaptive":
                self._thinking = {"type": "adaptive"}
            else:
                # Assume it's a type string
                self._thinking = {"type": thinking}
        else:
            self._thinking = thinking  # e.g. {"type": "enabled", "budget_tokens": 10000}
        self._reasoning_effort = reasoning_effort  # e.g. "low", "medium", "high"
        self._user = user  # Custom user identifier for tracking in Bedrock logs
        # Request metadata for Bedrock invocation logging (key=value pairs)
        # Pass as comma-separated key=value: "user=alice,team=growth"
        self._request_metadata = None
        if request_metadata:
            self._request_metadata = {}
            for pair in request_metadata.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    self._request_metadata[k.strip()] = v.strip()

    def _strip_unsupported_params(self, payload: dict) -> dict:
        """Strip parameters not supported by certain models and inject thinking params."""
        if self._drop_temperature:
            payload.pop("temperature", None)
        # Inject extended thinking parameters
        if self._thinking:
            payload["thinking"] = self._thinking
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        # Inject user identifier for tracking in provider logs (e.g. Bedrock invocation logs)
        if self._user:
            payload["user"] = self._user
        # Inject Bedrock requestMetadata for per-call tracking in invocation logs
        if self._request_metadata:
            payload.setdefault("extra_body", {})
            payload["extra_body"]["requestMetadata"] = self._request_metadata
        return payload

    def model_call(
        self,
        messages,
        *,
        generate=True,
        gen_kwargs=None,
        **kwargs,
    ) -> dict | None:
        gen_kwargs = copy.deepcopy(gen_kwargs)
        try:
            payload = self._create_payload(
                self.create_message(messages),
                generate=generate,
                gen_kwargs=gen_kwargs,
                seed=self._seed,
                eos=self.eos_string,
                **kwargs,
            )
            payload = self._strip_unsupported_params(payload)
            response = self._litellm.completion(**payload)
            return response.model_dump()
        except Exception as e:
            eval_logger.error(
                "LiteLLM completion failed for model %s: %s", self.model, e
            )
            raise

    async def amodel_call(
        self,
        session,
        sem: asyncio.Semaphore,
        messages,
        *,
        generate=True,
        cache_keys=None,
        ctxlens: list[int] | None = None,
        gen_kwargs: dict | None = None,
        **kwargs,
    ) -> list[str] | list[tuple[float, bool]] | None:
        gen_kwargs = copy.deepcopy(gen_kwargs)
        payload = self._create_payload(
            self.create_message(messages),
            generate=generate,
            gen_kwargs=gen_kwargs,
            seed=self._seed,
            **kwargs,
        )
        payload = self._strip_unsupported_params(payload)
        cache_method = "generate_until" if generate else "loglikelihood"
        acquired = await sem.acquire()
        try:
            response = await self._litellm.acompletion(**payload)
            outputs = response.model_dump()
            answers = (
                self.parse_generations(outputs=outputs)
                if generate
                else self.parse_logprobs(
                    outputs=outputs, tokens=messages, ctxlens=ctxlens
                )
            )
            if cache_keys:
                for res, cache in zip(answers, cache_keys, strict=True):
                    if res is not None:
                        self.cache_hook.add_partial(cache_method, cache, res)
            return answers
        except BaseException as e:
            eval_logger.error("LiteLLM async completion failed: %r, retrying.", e)
            raise
        finally:
            if acquired:
                sem.release()

    def loglikelihood(self, requests, **kwargs):
        raise NotImplementedError(
            "Loglikelihood is not supported for LiteLLM chat completions. "
            "Most providers do not return logprobs via the chat API. "
            "Use generate_until tasks (e.g. --tasks gsm8k) instead."
        )

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError(
            "Rolling loglikelihood is not supported for LiteLLM chat "
            "completions. Use generate_until tasks instead."
        )
