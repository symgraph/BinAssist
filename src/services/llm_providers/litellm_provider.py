#!/usr/bin/env python3

"""
LiteLLM Provider - Implementation for LiteLLM proxy API
Handles AWS Bedrock and other providers via LiteLLM proxy
"""

import asyncio
import json
import re
from typing import List, Dict, Any, Optional, Callable, AsyncGenerator

try:
    import openai
except ImportError:
    raise ImportError("openai package not available. Install with: pip install openai")

from .openai_platform_api_provider import OpenAIPlatformApiProvider
from .base_provider import APIProviderError, AuthenticationError, RateLimitError, NetworkError
from ..models.llm_models import (
    ChatMessage, ChatRequest, ChatResponse, ToolCall, Usage, MessageRole
)
from ..models.provider_types import ProviderType
from ..models.reasoning_models import ReasoningConfig

# Binary Ninja logging
try:
    import binaryninja
    log = binaryninja.log.Logger(0, "BinAssist")
except ImportError:
    # Fallback for testing outside Binary Ninja
    class MockLog:
        @staticmethod
        def log_info(msg): print(f"[BinAssist] INFO: {msg}")
        @staticmethod
        def log_error(msg): print(f"[BinAssist] ERROR: {msg}")
        @staticmethod
        def log_warn(msg): print(f"[BinAssist] WARN: {msg}")
        @staticmethod
        def log_debug(msg): print(f"[BinAssist] DEBUG: {msg}")
    log = MockLog()

# Prefixes a LiteLLM proxy may use for Bedrock-backed model aliases
BEDROCK_MODEL_PREFIXES = ('bedrock/', 'bedrock-', 'bedrock.')


# finish_reason values meaning the model or a safety filter declined to answer
REFUSAL_FINISH_REASONS = ('content_filter', 'content_filtered', 'refusal')


class LiteLLMProvider(OpenAIPlatformApiProvider):
    """
    LiteLLM provider for proxy access to AWS Bedrock and other models.

    Handles LiteLLM-specific quirks:
    1. Bedrock requires tools=[] even for no-tool calls
    2. Different thinking block message format for Bedrock Anthropic models
    3. Model-family-specific parameter handling

    Extends OpenAIPlatformApiProvider since LiteLLM uses OpenAI-compatible API.
    """

    # Parameter quirks learned from 400 responses, keyed by (url, model). A provider
    # is created for every request, so these must outlive the instance or each
    # request would repeat the rejected call before retrying.
    _learned_quirks: Dict[tuple, set] = {}

    def __init__(self, config: Dict[str, Any]):
        """Initialize LiteLLM provider"""
        # Initialize attributes BEFORE parent init (parent may access them)
        # We need model from config to detect family/bedrock
        self.model = config.get('model', '')
        self.model_family = self._detect_model_family()
        self.is_bedrock = self._is_bedrock_model()
        # Quirks already learned for this endpoint+model (see _learned_quirks)
        self._quirk_key = (config.get('url', ''), self.model)
        learned = self._learned_quirks.get(self._quirk_key, set())
        # The backend wants adaptive thinking instead of a token budget
        self._use_adaptive_thinking = 'adaptive_thinking' in learned
        # The backend wants a reasoning object instead of reasoning_effort
        self._use_reasoning_object = 'reasoning_object' in learned
        # Apply what is already known about this model, so the first request
        # does not have to fail before the right parameters are used
        self._apply_known_model_quirks()

        # Don't require API key for LiteLLM (depends on proxy config)
        # Override the OpenAI validation temporarily
        original_api_key = config.get('api_key', '')
        if not original_api_key:
            config['api_key'] = 'dummy-key-for-litellm'

        # Call parent init (will also set self.model from config)
        super().__init__(config)

        # Restore original api_key
        if not original_api_key:
            self.api_key = ''

        # Override timeout settings for LiteLLM/Bedrock
        # Bedrock can be significantly slower than direct API calls
        # Only recreate client if TLS is disabled (requires custom httpx client)
        timeout = self.timeout
        log.log_info(f"LiteLLM: Using extended timeout of {timeout}s for reliability")

        if self.disable_tls:
            try:
                import httpx
                import ssl
                ssl_context = ssl.create_default_context()
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
                http_client = httpx.Client(verify=False, timeout=timeout)
                self._client.close()  # Close old client
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key or 'dummy',
                    base_url=self.url if self.url else None,
                    timeout=timeout,
                    max_retries=0,
                    http_client=http_client
                )
            except Exception as e:
                log.log_warn(f"Failed to update LiteLLM client for TLS bypass: {e}")
        else:
            # Don't recreate client - use the one from parent with default settings
            # This preserves better streaming behavior from the SDK defaults
            # Just update the timeout on the existing client
            try:
                self._client.timeout = timeout
            except Exception as e:
                log.log_debug(f"Could not update client timeout: {e}")

        # Use longer retry delays for LiteLLM/Bedrock (5s base instead of 2s)
        self.rate_limit_min_delay = 5.0
        self.rate_limit_max_delay = 15.0

        log.log_info(f"LiteLLM provider initialized for model: {self.model}")
        log.log_info(f"  Model family: {self.model_family}")
        log.log_info(f"  Is Bedrock: {self.is_bedrock}")
        log.log_info(f"  Retry delays: {self.rate_limit_min_delay}s - {self.rate_limit_max_delay}s")

    @staticmethod
    def _field(obj: Any, name: str, default=None):
        """Read a field from either an SDK object or a plain dict."""
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _normalize_nonstream_response(self, response: Any) -> tuple[str, List[ToolCall], Optional[Usage], str, Optional[Dict[str, Any]]]:
        """
        Normalize LiteLLM/OpenRouter non-streaming responses.

        Some backends return SDK objects, others produce plain dicts, and a few
        edge cases can surface a bare string body. Normalize these into the
        fields our provider needs.
        """
        if isinstance(response, str):
            return response, [], None, "stop", None

        choices = self._field(response, "choices")
        if not choices:
            raise APIProviderError("No choices in LiteLLM response")

        choice = choices[0]
        message = self._field(choice, "message")
        if message is None:
            raise APIProviderError("No message in LiteLLM response choice")

        content = self._field(message, "content", "") or ""

        tool_calls: List[ToolCall] = []
        raw_tool_calls = self._field(message, "tool_calls") or []
        for tc in raw_tool_calls:
            function = self._field(tc, "function") or {}
            raw_arguments = self._field(function, "arguments", "{}") or "{}"
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError:
                log.log_warn(f"Failed to parse tool call arguments: {raw_arguments}")
                arguments = {}

            tool_calls.append(ToolCall(
                id=self._field(tc, "id", ""),
                name=self._field(function, "name", ""),
                arguments=arguments,
            ))

        usage_obj = self._field(response, "usage")
        usage = None
        if usage_obj:
            usage = Usage(
                prompt_tokens=self._field(usage_obj, "prompt_tokens", 0),
                completion_tokens=self._field(usage_obj, "completion_tokens", 0),
                total_tokens=self._field(usage_obj, "total_tokens", 0),
            )

        native_content = {}
        reasoning_content = self._field(message, "reasoning_content")
        thinking_blocks = self._field(message, "thinking_blocks")
        if reasoning_content:
            native_content["reasoning_content"] = reasoning_content
        if thinking_blocks:
            native_content["thinking_blocks"] = thinking_blocks

        finish_reason = self._field(choice, "finish_reason", "stop") or "stop"
        return content, tool_calls, usage, finish_reason, native_content or None

    def _detect_model_family(self) -> str:
        """
        Detect underlying model family from model name.

        Examples:
        - bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0 -> anthropic
        - bedrock-anthropic.claude-3-5-sonnet-20241022-v2:0 -> anthropic
        - bedrock-claude-sonnet-4-5 -> anthropic
        - bedrock.anthropic.claude-opus-4-8 -> anthropic
        - bedrock.openai.gpt-5.6-sol -> openai
        - bedrock/amazon.nova-pro-v1:0 -> amazon
        - bedrock/meta.llama3-70b-instruct-v1:0 -> meta
        - bedrock/gpt-oss-120b -> openai
        - claude-3-5-sonnet -> anthropic (non-Bedrock)
        - gpt-4o -> openai (non-Bedrock)

        Note: LiteLLM may use a 'bedrock/', 'bedrock-' or 'bedrock.' prefix depending on configuration.
        """
        model_lower = self.model.lower()

        # Bedrock models: bedrock/<provider>.<model-name> or bedrock-<model-name>
        if self._is_bedrock_model():
            if 'anthropic' in model_lower or 'claude' in model_lower:
                return 'anthropic'
            elif 'amazon' in model_lower or 'nova' in model_lower:
                return 'amazon'
            elif 'meta' in model_lower or 'llama' in model_lower:
                return 'meta'
            elif 'cohere' in model_lower:
                return 'cohere'
            elif 'ai21' in model_lower:
                return 'ai21'
            elif 'gpt' in model_lower or 'openai' in model_lower:
                return 'openai'

        # Non-Bedrock LiteLLM models
        if 'claude' in model_lower or 'anthropic' in model_lower:
            return 'anthropic'
        elif 'gpt' in model_lower or 'openai' in model_lower:
            return 'openai'
        elif 'gemini' in model_lower or 'google' in model_lower:
            return 'google'
        elif 'llama' in model_lower or 'meta' in model_lower:
            return 'meta'

        return 'unknown'

    def _is_bedrock_model(self) -> bool:
        """
        Check if this is a Bedrock model.

        Supports 'bedrock/', 'bedrock-' and 'bedrock.' prefixes, since the model
        alias exposed by a LiteLLM proxy depends on how it was configured
        (e.g. 'bedrock.anthropic.claude-opus-4-8').
        """
        return self.model.lower().startswith(BEDROCK_MODEL_PREFIXES)

    def _claude_version(self) -> Optional[tuple]:
        """
        Parse (major, minor) from current-style Claude names such as
        'claude-opus-4-8', 'claude-sonnet-5' or 'claude-haiku-4-5-20251001'.
        Returns None for other models, including legacy 'claude-3-5-sonnet' names.
        """
        match = re.search(r'claude-(?:opus|sonnet|haiku)-(\d{1,2})(?:[-.](\d{1,2}))?(?!\d)', self.model.lower())
        if not match:
            return None
        return int(match.group(1)), int(match.group(2) or 0)

    def _apply_known_model_quirks(self) -> None:
        """
        Preset parameter quirks for model generations known to need them.
        Anything not covered here is still learned from the first 400 response.
        """
        if self.model_family == 'anthropic':
            version = self._claude_version()
            # Claude 4.7 and later reject budget-based thinking
            if version and version >= (4, 7):
                self._use_adaptive_thinking = True
        elif self.model_family == 'openai' and self.is_bedrock:
            # OpenAI models on Bedrock reject reasoning_effort (with an error that
            # does not name it) and take a reasoning object instead
            self._use_reasoning_object = True

    def _create_completion(self, completion_kwargs: Dict[str, Any]):
        """
        Call the chat completions endpoint, adapting parameters the model rejects.

        Newer models return a 400 for parameters older ones required, and which
        models do so is not discoverable up front:
        - `thinking.type.enabled` + budget_tokens is replaced by `thinking.type.adaptive`
          + `output_config.effort` (e.g. Claude Opus 5.x)
        - `reasoning_effort` is rejected with a generic "request is not valid" error
          by OpenAI models on Bedrock, which take a `reasoning: {effort}` object instead

        Retry with the offending parameter fixed. Once a request succeeds, remember
        what it took for this endpoint and model, so later requests (and later
        provider instances) skip the failed calls.
        """
        tried = set()
        while True:
            if self._use_adaptive_thinking:
                self._apply_adaptive_thinking(completion_kwargs)
            if self._use_reasoning_object:
                self._apply_reasoning_object(completion_kwargs)
            try:
                response = self._client.chat.completions.create(**completion_kwargs)
            except openai.BadRequestError as e:
                error_lower = str(e).lower()
                thinking = (completion_kwargs.get("extra_body") or {}).get("thinking") or {}
                if thinking.get("type") == "enabled" and "thinking.type.adaptive" in error_lower:
                    log.log_warn(f"LiteLLM: Model '{self.model}' requires adaptive thinking, retrying")
                    self._use_adaptive_thinking = True
                    tried.add('adaptive_thinking')
                elif "reasoning_effort" in completion_kwargs and "request is not valid" in error_lower:
                    # The error does not name the parameter, so this is a best guess;
                    # it is only remembered if the retry succeeds
                    log.log_warn(f"LiteLLM: Model '{self.model}' rejected the request, retrying with a reasoning object instead of reasoning_effort")
                    self._use_reasoning_object = True
                    tried.add('reasoning_object')
                else:
                    raise
                continue
            except openai.APIStatusError as e:
                # A refusal can also surface as a 500: the proxy fails to parse a
                # finish_reason it does not know (e.g. 'content_filtered')
                error_text = str(e)
                if "finish_reason" in error_text:
                    for reason in sorted(REFUSAL_FINISH_REASONS, key=len, reverse=True):
                        if f"input_value='{reason}'" in error_text or f"input_value=\\'{reason}\\'" in error_text:
                            raise self._refusal_error(reason) from e
                raise
            if tried:
                self._learned_quirks.setdefault(self._quirk_key, set()).update(tried)
            return response

    def _refusal_error(self, finish_reason: str) -> APIProviderError:
        """Build the error shown when the model returns no answer because it declined."""
        log.log_warn(f"LiteLLM: Model '{self.model}' declined the request (finish_reason={finish_reason})")
        return APIProviderError(
            f"{self.model} declined to answer this request (finish_reason={finish_reason}). "
            "The model's safety filter blocked it and returned no content. "
            "Try a different model for this request."
        )

    def _apply_reasoning_object(self, completion_kwargs: Dict[str, Any]) -> None:
        """Send reasoning effort as `reasoning: {effort}` instead of `reasoning_effort`."""
        effort = completion_kwargs.pop("reasoning_effort", None)
        if effort:
            completion_kwargs.setdefault("extra_body", {})["reasoning"] = {"effort": effort}

    def _apply_adaptive_thinking(self, completion_kwargs: Dict[str, Any]) -> None:
        """Rewrite a budget-based thinking request into the adaptive form."""
        extra_body = completion_kwargs.get("extra_body") or {}
        if (extra_body.get("thinking") or {}).get("type") != "enabled":
            return
        # Without display=summarized these models return empty thinking text
        extra_body["thinking"] = {"type": "adaptive", "display": "summarized"}
        effort = ReasoningConfig.from_string(self.config.get('reasoning_effort', 'none')).get_effort_string()
        if effort:
            extra_body["output_config"] = {"effort": effort}

    def _prepare_completion_kwargs(self, request: ChatRequest) -> Dict[str, Any]:
        """
        Prepare completion kwargs with LiteLLM/Bedrock quirks handled.

        Quirks:
        1. Bedrock requires tools=[] even when not using tools
        2. Bedrock Anthropic has different reasoning parameter handling
        """
        # Start with base kwargs from OpenAI provider logic
        openai_messages = self._prepare_messages(request.messages)

        completion_kwargs = {
            "model": self.model,
            "messages": openai_messages,
            "stream": request.stream
        }

        # Handle token limits
        if self._is_reasoning_model():
            completion_kwargs["max_completion_tokens"] = min(
                request.max_tokens or self.max_tokens, self.max_tokens
            )
        else:
            completion_kwargs["max_tokens"] = min(
                request.max_tokens or self.max_tokens, self.max_tokens
            )

        # Temperature is deliberately never sent. Current Claude and GPT models
        # reject the parameter outright, older Claude models require it unset (or 1)
        # when thinking is on, and every model has a sensible default without it.

        # Handle tools parameter
        # Get tools from request (may be None, [], or a list of tools)
        request_tools = getattr(request, 'tools', None)

        if request_tools:
            # Tools provided by orchestrator (either for actual use or for Bedrock compatibility)
            completion_kwargs["tools"] = request_tools
            log.log_debug(f"LiteLLM: Using {len(request_tools)} tools from request")
        # Note: Don't add empty tools array - it can interfere with streaming on some backends
        # The Bedrock compatibility quirk was causing streaming issues

        # Handle reasoning effort based on model family
        reasoning_effort_str = self.config.get('reasoning_effort', 'none')
        if reasoning_effort_str and reasoning_effort_str != 'none':
            if self.model_family == 'openai':
                # OpenAI models (including gpt-oss) support reasoning_effort parameter
                from ..models.reasoning_models import ReasoningConfig
                reasoning_config = ReasoningConfig.from_string(reasoning_effort_str)
                effort = reasoning_config.get_openai_reasoning_effort()
                if effort:
                    completion_kwargs["reasoning_effort"] = effort
                    log.log_info(f"LiteLLM: Using reasoning_effort={effort} for OpenAI model {self.model}")
            elif self.model_family == 'anthropic':
                # Anthropic models via LiteLLM need thinking params passed through extra_body
                # so they get forwarded to Bedrock/Anthropic backend
                from ..models.reasoning_models import ReasoningConfig
                reasoning_config = ReasoningConfig.from_string(reasoning_effort_str)
                budget_tokens = reasoning_config.get_anthropic_budget()
                if budget_tokens and self._use_adaptive_thinking:
                    # Newer Claude models size their own thinking; effort is a hint
                    completion_kwargs["extra_body"] = completion_kwargs.get("extra_body", {})
                    completion_kwargs["extra_body"]["thinking"] = {"type": "enabled"}
                    self._apply_adaptive_thinking(completion_kwargs)
                    log.log_info(f"LiteLLM: Using adaptive thinking (effort={reasoning_effort_str}) for Anthropic model {self.model}")
                    budget_tokens = None
                if budget_tokens:
                    # Anthropic requires max_tokens > budget_tokens; small requests
                    # (e.g. the connection test) would otherwise be rejected
                    token_key = "max_completion_tokens" if "max_completion_tokens" in completion_kwargs else "max_tokens"
                    if completion_kwargs[token_key] <= budget_tokens:
                        completion_kwargs[token_key] = min(budget_tokens + completion_kwargs[token_key], self.max_tokens)
                    if completion_kwargs[token_key] <= budget_tokens:
                        budget_tokens = None
                        log.log_warn("LiteLLM: max_tokens too small for a thinking budget, thinking disabled for this request")
                if budget_tokens:
                    # Use extra_body to pass Anthropic-native parameters through the proxy
                    completion_kwargs["extra_body"] = completion_kwargs.get("extra_body", {})
                    completion_kwargs["extra_body"]["thinking"] = {
                        "type": "enabled",
                        "budget_tokens": budget_tokens
                    }
                    log.log_info(f"LiteLLM: Using thinking.budget_tokens={budget_tokens} for Anthropic model {self.model}")
            else:
                # Other model families - skip reasoning_effort
                log.log_debug(f"LiteLLM: Skipping reasoning_effort param for {self.model_family} model family")

        return completion_kwargs

    def _prepare_messages(self, messages: List[ChatMessage]) -> List[Dict[str, Any]]:
        """
        Convert BinAssist ChatMessage objects to LiteLLM format.

        LiteLLM expects OpenAI format and handles translation to backend formats
        (Anthropic, Bedrock, etc.) internally. We must use OpenAI format here.

        For Anthropic models with extended thinking, we must include thinking_blocks
        in assistant messages to satisfy Anthropic's requirement that assistant messages
        start with thinking blocks when thinking is enabled.
        """
        # Use OpenAI format - LiteLLM handles translation to Anthropic/Bedrock
        result = super()._prepare_messages(messages)

        # Check if thinking is enabled for Anthropic models
        reasoning_effort_str = self.config.get('reasoning_effort', 'none')
        thinking_enabled = (
            reasoning_effort_str and
            reasoning_effort_str != 'none' and
            self.model_family == 'anthropic'
        )

        # Enhance messages with thinking_blocks if present in native_content
        for i, msg in enumerate(messages):
            if msg.role == MessageRole.ASSISTANT and hasattr(msg, 'native_content') and msg.native_content:
                native = msg.native_content

                # Check for thinking_blocks in native_content
                if isinstance(native, dict):
                    thinking_blocks = native.get('thinking_blocks')
                    reasoning_content = native.get('reasoning_content')

                    if thinking_blocks:
                        result[i]['thinking_blocks'] = thinking_blocks
                        log.log_debug(f"LiteLLM: Added {len(thinking_blocks)} thinking_blocks to message {i}")

                    if reasoning_content:
                        result[i]['reasoning_content'] = reasoning_content
                        log.log_debug(f"LiteLLM: Added reasoning_content ({len(reasoning_content)} chars) to message {i}")

        # Debug: Log the messages being sent to LiteLLM
        log.log_info(f"🔍 LITELLM _prepare_messages DEBUG - {len(messages)} ChatMessages -> {len(result)} API messages:")
        for i, msg in enumerate(result):
            role = msg.get('role', 'unknown')
            content_preview = str(msg.get('content', ''))[:100]
            has_tool_calls = 'tool_calls' in msg
            has_tool_call_id = 'tool_call_id' in msg
            has_thinking = 'thinking_blocks' in msg or 'reasoning_content' in msg
            log.log_info(f"  [{i}] role={role}, has_tool_calls={has_tool_calls}, has_tool_call_id={has_tool_call_id}, has_thinking={has_thinking}, content={content_preview}...")
            if has_tool_calls:
                for tc in msg['tool_calls']:
                    log.log_info(f"       tool_call: id={tc.get('id', 'N/A')}, name={tc.get('function', {}).get('name', 'N/A')}")
            if has_tool_call_id:
                log.log_info(f"       tool_call_id={msg.get('tool_call_id')}, name={msg.get('name', 'N/A')}")
            if has_thinking:
                log.log_info(f"       thinking_blocks={len(msg.get('thinking_blocks', []))}, reasoning_content={len(msg.get('reasoning_content', '')) if msg.get('reasoning_content') else 0} chars")

        # Fix empty content in assistant messages with tool calls
        # Bedrock rejects content blocks with empty text (OpenAI format `content: ""`
        # becomes Bedrock format `content: [{"type": "text", "text": ""}]` which fails)
        for msg in result:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                content = msg.get("content")
                if content is None or (isinstance(content, str) and not content.strip()):
                    msg["content"] = " "  # Minimal non-empty content
                    log.log_debug(f"LiteLLM: Fixed empty content in assistant message with tool calls")

        return result

    def get_provider_type(self) -> ProviderType:
        """Return LITELLM provider type"""
        return ProviderType.LITELLM

    def _is_reasoning_model(self) -> bool:
        """
        Check if the current model is a reasoning model.

        Extends parent to handle Bedrock model naming.
        """
        # Check if Bedrock model wraps a reasoning model
        if self.is_bedrock:
            model_lower = self.model.lower()
            # Bedrock doesn't currently support o* models, but future-proof
            if any(x in model_lower for x in ['o1', 'o2', 'o3', 'o4', 'gpt-5']):
                return True

        # Fall back to parent logic
        return super()._is_reasoning_model()

    async def _chat_completion_impl(self, request: ChatRequest,
                                    native_message_callback: Optional[Callable[[Dict[str, Any], ProviderType], None]] = None) -> ChatResponse:
        """Internal implementation of chat completion with LiteLLM/Bedrock quirks"""
        try:
            # Use our quirk-aware completion kwargs builder
            completion_kwargs = self._prepare_completion_kwargs(request)
            completion_kwargs["stream"] = False

            # Make API call
            response = self._create_completion(completion_kwargs)

            content, tool_calls, usage, finish_reason, native_content_for_response = (
                self._normalize_nonstream_response(response)
            )
            if finish_reason in REFUSAL_FINISH_REASONS and not content and not tool_calls:
                raise self._refusal_error(finish_reason)

            # Call native message callback with actual response
            if native_message_callback:
                if isinstance(response, str):
                    native_message = {
                        "role": "assistant",
                        "content": content,
                        "model": self.model,
                        "finish_reason": finish_reason,
                    }
                else:
                    choices = self._field(response, "choices") or []
                    choice = choices[0]
                    message = self._field(choice, "message") or {}
                    native_message = {
                        "role": "assistant",
                        "content": content,
                        "model": self._field(response, "model", self.model),
                        "id": self._field(response, "id"),
                        "object": self._field(response, "object"),
                        "created": self._field(response, "created"),
                        "finish_reason": finish_reason
                    }

                    raw_tool_calls = self._field(message, "tool_calls") or []
                    if raw_tool_calls:
                        native_message["tool_calls"] = [
                            {
                                "id": self._field(tc, "id"),
                                "type": self._field(tc, "type"),
                                "function": {
                                    "name": self._field(self._field(tc, "function") or {}, "name"),
                                    "arguments": self._field(self._field(tc, "function") or {}, "arguments")
                                }
                            }
                            for tc in raw_tool_calls
                        ]

                    if native_content_for_response:
                        native_message.update(native_content_for_response)

                    if usage:
                        native_message["usage"] = {
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens
                        }

                native_message_callback(native_message, self.get_provider_type())

            return ChatResponse(
                content=content,
                model=self.model,
                usage=usage,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                native_content=native_content_for_response if native_content_for_response else None
            )

        except APIProviderError:
            raise
        except openai.AuthenticationError as e:
            log.log_error(f"Authentication error: {e}")
            raise AuthenticationError(f"LiteLLM authentication failed: {e}")
        except openai.RateLimitError as e:
            log.log_error(f"Rate limit error: {e}")
            raise RateLimitError(f"LiteLLM rate limit exceeded: {e}")
        except openai.APITimeoutError as e:
            # Timeouts are common with Bedrock due to slow inference and throttling
            log.log_warn(f"LiteLLM request timeout (may be Bedrock throttling): {e}")
            raise NetworkError(f"LiteLLM request timed out: {e}")
        except openai.APIConnectionError as e:
            log.log_error(f"Connection error: {e}")
            # Check if this might be throttling
            error_str = str(e).lower()
            if any(keyword in error_str for keyword in ['throttl', 'too many requests', '429', 'rate limit']):
                log.log_warn("Detected potential throttling - will retry with backoff")
                raise RateLimitError(f"LiteLLM throttled: {e}")
            raise NetworkError(f"LiteLLM connection failed: {e}")
        except openai.BadRequestError as e:
            # Enhanced error handling for Bedrock-specific errors
            error_message = str(e)
            if "doesn't support tool use in streaming mode" in error_message:
                log.log_error(
                    f"Bedrock streaming+tools error: {e}. "
                    "This should be handled automatically for Meta models. Please report this issue."
                )
            elif "doesn't support tool calling without" in error_message:
                log.log_error(
                    f"Bedrock tool calling error: {e}. "
                    "This should be handled automatically. Please report this issue."
                )
            elif "Expected `thinking` or `redacted_thinking`" in error_message:
                log.log_error(
                    f"Bedrock thinking format error: {e}. "
                    "Try disabling reasoning_effort in settings."
                )
            elif any(keyword in error_message.lower() for keyword in ['throttl', 'too many requests']):
                log.log_warn("Detected throttling in error message - will retry with backoff")
                raise RateLimitError(f"LiteLLM throttled: {e}")
            raise APIProviderError(f"LiteLLM API error: {e}")
        except openai.APIError as e:
            log.log_error(f"LiteLLM API error: {e}")
            raise APIProviderError(f"LiteLLM API error: {e}")
        except Exception as e:
            log.log_error(f"Chat completion failed: {e}")
            raise APIProviderError(f"Unexpected error during chat completion: {e}")

    async def _chat_completion_stream_impl(self, request: ChatRequest,
                                          native_message_callback: Optional[Callable[[Dict[str, Any], ProviderType], None]] = None) -> AsyncGenerator[ChatResponse, None]:
        """Internal implementation of streaming chat completion with LiteLLM/Bedrock quirks"""
        try:
            # LITELLM/BEDROCK QUIRK #3: Meta models don't support tool use in streaming mode
            # Fall back to non-streaming if Meta model + tools
            # Note: Applies to all Meta models since they're typically routed through Bedrock
            request_tools = getattr(request, 'tools', None)

            # Check if thinking is enabled
            reasoning_effort_str = self.config.get('reasoning_effort', 'none')
            thinking_enabled = reasoning_effort_str and reasoning_effort_str != 'none'

            # LITELLM/ANTHROPIC QUIRK: Streaming with thinking + tools doesn't provide signatures
            # Anthropic requires signatures on thinking blocks for tool calling continuation
            # Fall back to non-streaming for Anthropic models with thinking + tools
            needs_nonstreaming_for_thinking = (
                self.model_family == 'anthropic' and
                thinking_enabled and
                request_tools and len(request_tools) > 0
            )

            needs_nonstreaming_fallback = (
                (self.model_family == 'meta' and request_tools and len(request_tools) > 0) or
                needs_nonstreaming_for_thinking
            )

            if needs_nonstreaming_fallback:
                if needs_nonstreaming_for_thinking:
                    log.log_info(
                        f"LiteLLM: Using non-streaming mode for Anthropic model '{self.model}' with thinking+tools "
                        f"(streaming doesn't provide thinking block signatures required for tool continuation)"
                    )
                else:
                    log.log_info(
                        f"LiteLLM: Using non-streaming mode for Meta model '{self.model}' with tools "
                        f"(streaming+tools not supported on Bedrock)"
                    )
                # Call non-streaming API with native_message_callback to capture thinking_blocks
                non_streaming_response = await self.chat_completion(request, native_message_callback)

                # Yield the full content at once (no fake chunking)
                if non_streaming_response.content:
                    yield ChatResponse(
                        content=non_streaming_response.content,
                        model=self.model,
                        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                        tool_calls=[],
                        finish_reason="",
                        is_streaming=True
                    )

                # Yield the final response with tool calls, usage, and native_content
                yield ChatResponse(
                    content="",
                    model=non_streaming_response.model,
                    usage=non_streaming_response.usage,
                    tool_calls=non_streaming_response.tool_calls,
                    finish_reason=non_streaming_response.finish_reason,
                    is_streaming=False,  # Mark as final
                    native_content=non_streaming_response.native_content  # Pass through from non-streaming
                )
                return

            # Use our quirk-aware completion kwargs builder
            completion_kwargs = self._prepare_completion_kwargs(request)
            completion_kwargs["stream"] = True
            # Add stream_options for better streaming control (if supported by backend)
            completion_kwargs["stream_options"] = {"include_usage": True}

            # Make streaming API call
            stream = self._create_completion(completion_kwargs)

            accumulated_content = ""
            accumulated_reasoning = ""  # Track reasoning content for thinking-enabled models
            building_tool_calls = {}  # tool_index -> partial tool data
            thinking_blocks = []  # Store complete thinking blocks when received

            try:
                finished = False
                for chunk in stream:
                    if not chunk.choices or finished:
                        continue

                    choice = chunk.choices[0]
                    delta = choice.delta

                    # Handle reasoning content delta (LiteLLM Anthropic thinking)
                    if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                        accumulated_reasoning += delta.reasoning_content

                    # Handle content delta - yield immediately for responsive streaming
                    if delta.content is not None and delta.content:
                        accumulated_content += delta.content
                        yield ChatResponse(
                            content=delta.content,
                            model=self.model,
                            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                            tool_calls=[],
                            finish_reason="",
                            is_streaming=True
                        )
                        # Yield control to event loop for responsive UI updates
                        await asyncio.sleep(0)

                    # Handle tool call deltas - accumulate across chunks
                    if delta.tool_calls:
                        for tc_delta in delta.tool_calls:
                            tool_index = tc_delta.index if hasattr(tc_delta, 'index') else 0

                            # Initialize tool call if not seen before
                            if tool_index not in building_tool_calls:
                                building_tool_calls[tool_index] = {
                                    'id': tc_delta.id or f"tool_call_{tool_index}",
                                    'name': '',
                                    'arguments': ''
                                }

                            # Update tool call data from delta
                            if tc_delta.id:
                                building_tool_calls[tool_index]['id'] = tc_delta.id

                            if tc_delta.function:
                                if tc_delta.function.name:
                                    building_tool_calls[tool_index]['name'] = tc_delta.function.name

                                if tc_delta.function.arguments:
                                    building_tool_calls[tool_index]['arguments'] += tc_delta.function.arguments

                    # Handle finish reason
                    if choice.finish_reason and not finished:
                        if choice.finish_reason in REFUSAL_FINISH_REASONS and not accumulated_content:
                            raise self._refusal_error(choice.finish_reason)
                        # Convert accumulated tool calls to ToolCall objects
                        final_tool_calls = []
                        for tool_index, tool_data in building_tool_calls.items():
                            if tool_data['name']:  # Only include tools with names
                                try:
                                    arguments = json.loads(tool_data['arguments']) if tool_data['arguments'] else {}
                                except json.JSONDecodeError:
                                    log.log_warn(f"Failed to parse tool call arguments: {tool_data['arguments']}")
                                    arguments = {}

                                tool_call = ToolCall(
                                    id=tool_data['id'],
                                    name=tool_data['name'],
                                    arguments=arguments
                                )
                                final_tool_calls.append(tool_call)

                        # Call native message callback with complete streaming response
                        if native_message_callback:
                            native_message = {
                                "role": "assistant",
                                "content": accumulated_content,
                                "model": self.model,
                                "finish_reason": choice.finish_reason,
                                "streaming": True  # Mark as reconstructed from streaming
                            }

                            # Add tool calls if present
                            if final_tool_calls:
                                native_message["tool_calls"] = [
                                    {
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": json.dumps(tc.arguments) if isinstance(tc.arguments, dict) else tc.arguments
                                        }
                                    }
                                    for tc in final_tool_calls
                                ]

                            # Add thinking/reasoning content if present (Anthropic models)
                            if accumulated_reasoning:
                                native_message["reasoning_content"] = accumulated_reasoning
                                log.log_info(f"LiteLLM streaming: Captured reasoning_content ({len(accumulated_reasoning)} chars)")
                                # Create thinking_blocks structure for Anthropic compatibility
                                thinking_blocks.append({
                                    "type": "thinking",
                                    "thinking": accumulated_reasoning,
                                    "signature": None  # Signature not available in streaming
                                })

                            if thinking_blocks:
                                native_message["thinking_blocks"] = thinking_blocks
                                log.log_info(f"LiteLLM streaming: Captured {len(thinking_blocks)} thinking_blocks")

                            native_message_callback(native_message, self.get_provider_type())

                        # Build native_content with thinking blocks for ReAct to capture
                        native_content_for_response = {}
                        if accumulated_reasoning:
                            native_content_for_response["reasoning_content"] = accumulated_reasoning
                        if thinking_blocks:
                            native_content_for_response["thinking_blocks"] = thinking_blocks

                        # Emit final response with tool calls AND native_content
                        final_response = ChatResponse(
                            content="",  # Empty content since all sent as deltas
                            model=self.model,
                            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                            tool_calls=final_tool_calls,
                            finish_reason=choice.finish_reason,
                            is_streaming=False,  # Mark as final response
                            native_content=native_content_for_response if native_content_for_response else None
                        )
                        yield final_response
                        finished = True

            except StopIteration:
                pass

        except APIProviderError:
            raise
        except openai.AuthenticationError as e:
            log.log_error(f"Authentication error: {e}")
            raise AuthenticationError(f"LiteLLM authentication failed: {e}")
        except openai.RateLimitError as e:
            log.log_error(f"Rate limit error: {e}")
            raise RateLimitError(f"LiteLLM rate limit exceeded: {e}")
        except openai.APITimeoutError as e:
            # Timeouts are common with Bedrock due to slow inference and throttling
            log.log_warn(f"LiteLLM streaming timeout (may be Bedrock throttling): {e}")
            raise NetworkError(f"LiteLLM streaming timed out: {e}")
        except openai.APIConnectionError as e:
            log.log_error(f"Connection error: {e}")
            # Check if this might be throttling
            error_str = str(e).lower()
            if any(keyword in error_str for keyword in ['throttl', 'too many requests', '429', 'rate limit']):
                log.log_warn("Detected potential throttling - will retry with backoff")
                raise RateLimitError(f"LiteLLM throttled: {e}")
            raise NetworkError(f"LiteLLM connection failed: {e}")
        except openai.BadRequestError as e:
            # Enhanced error handling for Bedrock-specific errors
            error_message = str(e)
            if "doesn't support tool use in streaming mode" in error_message:
                log.log_error(
                    f"Bedrock streaming+tools error: {e}. "
                    "This should be handled automatically for Meta models. Please report this issue."
                )
            elif "doesn't support tool calling without" in error_message:
                log.log_error(
                    f"Bedrock tool calling error: {e}. "
                    "This should be handled automatically. Please report this issue."
                )
            elif "Expected `thinking` or `redacted_thinking`" in error_message:
                log.log_error(
                    f"Bedrock thinking format error: {e}. "
                    "Try disabling reasoning_effort in settings."
                )
            elif any(keyword in error_message.lower() for keyword in ['throttl', 'too many requests']):
                log.log_warn("Detected throttling in error message - will retry with backoff")
                raise RateLimitError(f"LiteLLM throttled: {e}")
            raise APIProviderError(f"LiteLLM API error: {e}")
        except openai.APIError as e:
            log.log_error(f"LiteLLM API error: {e}")
            raise APIProviderError(f"LiteLLM API error: {e}")
        except Exception as e:
            log.log_error(f"Streaming completion failed: {e}")
            raise APIProviderError(f"Unexpected error during streaming completion: {e}")
