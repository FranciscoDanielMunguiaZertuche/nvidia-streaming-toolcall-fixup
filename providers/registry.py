"""Provider descriptors, factory, and runtime registry."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping

from config.provider_catalog import (
    PROVIDER_CATALOG,
    SUPPORTED_PROVIDER_IDS,
    ProviderDescriptor,
)
from config.settings import Settings
from providers.base import BaseProvider, ProviderConfig
from providers.exceptions import AuthenticationError, UnknownProviderTypeError

ProviderFactory = Callable[[ProviderConfig, Settings], BaseProvider]

# Backwards-compatible name for the catalog (single source: ``config.provider_catalog``).
PROVIDER_DESCRIPTORS: dict[str, ProviderDescriptor] = PROVIDER_CATALOG


def _create_nvidia_nim(config: ProviderConfig, settings: Settings) -> BaseProvider:
    from providers.nvidia_nim import NvidiaNimProvider

    return NvidiaNimProvider(config, nim_settings=settings.nim)


def _create_open_router(config: ProviderConfig, _settings: Settings) -> BaseProvider:
    from providers.open_router import OpenRouterProvider

    return OpenRouterProvider(config)


def _create_deepseek(config: ProviderConfig, _settings: Settings) -> BaseProvider:
    from providers.deepseek import DeepSeekProvider

    return DeepSeekProvider(config)


def _create_lmstudio(config: ProviderConfig, _settings: Settings) -> BaseProvider:
    from providers.lmstudio import LMStudioProvider

    return LMStudioProvider(config)


def _create_llamacpp(config: ProviderConfig, _settings: Settings) -> BaseProvider:
    from providers.llamacpp import LlamaCppProvider

    return LlamaCppProvider(config)


def _create_ollama(config: ProviderConfig, _settings: Settings) -> BaseProvider:
    from providers.ollama import OllamaProvider

    return OllamaProvider(config)


PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    "nvidia_nim": _create_nvidia_nim,
    "open_router": _create_open_router,
    "deepseek": _create_deepseek,
    "lmstudio": _create_lmstudio,
    "llamacpp": _create_llamacpp,
    "ollama": _create_ollama,
}

if set(PROVIDER_DESCRIPTORS) != set(SUPPORTED_PROVIDER_IDS) or set(
    PROVIDER_FACTORIES
) != set(SUPPORTED_PROVIDER_IDS):
    raise AssertionError(
        "PROVIDER_DESCRIPTORS, PROVIDER_FACTORIES, and SUPPORTED_PROVIDER_IDS are out of sync: "
        f"descriptors={set(PROVIDER_DESCRIPTORS)!r} factories={set(PROVIDER_FACTORIES)!r} "
        f"ids={set(SUPPORTED_PROVIDER_IDS)!r}"
    )


def _string_attr(settings: Settings, attr_name: str | None, default: str = "") -> str:
    if attr_name is None:
        return default
    value = getattr(settings, attr_name, default)
    return value if isinstance(value, str) else default


def _nvidia_nim_api_key_for_model(settings: Settings, claude_model: str) -> str:
    """Select NVIDIA NIM API key based on Claude model tier.

    Per-tier keys (``NVIDIA_NIM_API_KEY_SONNET``, ``NVIDIA_NIM_API_KEY_OPUS``)
    take precedence over the base ``NVIDIA_NIM_API_KEY``.
    """
    name_lower = claude_model.lower()
    if "opus" in name_lower and settings.nvidia_nim_api_key_opus:
        return settings.nvidia_nim_api_key_opus
    if "sonnet" in name_lower and settings.nvidia_nim_api_key_sonnet:
        return settings.nvidia_nim_api_key_sonnet
    return settings.nvidia_nim_api_key


def _nvidia_nim_cache_key(
    provider_id: str, claude_model: str, settings: Settings
) -> str:
    """Compute the provider cache key for NVIDIA NIM, including the API key tier.

    Different API keys need separate provider/client instances because the
    OpenAI client holds the key at construction time.
    """
    key = _nvidia_nim_api_key_for_model(settings, claude_model)
    base_key = settings.nvidia_nim_api_key
    if key and key != base_key and key == settings.nvidia_nim_api_key_opus:
        return f"{provider_id}:opus"
    if key and key != base_key and key == settings.nvidia_nim_api_key_sonnet:
        return f"{provider_id}:sonnet"
    return provider_id


def _credential_for(descriptor: ProviderDescriptor, settings: Settings) -> str:
    if descriptor.static_credential is not None:
        return descriptor.static_credential
    if descriptor.credential_attr:
        return _string_attr(settings, descriptor.credential_attr)
    return ""


def _require_credential(descriptor: ProviderDescriptor, credential: str) -> None:
    if descriptor.credential_env is None:
        return
    if credential and credential.strip():
        return
    message = f"{descriptor.credential_env} is not set. Add it to your .env file."
    if descriptor.credential_url:
        message = f"{message} Get a key at {descriptor.credential_url}"
    raise AuthenticationError(message)


def build_provider_config(
    descriptor: ProviderDescriptor,
    settings: Settings,
    *,
    api_key_override: str | None = None,
) -> ProviderConfig:
    credential = (
        api_key_override if api_key_override else _credential_for(descriptor, settings)
    )
    _require_credential(descriptor, credential)
    base_url = _string_attr(
        settings, descriptor.base_url_attr, descriptor.default_base_url or ""
    )
    proxy = _string_attr(settings, descriptor.proxy_attr)
    return ProviderConfig(
        api_key=credential,
        base_url=base_url or descriptor.default_base_url,
        rate_limit=settings.provider_rate_limit,
        rate_window=settings.provider_rate_window,
        max_concurrency=settings.provider_max_concurrency,
        http_read_timeout=settings.http_read_timeout,
        http_write_timeout=settings.http_write_timeout,
        http_connect_timeout=settings.http_connect_timeout,
        enable_thinking=settings.enable_model_thinking,
        proxy=proxy,
        log_raw_sse_events=settings.log_raw_sse_events,
        log_api_error_tracebacks=settings.log_api_error_tracebacks,
    )


def create_provider(
    provider_id: str,
    settings: Settings,
    *,
    api_key_override: str | None = None,
) -> BaseProvider:
    descriptor = PROVIDER_DESCRIPTORS.get(provider_id)
    if descriptor is None:
        supported = "', '".join(PROVIDER_DESCRIPTORS)
        raise UnknownProviderTypeError(
            f"Unknown provider_type: '{provider_id}'. Supported: '{supported}'"
        )

    config = build_provider_config(
        descriptor, settings, api_key_override=api_key_override
    )
    factory = PROVIDER_FACTORIES.get(provider_id)
    if factory is None:
        raise AssertionError(f"Unhandled provider descriptor: {provider_id}")
    return factory(config, settings)


class ProviderRegistry:
    """Cache and clean up provider instances by provider id."""

    def __init__(self, providers: MutableMapping[str, BaseProvider] | None = None):
        self._providers = providers if providers is not None else {}

    def is_cached(
        self,
        provider_id: str,
        *,
        claude_model: str | None = None,
        settings: Settings | None = None,
    ) -> bool:
        """Return whether a provider for this id is already in the cache."""
        cache_key = provider_id
        if provider_id == "nvidia_nim" and claude_model and settings:
            cache_key = _nvidia_nim_cache_key(provider_id, claude_model, settings)
        return cache_key in self._providers

    def get(
        self,
        provider_id: str,
        settings: Settings,
        *,
        claude_model: str | None = None,
    ) -> BaseProvider:
        api_key_override: str | None = None
        cache_key = provider_id
        if provider_id == "nvidia_nim" and claude_model:
            api_key_override = _nvidia_nim_api_key_for_model(settings, claude_model)
            cache_key = _nvidia_nim_cache_key(provider_id, claude_model, settings)
        if cache_key not in self._providers:
            self._providers[cache_key] = create_provider(
                provider_id, settings, api_key_override=api_key_override
            )
        return self._providers[cache_key]

    async def cleanup(self) -> None:
        """Call ``cleanup`` on every cached provider, then clear the cache.

        Attempts all providers even if one fails. A single failure is re-raised
        as-is; multiple failures are wrapped in :exc:`ExceptionGroup`.
        """
        items = list(self._providers.items())
        errors: list[Exception] = []
        try:
            for _pid, provider in items:
                try:
                    await provider.cleanup()
                except Exception as e:
                    errors.append(e)
        finally:
            self._providers.clear()
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            msg = "One or more provider cleanups failed"
            raise ExceptionGroup(msg, errors)
