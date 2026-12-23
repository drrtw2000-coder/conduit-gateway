"""
Shared capability-probing filters.

The capability prober and restorer issue `/v1/chat/completions` probes
(JSON mode / JSON schema / tools) to learn or re-learn a route's
capabilities. Image/video/audio generation models (e.g. kling,
seedance, firefly-image) do not expose a chat endpoint, so probing them
always returns `400 bad_request` and wastes API quota.

These helpers let the probers skip such routes up-front.
"""

from __future__ import annotations

import re

from kernel.types import Capability, Route

# Known non-chat (image/video/audio) model/provider families. These never
# support chat endpoints, so capability probing them is futile noise.
_NON_CHAT_RE = re.compile(
    r"("
    r"kling|seedance|firefly|sora|runway|pika|midjourney|"
    r"dall-e|dall_e|stable-diffusion|stable_diffusion|flux|sd-|sdxl|playground|"
    r"whisper|tts-|elevenlabs|bark|image-|video-|audio-|imagen|veo"
    r")",
    re.IGNORECASE,
)


def is_chat_capable(model_name: str) -> bool:
    """Return False for known image/video/audio generation model names."""
    return not _NON_CHAT_RE.search(model_name or "")


def should_probe_capabilities(route: Route) -> bool:
    """True if the prober should attempt chat-based capability probes.

    A chat-completions probe is pointless when:
    * the route is a known media generator (regex match on model name), or
    * the route does not even advertise basic CHAT (the prober inherently
      requires a chat endpoint to function).
    """
    if Capability.CHAT not in route.capabilities:
        return False
    if not is_chat_capable(str(route.model)):
        return False
    return True
