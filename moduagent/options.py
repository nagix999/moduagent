"""Optional groups for Agent.from_config. Components remain host-owned."""

from __future__ import annotations

from dataclasses import dataclass, field

from moduagent.observability import DiagnosticSink, EventSink
from moduagent.persistence import CheckpointStore, ConversationStore


@dataclass(frozen=True, slots=True, kw_only=True)
class PersistenceConfig:
    """Share conversation and checkpoint adapters explicitly."""

    conversation_store: ConversationStore | None = field(default=None, repr=False)
    checkpoint_store: CheckpointStore | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservabilityConfig:
    """Event and diagnostic delivery options, independent of the model."""

    event_sink: EventSink | None = field(default=None, repr=False)
    diagnostic_sink: DiagnosticSink | None = field(default=None, repr=False)
    diagnostic_timeout_seconds: float = 0.25
    diagnostic_max_pending_deliveries: int = 1024
