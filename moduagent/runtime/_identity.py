"""Resolve trusted claims and bind one Agent identity to a run and its events."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from moduagent.errors import ConfigurationError, StateMigrationError
from moduagent.persistence.snapshot import identity_scope_digest
from moduagent.runtime.context import RunContext, RunRequest

if TYPE_CHECKING:
    from moduagent.composition import AgentSpec
    from moduagent.definitions import AgentDefinition, RuntimeBindings
    from moduagent.persistence import ConversationStore, RunSnapshot
    from moduagent.profiles import RuntimeProfile


def _optional_runtime_identifier(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _required_identity_claim(value: Any) -> str:
    claim = _optional_runtime_identifier(value)
    if claim is None or len(claim) > 256 or not claim.isprintable():
        raise ConfigurationError("trusted identity claim is missing or invalid")
    return claim


def _identity_from_mapping(
    value: Mapping[str, Any],
    keys: tuple[str, ...],
) -> str | None:
    for key in keys:
        if key in value and value[key] is not None:
            return _required_identity_claim(value[key])
    return None


async def _resolve_identity_provider(
    provider: Any,
    user_context: Mapping[str, Any],
    *,
    keys: tuple[str, ...],
) -> str | None:
    if provider is None:
        return None
    resolver = getattr(provider, "resolve", None)
    if not callable(resolver):
        resolver = provider if callable(provider) else None
    if resolver is None:
        raise ConfigurationError("trusted identity provider is invalid")
    try:
        signature = inspect.signature(resolver)
    except (TypeError, ValueError):
        value = resolver(dict(user_context))
    else:
        positional = tuple(
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }
        )
        value = resolver(dict(user_context)) if positional else resolver()
    if inspect.isawaitable(value):
        value = await value
    if isinstance(value, Mapping):
        claim = _identity_from_mapping(value, keys)
    else:
        claim = _required_identity_claim(value)
    if claim is None:
        raise ConfigurationError("trusted identity provider returned no claim")
    return claim


async def resolve_claims(
    request: RunRequest, bindings: RuntimeBindings | None
) -> dict[str, str]:
    """Child runs inherit parent claims. Root providers precede user_context."""

    incoming = request.delegation_context
    if incoming is not None:
        tenant = _required_identity_claim(getattr(incoming, "tenant", None))
        principal = _required_identity_claim(getattr(incoming, "principal", None))
    else:
        tenant_provider = getattr(bindings, "tenant_context_provider", None)
        principal_provider = getattr(bindings, "principal_context_provider", None)
        tenant = await _resolve_identity_provider(
            tenant_provider,
            request.user_context,
            keys=("tenant_id", "tenant", "id"),
        )
        principal = await _resolve_identity_provider(
            principal_provider,
            request.user_context,
            keys=("principal_id", "principal", "id"),
        )
        if tenant is None:
            tenant = _identity_from_mapping(
                request.user_context,
                ("tenant_id", "tenant"),
            )
        if principal is None:
            principal = _identity_from_mapping(
                request.user_context,
                ("principal_id", "principal"),
            )
    claims: dict[str, str] = {}
    for kind, value in (("tenant", tenant), ("principal", principal)):
        if value is not None:
            claims[f"_moduagent_{kind}"] = value
            digest = identity_scope_digest(kind, value)
            claims[f"_moduagent_{kind}_scope_digest"] = digest
    return claims


def validate_resume_scope(
    snapshot: RunSnapshot,
    trusted_identity: Mapping[str, str],
) -> None:
    """Bind a checkpoint to the currently authenticated tenant/subject."""

    for kind in ("tenant", "principal"):
        stored = getattr(snapshot, f"{kind}_scope_digest")
        expected = trusted_identity.get(f"_moduagent_{kind}_scope_digest")
        if stored is None and expected is None:
            continue
        if stored is None:
            raise StateMigrationError(f"checkpoint {kind} scope binding is missing")
        if expected is None:
            raise StateMigrationError(f"checkpoint requires a trusted {kind} identity")
        if stored != expected:
            raise StateMigrationError(
                f"checkpoint {kind} scope does not match the request"
            )


@dataclass(frozen=True, slots=True)
class AgentIdentity:
    """Stable identity used for history, checkpoint validation and event fields."""

    name: str
    store_agent_id: str
    fingerprint: str | None
    definition_fingerprint: str | None
    agent_id: str | None
    version: str | None
    production: bool

    @classmethod
    def from_config(
        cls,
        name: str,
        spec: AgentSpec | None,
        definition: AgentDefinition | None,
        profile: RuntimeProfile | None,
    ) -> AgentIdentity:
        fingerprint = getattr(spec, "agent_fingerprint", None)
        definition_fingerprint = getattr(definition, "fingerprint", None)
        profile_kind = getattr(getattr(profile, "kind", None), "value", None)
        return cls(
            name=name,
            store_agent_id=str(getattr(spec, "name", name)),
            fingerprint=(
                fingerprint if isinstance(fingerprint, str) and fingerprint else None
            ),
            definition_fingerprint=(
                definition_fingerprint
                if isinstance(definition_fingerprint, str) and definition_fingerprint
                else None
            ),
            agent_id=getattr(definition, "agent_id", None),
            version=getattr(definition, "version", None),
            production=profile_kind == "production",
        )

    @property
    def agent_ref(self) -> dict[str, str]:
        if not isinstance(self.agent_id, str) or not isinstance(self.version, str):
            return {}
        return {"agent_id": self.agent_id, "version": self.version}

    def validate_store(
        self,
        store: ConversationStore,
        history_loader: Any,
        trusted_identity: Mapping[str, str],
    ) -> None:
        """Reject a scope mismatch before either history or checkpoint reads."""

        scoped = getattr(store, "supports_tenant_agent_scope", False) is True
        if history_loader is not None and not scoped:
            raise ConfigurationError(
                "durable Context Memory requires a tenant/Agent-scoped "
                "ConversationStore"
            )
        if not scoped:
            return

        stable_agent_id = self.store_agent_id
        if getattr(store, "agent_id", None) != stable_agent_id:
            raise ConfigurationError(
                "ConversationStore Agent scope does not match the Agent identity"
            )
        trusted_tenant = trusted_identity.get("_moduagent_tenant")
        if (
            trusted_tenant is not None
            and getattr(store, "tenant_id", None) != trusted_tenant
        ):
            raise ConfigurationError(
                "ConversationStore tenant scope does not match trusted run identity"
            )

        if history_loader is not None and (
            getattr(history_loader, "agent_id", None) != stable_agent_id
            or getattr(history_loader, "tenant_id", None)
            != getattr(store, "tenant_id", None)
        ):
            raise ConfigurationError(
                "Context Memory scope does not match ConversationStore scope"
            )

    def validate_checkpoint(self, snapshot: RunSnapshot) -> None:
        """Check configuration and definition pinning, including legacy migrations."""

        if (
            snapshot.agent_fingerprint != "legacy-unbound"
            and self.fingerprint is not None
            and snapshot.agent_fingerprint != self.fingerprint
        ):
            raise StateMigrationError(
                "checkpoint Agent fingerprint does not match configuration"
            )
        if self.definition_fingerprint is not None and snapshot.agent_ref:
            if snapshot.agent_definition_fingerprint != self.definition_fingerprint:
                raise StateMigrationError(
                    "checkpoint AgentDefinition fingerprint does not match"
                )
            if dict(snapshot.agent_ref) != self.agent_ref:
                raise StateMigrationError(
                    "checkpoint AgentRef does not match configuration"
                )
        elif self.definition_fingerprint is not None:
            # A v4 migration has no AgentRef and carries its legacy AgentSpec
            # fingerprint in both fields. A native v5 checkpoint that loses
            # only agent_ref must fail closed instead of bypassing exact
            # definition pinning. The next successful migrated checkpoint is
            # re-written with the exact v5 AgentRef/fingerprint pair.
            if snapshot.migrated_from_schema_version not in {1, 2, 3, 4}:
                raise StateMigrationError(
                    "checkpoint AgentRef is missing for a pinned definition"
                )
            if self.production:
                raise StateMigrationError(
                    "Production cannot adopt a legacy checkpoint without "
                    "an exact AgentRef"
                )
        elif snapshot.agent_ref:
            raise StateMigrationError("checkpoint requires an AgentDefinition binding")

    def attach(self, context: RunContext) -> Mapping[str, Any]:
        """Write durable identity and freeze the content-free event fields."""

        if self.fingerprint is not None:
            context.metadata["_moduagent_agent_fingerprint"] = self.fingerprint
        if self.definition_fingerprint is not None:
            context.metadata["_moduagent_agent_definition_fingerprint"] = (
                self.definition_fingerprint
            )
            context.metadata["_moduagent_agent_ref"] = self.agent_ref

        projection: Mapping[str, Any] = {}
        delegation_context = context.request.delegation_context
        if delegation_context is not None:
            candidate = delegation_context.to_dict()
            if isinstance(candidate, Mapping):
                projection = candidate
        raw_lineage = projection.get("lineage", projection.get("run_lineage", {}))
        if not isinstance(raw_lineage, Mapping):
            raw_lineage = {}
        existing = context.metadata.get("_moduagent_run_lineage")
        if not raw_lineage and isinstance(existing, Mapping):
            raw_lineage = existing
        lineage = dict(raw_lineage)
        if not lineage:
            agent_ref = self.agent_ref
            agent_id = agent_ref.get("agent_id")
            agent_version = agent_ref.get("version")
            lineage = {
                "root_run_id": context.run_id,
                "parent_run_id": None,
                "depth": 0,
                "agent_path": (
                    [f"{agent_id}@{agent_version}"]
                    if agent_id is not None and agent_version is not None
                    else []
                ),
            }
            if agent_id is not None and agent_version is not None:
                lineage.update(
                    {
                        "delegation_id": None,
                        "parent_tool_call_id": None,
                        "caller_agent_id": None,
                        "agent_id": agent_id,
                        "agent_version": agent_version,
                    }
                )
        context.metadata["_moduagent_run_lineage"] = lineage
        context.metadata.setdefault(
            "_moduagent_execution_group_id",
            projection.get("execution_group_id")
            or lineage.get("root_run_id")
            or context.run_id,
        )
        for source_key, metadata_key in (
            ("delegation_id", "_moduagent_delegation_id"),
            ("parent_tool_call_id", "_moduagent_parent_tool_call_id"),
        ):
            value = projection.get(source_key) or lineage.get(source_key)
            if value is not None:
                context.metadata[metadata_key] = value

        return MappingProxyType(self._event_fields(context, projection, lineage))

    def _event_fields(
        self,
        context: RunContext,
        projection: Mapping[str, Any],
        raw_lineage: Mapping[str, Any],
    ) -> dict[str, Any]:
        root_run_id = str(raw_lineage.get("root_run_id") or context.run_id)
        parent_run_id = raw_lineage.get("parent_run_id")
        depth = raw_lineage.get("depth", 0)
        if type(depth) is not int or depth < 0:
            depth = 0
        raw_agent_ref = context.metadata.get("_moduagent_agent_ref", {})
        agent_ref = raw_agent_ref if isinstance(raw_agent_ref, Mapping) else {}
        agent_id = agent_ref.get("agent_id", agent_ref.get("id", self.name))
        agent_version = agent_ref.get("version")
        return {
            "execution_group_id": str(
                projection.get("execution_group_id")
                or context.metadata.get("_moduagent_execution_group_id")
                or root_run_id
            ),
            "root_run_id": root_run_id,
            "parent_run_id": (None if parent_run_id is None else str(parent_run_id)),
            "delegation_id": _optional_runtime_identifier(
                projection.get("delegation_id")
                or raw_lineage.get("delegation_id")
                or context.metadata.get("_moduagent_delegation_id")
            ),
            "agent_id": _optional_runtime_identifier(agent_id),
            "agent_version": _optional_runtime_identifier(agent_version),
            "depth": depth,
        }
