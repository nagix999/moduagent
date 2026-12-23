"""One private Pydantic schema per codec, independent of run and request data."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel


class ModelSchemaCache:
    """Never share mutable JSON trees with a model client or a caller."""

    def __init__(self) -> None:
        self._entry: tuple[type, object, dict[str, Any]] | None = None

    def get(self, model: type[BaseModel]) -> dict[str, Any]:
        method = model.model_json_schema
        # Custom adapters and dynamic schema generators keep their call semantics.
        if (
            getattr(method, "__func__", None)
            is not BaseModel.model_json_schema.__func__
            or not getattr(model, "__pydantic_complete__", False)
            or callable(model.model_config.get("json_schema_extra"))
            or getattr(model.__get_pydantic_json_schema__, "__func__", None)
            is not BaseModel.__get_pydantic_json_schema__.__func__
        ):
            return method()
        # A model_rebuild(force=True) replaces the core schema. Keep the old
        # identity alive until replacement so object IDs cannot be recycled.
        core = model.__pydantic_core_schema__
        entry = self._entry
        if entry is None or entry[0] is not model or entry[1] is not core:
            entry = model, core, method()
            self._entry = entry
        return deepcopy(entry[2])
