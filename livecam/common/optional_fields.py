"""Fields added to a hashed record after the first windows were published.

Policies, measurements and audit inputs are hashed over their JSON dump. A new field would change the hash of
every earlier policy and bundle, so a new field is optional, `None` means "this version does not have it", and
`OmitUnset` leaves it out of the dump: an old record loads, dumps and hashes exactly as before."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, SerializerFunctionWrapHandler, model_serializer


class OmitUnset(BaseModel):
    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return {k: v for k, v in data.items() if v is not None or k not in self.OMIT_IF_NONE}
