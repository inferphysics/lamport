"""The Lamport HAL: how a hardware backend that isn't driven through vLLM/SGLang connects
(``docs/hal.md``). :mod:`.api` is the interface, :mod:`.sim` the reference backend and
:mod:`.conformance` the suite a vendor passes to claim a level."""

from lamport.hal.api import Backend, Code, DeviceId, HalError

__all__ = ["Backend", "Code", "DeviceId", "HalError"]
