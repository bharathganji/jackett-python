import inspect
import weakref
from typing import Any

_SignatureInfo = tuple[frozenset[str], bool]
_signature_cache: weakref.WeakKeyDictionary[Any, _SignatureInfo] = weakref.WeakKeyDictionary()


def _inspect_signature_info(check_target: Any) -> _SignatureInfo | None:
    try:
        cached = _signature_cache.get(check_target)
        if cached is not None:
            return cached
    except TypeError:
        cached = None

    try:
        sig = inspect.signature(check_target)
    except (TypeError, ValueError):
        return None

    param_names = frozenset(sig.parameters)
    has_var_keyword = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
    info: _SignatureInfo = (param_names, has_var_keyword)
    try:
        _signature_cache[check_target] = info
    except TypeError:
        pass
    return info


def _accepts_kwarg(target: Any, name: str) -> bool:
    """Return True if target (or a mock's callable side_effect) accepts the named keyword argument."""
    func = getattr(target, "side_effect", None)
    check_target = func if callable(func) else target
    info = _inspect_signature_info(check_target)
    if info is None:
        return True
    param_names, has_var_keyword = info
    return name in param_names or has_var_keyword
