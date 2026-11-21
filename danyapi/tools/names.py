from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from difflib import get_close_matches
from functools import lru_cache
from typing import Any

from .common import _ARGS_ALIASES, ToolCall, _tool_function, dumps_arguments
from .jsonfix import _coerce_bool_literal, _coerce_scalar, _loads_lenient

_FUZZY_NAME_CUTOFF = 0.8
_FUZZY_PARAM_CUTOFF = 0.85


def _length_reachable(needle: str, candidate: str, cutoff: float) -> bool:
    short = len(needle)
    long = len(candidate)
    if short > long:
        short, long = long, short
    if not short:
        return long == 0
    return (2.0 * short) / (short + long) >= cutoff


@lru_cache(maxsize=8192)
def _casefold(text: str) -> str:
    return text.casefold()


@lru_cache(maxsize=8192)
def _name_key(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", _casefold(name))


def _folded_keys(keys: tuple[Any, ...]) -> dict[str, str]:
    return _folded_names(keys)


@lru_cache(maxsize=256)
def _folded_names(keys: tuple[Any, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            continue
        folded = _casefold(key)
        if folded in ambiguous:
            continue
        if folded in out:
            out.pop(folded, None)
            ambiguous.add(folded)
            continue
        out[folded] = key
    return out


@lru_cache(maxsize=256)
def _compact_names(keys: tuple[Any, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            continue
        compact = _name_key(key)
        if not compact or compact in ambiguous:
            continue
        if compact in out:
            out.pop(compact, None)
            ambiguous.add(compact)
            continue
        out[compact] = key
    return out


def _schema_for_name(tool_schemas: dict[str, dict[str, Any]] | None, name: str) -> dict[str, Any] | None:
    if not tool_schemas or not name:
        return None
    if not isinstance(tool_schemas, dict):
        return None
    if name in tool_schemas:
        spec = tool_schemas[name]
        return spec if isinstance(spec, dict) else None
    keys, seed = _schema_scope(tool_schemas)
    key = _folded_keys(keys).get(_casefold(name))
    if key is not None:
        spec = tool_schemas[key]
        return spec if isinstance(spec, dict) else None
    resolved = _resolve_alias(name, seed)
    if resolved is not None and resolved in tool_schemas:
        spec = tool_schemas[resolved]
        return spec if isinstance(spec, dict) else None
    return None


@lru_cache(maxsize=256)
def _alias_rows(seed: tuple[tuple[str, tuple[Any, ...]], ...]) -> tuple[tuple[str, str, str], ...]:
    rows: list[tuple[str, str, str]] = []
    for known, aliases in seed:
        if not isinstance(known, str) or not known:
            continue
        for alias in aliases:
            if not isinstance(alias, str) or not alias:
                continue
            rows.append((_name_key(alias), _casefold(alias), known))
    return tuple(rows)


def _scope_signature(tool_schemas: dict[Any, Any]) -> tuple[tuple[Any, ...], tuple[tuple[str, tuple[Any, ...]], ...]]:
    keys = tuple(tool_schemas)
    seed: list[tuple[str, tuple[Any, ...]]] = []
    empty: tuple[Any, ...] = ()
    for known, spec in tool_schemas.items():
        aliases = spec.get("_aliases") if isinstance(spec, dict) else None
        if isinstance(aliases, (list, tuple)):
            entries = tuple(alias for alias in aliases if isinstance(alias, str) and alias)
            seed.append((known, entries) if entries else (known, empty))
        else:
            seed.append((known, empty))
    return keys, tuple(seed)


_scope_cache: list[tuple[tuple[Any, ...], tuple[tuple[str, tuple[Any, ...]], ...]]] = []
_scope_state: list[tuple[str, ...]] = []
_scope_cache_lock = threading.Lock()


def _schema_scope(tool_schemas: dict[str, dict[str, Any]]) -> tuple[tuple[Any, ...], tuple[tuple[str, tuple[Any, ...]], ...]]:
    scope = getattr(tool_schemas, "scope", None)
    if scope is not None:
        return scope
    keys = tuple(tool_schemas)
    signature = _scope_signature(tool_schemas)
    with _scope_cache_lock:
        stored = _scope_cache[0] if _scope_cache else None
        cached_keys = _scope_state[0] if _scope_state else None
        if stored is not None and cached_keys == keys and stored == signature:
            return stored
    with _scope_cache_lock:
        if _scope_cache:
            _scope_cache[0] = signature
        else:
            _scope_cache.append(signature)
        if _scope_state:
            _scope_state[0] = keys
        else:
            _scope_state.append(keys)
    return signature


@lru_cache(maxsize=256)
def _schema_name_keys(keys: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_name_key(key) for key in keys if isinstance(key, str))


def _resolve_alias(name: str, seed: tuple[tuple[str, tuple[Any, ...]], ...] | dict[str, dict[str, Any]] | None) -> str | None:
    if seed is None:
        return None
    if isinstance(seed, dict):
        if not seed:
            return None
        seed = _schema_scope(seed)[1]
    folded = _casefold(name)
    key = _name_key(name)
    if not key:
        return None
    for alias_key, alias_folded, known in _alias_rows(seed):
        if alias_key == key or alias_folded == folded:
            return known
    return None


@lru_cache(maxsize=2048)
def _fuzzy_tool_name(key: str, keys: tuple[str, ...]) -> str | None:
    if len(key) < 4:
        return None
    compacted = _schema_name_keys(keys)
    candidates = [candidate for candidate in compacted if _length_reachable(key, candidate, _FUZZY_NAME_CUTOFF)]
    if not candidates:
        return None
    matches = get_close_matches(key, candidates, n=2, cutoff=_FUZZY_NAME_CUTOFF)
    if len(matches) != 1:
        return None
    hit = matches[0]
    return next((known for known in keys if isinstance(known, str) and _name_key(known) == hit), None)


def _fuzzy_known_name(name: str, tool_schemas: dict[str, dict[str, Any]]) -> str | None:
    key = _name_key(name)
    keys, _seed = _schema_scope(tool_schemas)
    if not keys:
        return None
    return _fuzzy_tool_name(key, keys)


def _call_name_variants(name: str) -> tuple[str, ...]:
    variants = [name]
    stripped = name.strip().strip("`'\"")
    if stripped and stripped != name:
        variants.append(stripped)
    for separator in ("::", "__", ".", "/", "\\", ":"):
        if separator not in stripped:
            continue
        tail = stripped.rsplit(separator, 1)[-1].strip()
        if tail and tail not in variants:
            variants.append(tail)
    return tuple(variants)


def _normalize_call_name(name: str, tool_schemas: dict[str, dict[str, Any]] | None) -> str:
    if not isinstance(tool_schemas, dict) or not tool_schemas or name in tool_schemas:
        return name
    keys, seed = _schema_scope(tool_schemas)
    folded = _folded_names(keys)
    compact = _compact_names(keys)
    variants = _call_name_variants(name)
    for variant in variants:
        hit = folded.get(_casefold(variant))
        if hit is not None:
            return hit
        hit = compact.get(_name_key(variant))
        if hit is not None:
            return hit
        hit = _resolve_alias(variant, seed)
        if hit is not None:
            return hit
    for variant in variants:
        hit = _fuzzy_known_name(variant, tool_schemas)
        if hit is not None:
            return hit
    return name


_tool_schema_map_cache: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
_tool_schema_map_cache_lock = threading.Lock()
_TOOL_SCHEMA_MAP_CACHE_MAX = 256
_SIG_DEPTH_MAX = 24


class _ToolSchemaMap(dict):
    __slots__ = ("_frozen", "bounds", "closed", "defaults", "enums", "nullable", "open", "param_aliases", "required", "scope")

    closed: frozenset[str]
    nullable: dict[str, frozenset[str]]
    required: dict[str, tuple[str, ...]]
    enums: dict[str, dict[str, list[Any]]]
    defaults: dict[str, dict[str, Any]]
    bounds: dict[str, dict[str, dict[str, Any]]]
    param_aliases: dict[str, dict[str, list[str]]]
    open: dict[str, bool]
    scope: tuple[tuple[Any, ...], tuple[tuple[str, tuple[Any, ...]], ...]]

    def __init__(self) -> None:
        super().__init__()
        self._frozen = False

    def freeze(self) -> None:
        self._frozen = True

    def _read_only(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("tool schema map is read-only")

    def __setitem__(self, key: str, value: Any) -> None:
        if self._frozen:
            self._read_only()
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        if self._frozen:
            self._read_only()
        super().__delitem__(key)

    def clear(self) -> None:
        if self._frozen:
            self._read_only()
        super().clear()

    def pop(self, *_args: Any, **_kwargs: Any) -> Any:
        if self._frozen:
            self._read_only()
        return super().pop(*_args, **_kwargs)

    def popitem(self) -> Any:
        if self._frozen:
            self._read_only()
        return super().popitem()

    def setdefault(self, *_args: Any, **_kwargs: Any) -> Any:
        if self._frozen:
            self._read_only()
        return super().setdefault(*_args, **_kwargs)

    def update(self, *_args: Any, **_kwargs: Any) -> None:
        if self._frozen:
            self._read_only()
        super().update(*_args, **_kwargs)


def _additional_allowed(value: Any) -> bool:
    return value is True or isinstance(value, dict)


def _prop_nullable(spec: Any) -> bool:
    if not isinstance(spec, dict):
        return False
    typ = spec.get("type")
    if typ == "null":
        return True
    if isinstance(typ, list) and "null" in typ:
        return True
    for key in ("anyOf", "oneOf"):
        options = spec.get(key)
        if not isinstance(options, list):
            continue
        for option in options:
            if isinstance(option, dict):
                option_type = option.get("type")
                if option_type == "null" or (isinstance(option_type, list) and "null" in option_type):
                    return True
    return False


def _schema_shape(fn: dict) -> tuple[bool, bool]:
    params = _schema_params(fn)
    if params is None and "parameters" not in fn:
        return True, False
    if not isinstance(params, dict):
        return False, True
    properties = params.get("properties")
    if not isinstance(properties, dict):
        return False, True
    opened = _additional_allowed(params.get("additionalProperties"))
    if not opened:
        for prop, spec in properties.items():
            if isinstance(prop, str) and not isinstance(spec, dict):
                opened = True
                break
    return True, opened


def _tools_signature(tools: list[Any]) -> tuple[Any, ...]:
    return tuple(_tool_signature(tool) for tool in tools)


def _tool_signature(tool: Any) -> Any:
    if not isinstance(tool, dict):
        return type(tool).__name__
    fn = _tool_function(tool)
    if not isinstance(fn, dict):
        return type(tool).__name__
    return (
        _value_signature(fn.get("name")),
        _value_signature(fn.get("parameters")),
        _value_signature(fn.get("aliases")),
    )


_SIG_STRING_MAX = 64


def _value_signature(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        if len(value) <= _SIG_STRING_MAX:
            return value
        return (len(value), hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest())
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if depth >= _SIG_DEPTH_MAX:
        return _deep_signature(value)
    if isinstance(value, dict):
        items = ((key, _value_signature(item, depth + 1)) for key, item in value.items())
        return tuple(sorted(items, key=lambda item: repr(item[0])))
    if isinstance(value, (list, tuple)):
        return tuple(_value_signature(item, depth + 1) for item in value)
    return (type(value).__name__, repr(value))


def _deep_signature(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        try:
            text = json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, default=repr)
        except (TypeError, ValueError, RecursionError):
            return (type(value).__name__, len(value))
        return (type(value).__name__, len(value), len(text), hash(text))
    try:
        return (type(value).__name__, repr(value))
    except RecursionError:
        return type(value).__name__


def _resolved_prop_type(spec: Any, depth: int = 0) -> Any:
    if not isinstance(spec, dict) or depth >= _SIG_DEPTH_MAX:
        return None
    typ = spec.get("type")
    if isinstance(typ, list):
        for candidate in typ:
            if candidate != "null":
                return candidate
        return typ[0] if typ else typ
    if typ is None:
        for key in ("anyOf", "oneOf"):
            options = spec.get(key)
            if not isinstance(options, list):
                continue
            for option in options:
                resolved = _resolved_prop_type(option, depth + 1)
                if resolved and resolved != "null":
                    return resolved
    return typ


def _schema_params(fn: dict) -> Any:
    params = fn.get("parameters")
    if isinstance(params, str):
        try:
            return json.loads(params)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return None
    return params


def tool_schema_map(tools: list[Any] | None) -> dict[str, dict[str, Any]]:
    if not tools or not isinstance(tools, list):
        return {}
    key = _tools_signature(tools)
    cached = _tool_schema_map_cache.get(key)
    if cached is not None:
        return cached
    result: _ToolSchemaMap = _ToolSchemaMap()
    details = tool_schema_detail(tools)
    closed: set[str] = set()
    nullable: dict[str, frozenset[str]] = {}
    required: dict[str, tuple[str, ...]] = {}
    enums: dict[str, dict[str, list[Any]]] = {}
    defaults: dict[str, dict[str, Any]] = {}
    bounds: dict[str, dict[str, dict[str, Any]]] = {}
    param_aliases: dict[str, dict[str, list[str]]] = {}
    opened_map: dict[str, bool] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = _tool_function(tool)
        if not fn or not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        detail = details.get(name)
        if detail is None:
            continue
        prop_types: dict[str, Any] = {}
        params = _schema_params(fn)
        properties = params.get("properties") if isinstance(params, dict) else None
        if isinstance(properties, dict):
            for prop, spec in properties.items():
                if not isinstance(prop, str) or not isinstance(spec, dict):
                    continue
                prop_types[prop] = detail["types"].get(prop, _resolved_prop_type(spec))
        if detail["name_aliases"]:
            prop_types["_aliases"] = list(detail["name_aliases"])
        enumerable, opened = _schema_shape(fn)
        if enumerable and not opened:
            closed.add(name)
        opened_map[name] = opened
        if detail["nullable"]:
            nullable[name] = frozenset(detail["nullable"])
        if detail["required"]:
            required[name] = tuple(detail["required"])
        if detail["enums"]:
            enums[name] = detail["enums"]
        if detail["defaults"]:
            defaults[name] = detail["defaults"]
        if detail["bounds"]:
            bounds[name] = detail["bounds"]
        if detail["param_aliases"]:
            param_aliases[name] = detail["param_aliases"]
        result[name] = prop_types
    result.closed = frozenset(closed)
    result.nullable = nullable
    result.required = required
    result.enums = enums
    result.defaults = defaults
    result.bounds = bounds
    result.param_aliases = param_aliases
    result.open = opened_map
    result.scope = (
        tuple(result),
        tuple((name, tuple(spec["_aliases"])) if isinstance(spec.get("_aliases"), (list, tuple)) else (name, ()) for name, spec in result.items()),
    )
    result.freeze()
    with _tool_schema_map_cache_lock:
        cached = _tool_schema_map_cache.get(key)
        if cached is not None:
            return cached
        while len(_tool_schema_map_cache) >= _TOOL_SCHEMA_MAP_CACHE_MAX:
            _tool_schema_map_cache.pop(next(iter(_tool_schema_map_cache)), None)
        _tool_schema_map_cache[key] = result
    return result


_FIX_MODES = frozenset({"report", "safe", "full", "auto"})
_FIX_FUZZY_PARAM_MIN = 4
_FIX_FUZZY_PARAM_CUTOFF = 0.85
_FIX_FUZZY_ENUM_MIN = 2
_FIX_FUZZY_ENUM_CUTOFF = 0.85


def tool_schema_detail(tools: list[Any] | None) -> dict[str, dict[str, Any]]:
    if not tools or not isinstance(tools, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = _tool_function(tool)
        if not fn or not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        params = _schema_params(fn)
        types: dict[str, Any] = {}
        enums: dict[str, list[Any]] = {}
        defaults: dict[str, Any] = {}
        bounds: dict[str, dict[str, Any]] = {}
        param_aliases: dict[str, list[str]] = {}
        param_names: list[str] = []
        required: list[str] = []
        nullable: list[str] = []
        if isinstance(params, dict):
            req = params.get("required")
            if isinstance(req, list):
                required = [str(item) for item in req if isinstance(item, str) and item]
            properties = params.get("properties")
            if isinstance(properties, dict):
                for prop, spec in properties.items():
                    if not isinstance(prop, str) or not isinstance(spec, dict):
                        continue
                    param_names.append(prop)
                    typ = _resolved_prop_type(spec)
                    if typ:
                        types[prop] = typ
                    if _prop_nullable(spec):
                        nullable.append(prop)
                    enum_values = spec.get("enum")
                    if isinstance(enum_values, list) and enum_values:
                        enums[prop] = list(enum_values)
                    if "default" in spec:
                        defaults[prop] = spec["default"]
                    entry: dict[str, Any] = {}
                    low = spec.get("minimum")
                    high = spec.get("maximum")
                    if isinstance(low, (int, float)) and not isinstance(low, bool):
                        entry["minimum"] = low
                    if isinstance(high, (int, float)) and not isinstance(high, bool):
                        entry["maximum"] = high
                    if entry:
                        bounds[prop] = entry
                    aliases = spec.get("aliases")
                    if isinstance(aliases, (list, tuple)):
                        cleaned = [a for a in aliases if isinstance(a, str) and a.strip()]
                        if cleaned:
                            param_aliases[prop] = cleaned
        name_aliases: list[str] = []
        raw_aliases = fn.get("aliases")
        if isinstance(raw_aliases, (list, tuple)):
            name_aliases = [a for a in raw_aliases if isinstance(a, str) and a.strip()]
        _enumerable, opened = _schema_shape(fn)
        result[name] = {
            "types": types,
            "required": required,
            "enums": enums,
            "defaults": defaults,
            "bounds": bounds,
            "param_aliases": param_aliases,
            "params": param_names,
            "name_aliases": name_aliases,
            "nullable": nullable,
            "open": opened,
        }
    return result


@lru_cache(maxsize=2048)
def _fuzzy_arg_key(compact: str, known_props: tuple[str, ...]) -> str | None:
    compact_map = _compact_names(known_props)
    candidates = [key for key in compact_map if _length_reachable(compact, key, _FIX_FUZZY_PARAM_CUTOFF)]
    if not candidates:
        return None
    matches = get_close_matches(compact, candidates, n=2, cutoff=_FIX_FUZZY_PARAM_CUTOFF)
    if len(matches) == 1:
        return compact_map[matches[0]]
    return None


def _resolve_arg_key(
    key: str,
    known_props: tuple[str, ...],
    param_aliases: dict[str, Any],
) -> tuple[str | None, str]:
    if key in known_props:
        return key, "exact"
    if not known_props:
        return None, "unknown"
    hit = _folded_names(known_props).get(_casefold(key))
    if hit is not None:
        return hit, "casefold"
    hit = _compact_names(known_props).get(_name_key(key))
    if hit is not None:
        return hit, "compact"
    folded = _casefold(key)
    compact = _name_key(key)
    for prop, aliases in param_aliases.items():
        for alias in aliases:
            if _casefold(alias) == folded or _name_key(alias) == compact:
                return prop, "alias"
    for variant in _call_name_variants(key):
        if variant == key:
            continue
        hit = _folded_names(known_props).get(_casefold(variant))
        if hit is not None:
            return hit, "casefold"
        hit = _compact_names(known_props).get(_name_key(variant))
        if hit is not None:
            return hit, "compact"
        variant_folded = _casefold(variant)
        variant_compact = _name_key(variant)
        for prop, aliases in param_aliases.items():
            for alias in aliases:
                if _casefold(alias) == variant_folded or _name_key(alias) == variant_compact:
                    return prop, "alias"
    if len(compact) >= _FIX_FUZZY_PARAM_MIN:
        hit = _fuzzy_arg_key(compact, known_props)
        if hit is not None:
            return hit, "fuzzy"
    return None, "unknown"


def _match_enum(value: Any, enum_values: list[Any]) -> tuple[Any, str] | None:
    try:
        if value in enum_values:
            return value, "exact"
    except TypeError:
        pass
    if isinstance(value, str):
        folded = _casefold(value)
        for item in enum_values:
            if isinstance(item, str) and _casefold(item) == folded:
                return item, "casefold"
        str_values = [item for item in enum_values if isinstance(item, str)]
        if str_values and len(value) >= _FIX_FUZZY_ENUM_MIN:
            matches = get_close_matches(value, str_values, n=2, cutoff=_FIX_FUZZY_ENUM_CUTOFF)
            if len(matches) == 1:
                return matches[0], "fuzzy"
    return None


def _coerce_by_type(value: Any, json_type: Any) -> tuple[Any, bool]:
    if json_type is None:
        return value, False
    if json_type == "string":
        if isinstance(value, str):
            return value, False
        if isinstance(value, (dict, list)):
            return dumps_arguments(value), True
        if value is None:
            return "", True
        return dumps_arguments(value), True
    if json_type in ("integer", "number"):
        if isinstance(value, bool):
            return value, False
        if isinstance(value, (int, float)):
            if json_type == "integer" and isinstance(value, float) and value.is_integer():
                return int(value), True
            return value, False
        if isinstance(value, str):
            coerced = _coerce_scalar(value, json_type)
            if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
                if json_type == "integer" and isinstance(coerced, float) and coerced.is_integer():
                    return int(coerced), True
                return coerced, True
        return value, False
    if json_type == "boolean":
        if isinstance(value, bool):
            return value, False
        if isinstance(value, str):
            coerced = _coerce_bool_literal(value)
            if coerced is not None:
                return coerced, True
        return value, False
    if json_type == "null":
        if value is None:
            return value, False
        if isinstance(value, str) and value.strip().lower() in ("null", "none", "~"):
            return None, True
        return value, False
    if json_type in ("object", "array"):
        if not isinstance(value, str):
            return value, False
        stripped = value.strip()
        if not stripped.startswith(("{", "[")):
            return value, False
        try:
            parsed = _loads_lenient(stripped)
        except (ValueError, TypeError, RecursionError):
            return value, False
        if json_type == "object" and isinstance(parsed, dict):
            return parsed, True
        if json_type == "array" and isinstance(parsed, list):
            return parsed, True
        return value, False
    return value, False


def _known_param_names(
    spec: dict[str, Any],
    types: dict[str, Any],
    enums: dict[str, Any],
    defaults: dict[str, Any],
    bounds: dict[str, Any],
    param_aliases: dict[str, Any],
) -> tuple[str, ...]:
    names: list[str] = []
    raw_params = spec.get("params")
    if isinstance(raw_params, (list, tuple)):
        names.extend(name for name in raw_params if isinstance(name, str))
    for source in (types, enums, defaults, bounds, param_aliases):
        for name in source:
            if isinstance(name, str) and name not in names:
                names.append(name)
    return tuple(names)


def _canonical_schema_name(name: str, tool_schemas: dict[str, dict[str, Any]]) -> str:
    if name in tool_schemas:
        return name
    return _normalize_call_name(name, tool_schemas)


def _schema_closed(
    tool_schemas: dict[str, dict[str, Any]],
    name: str,
    spec: dict[str, Any],
    details_spec: dict[str, Any] | None,
) -> bool:
    if isinstance(details_spec, dict):
        opened = details_spec.get("open")
        if isinstance(opened, bool):
            return not opened
    closed = getattr(tool_schemas, "closed", None)
    if isinstance(closed, (set, frozenset)):
        return _canonical_schema_name(name, tool_schemas) in closed
    if spec:
        keys = [key for key in spec if key != "_aliases"]
        if keys and all(isinstance(spec[key], str) or spec[key] is None for key in keys):
            return True
    return False


def _nullable_names(
    tool_schemas: dict[str, dict[str, Any]],
    name: str,
    details_spec: dict[str, Any] | None,
) -> frozenset[str]:
    if isinstance(details_spec, dict):
        raw = details_spec.get("nullable")
        if isinstance(raw, (list, tuple, set, frozenset)):
            return frozenset(item for item in raw if isinstance(item, str))
    nullable = getattr(tool_schemas, "nullable", None)
    if isinstance(nullable, dict):
        return nullable.get(_canonical_schema_name(name, tool_schemas), frozenset())
    return frozenset()


def _unwrap_argument_wrappers(
    parsed: dict[str, Any],
    known_props: tuple[str, ...],
    param_aliases: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    if not parsed or not known_props:
        return parsed, []
    unwrapped: list[str] = []
    for key in list(parsed):
        value = parsed[key]
        if key in known_props:
            continue
        if isinstance(value, str):
            if key not in _ARGS_ALIASES:
                continue
            text = value.strip()
            if not text.startswith("{"):
                continue
            try:
                nested = _loads_lenient(text)
            except (ValueError, TypeError, RecursionError):
                continue
            if not isinstance(nested, dict):
                continue
        elif isinstance(value, dict):
            nested = value
        else:
            continue
        if not nested:
            continue
        if not any(_resolve_arg_key(item, known_props, param_aliases)[0] is not None for item in nested):
            continue
        for nested_key, nested_value in nested.items():
            parsed.setdefault(nested_key, nested_value)
        del parsed[key]
        unwrapped.append(key)
    return parsed, unwrapped


_MALFORMED_PARAM_CHARS = frozenset("\"'<>=")


def _malformed_param_key(key: str) -> bool:
    if not key:
        return False
    if any(char in key for char in _MALFORMED_PARAM_CHARS):
        return True
    low = key.strip().lower()
    return low.startswith(("invoke ", "invoke=", "parameter ", "parameter="))


def fix_tool_calls(
    calls: list[ToolCall],
    tool_schemas: dict[str, dict[str, Any]] | None,
    tool_details: dict[str, dict[str, Any]] | None = None,
    mode: str = "report",
    report: dict[str, Any] | None = None,
) -> list[ToolCall]:
    if not calls:
        return calls
    if mode not in _FIX_MODES:
        mode = "report"
    schemas = tool_schemas if isinstance(tool_schemas, dict) else {}
    details = tool_details if isinstance(tool_details, dict) else {}
    fixes: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    result: list[ToolCall] = []
    apply_fixes = mode in ("safe", "full", "auto")
    drop_unknown = mode in ("full", "auto")
    for call in calls:
        details_spec = details.get(call.name)
        if isinstance(details_spec, dict):
            schema_known = True
            if any(key in details_spec for key in ("types", "required", "enums", "defaults", "bounds", "param_aliases", "name_aliases", "nullable", "open")):
                spec: dict[str, Any] = details_spec
            else:
                spec = {"types": details_spec}
        else:
            resolved = _schema_for_name(schemas, call.name) if schemas else None
            if resolved is None and (schemas or details):
                warnings.append({"call_id": call.id, "kind": "unknown_tool", "name": call.name})
                result.append(call)
                continue
            spec = {"types": {key: value for key, value in (resolved or {}).items() if key != "_aliases"}}
            canonical = _canonical_schema_name(call.name, schemas) if schemas else call.name
            for attr in ("required", "enums", "defaults", "bounds", "param_aliases"):
                data = getattr(schemas, attr, None)
                if isinstance(data, dict) and canonical in data:
                    value = data[canonical]
                    spec[attr] = list(value) if attr == "required" else value
            open_map = getattr(schemas, "open", None)
            if isinstance(open_map, dict) and canonical in open_map:
                spec["open"] = open_map[canonical]
            schema_known = resolved is not None
        drop_call = drop_unknown and schema_known and (mode == "full" or _schema_closed(schemas, call.name, spec, details_spec))
        nullable_props = _nullable_names(schemas, call.name, details_spec) if mode == "auto" else frozenset()
        raw_types = spec.get("types")
        types: dict[str, Any] = raw_types if isinstance(raw_types, dict) else {}
        raw_enums = spec.get("enums")
        enums: dict[str, Any] = raw_enums if isinstance(raw_enums, dict) else {}
        raw_defaults = spec.get("defaults")
        defaults: dict[str, Any] = raw_defaults if isinstance(raw_defaults, dict) else {}
        raw_bounds = spec.get("bounds")
        bounds: dict[str, Any] = raw_bounds if isinstance(raw_bounds, dict) else {}
        raw_param_aliases = spec.get("param_aliases")
        param_aliases: dict[str, Any] = raw_param_aliases if isinstance(raw_param_aliases, dict) else {}
        raw_required = spec.get("required")
        required: list[str] = [name for name in raw_required if isinstance(name, str)] if isinstance(raw_required, list) else []
        try:
            parsed = _loads_lenient(call.arguments) if call.arguments and call.arguments.strip() else {}
        except ValueError:
            result.append(call)
            continue
        if not isinstance(parsed, dict):
            result.append(call)
            continue
        known_props = _known_param_names(spec, types, enums, defaults, bounds, param_aliases)
        parsed, unwrapped = _unwrap_argument_wrappers(parsed, known_props, param_aliases)
        for key in unwrapped:
            fixes.append({"call_id": call.id, "kind": "unwrap", "param": key})
        rebuilt: dict[str, Any] = {}
        unknowns: list[str] = []
        for key, value in parsed.items():
            resolved_key, how = _resolve_arg_key(key, known_props, param_aliases)
            if resolved_key is None:
                if apply_fixes and _malformed_param_key(key):
                    fixes.append({"call_id": call.id, "kind": "drop_malformed", "param": key})
                    warnings.append({"call_id": call.id, "kind": "malformed_param", "param": key})
                    continue
                unknowns.append(key)
                rebuilt[key] = value
                continue
            if resolved_key in rebuilt:
                fixes.append({"call_id": call.id, "kind": "drop_duplicate", "param": resolved_key, "from": key})
                warnings.append({"call_id": call.id, "kind": "duplicate_param", "param": resolved_key, "dropped": key})
                continue
            if resolved_key != key:
                fixes.append({"call_id": call.id, "kind": "rename", "from": key, "to": resolved_key, "confidence": how})
            rebuilt[resolved_key] = value
        applied_defaults: list[str] = []
        for key, default_value in defaults.items():
            if key not in rebuilt:
                rebuilt[key] = default_value
                applied_defaults.append(key)
        default_keys = set(applied_defaults)
        coerced: dict[str, Any] = {}
        for key, value in rebuilt.items():
            is_default = key in default_keys
            if mode == "auto" and not is_default and value is None and key not in required:
                type_name = types.get(key)
                if type_name not in (None, "null") and key not in nullable_props:
                    fixes.append({"call_id": call.id, "kind": "drop_null", "param": key})
                    continue
            if value is None and key in nullable_props:
                new_value, changed = None, False
            elif is_default and value is None:
                new_value, changed = value, False
            else:
                new_value, changed = _coerce_by_type(value, types.get(key))
            if changed:
                fixes.append({"call_id": call.id, "kind": "coerce", "param": key, "from": value, "to": new_value})
            enum_values = enums.get(key)
            if isinstance(enum_values, list) and enum_values:
                match = _match_enum(new_value, enum_values)
                if match is not None:
                    if match[0] != new_value:
                        fixes.append({"call_id": call.id, "kind": "enum", "param": key, "from": new_value, "to": match[0]})
                        new_value = match[0]
                elif not is_default:
                    warnings.append({"call_id": call.id, "kind": "enum_mismatch", "param": key, "value": new_value})
            bound = bounds.get(key)
            if isinstance(bound, dict) and isinstance(new_value, (int, float)) and not isinstance(new_value, bool):
                low = bound.get("minimum")
                high = bound.get("maximum")
                if mode == "auto" and not is_default:
                    if isinstance(low, (int, float)) and new_value < low:
                        fixes.append({"call_id": call.id, "kind": "clamp", "param": key, "from": new_value, "to": low})
                        new_value = low
                    elif isinstance(high, (int, float)) and new_value > high:
                        fixes.append({"call_id": call.id, "kind": "clamp", "param": key, "from": new_value, "to": high})
                        new_value = high
                else:
                    if isinstance(low, (int, float)) and new_value < low and not is_default:
                        warnings.append({"call_id": call.id, "kind": "out_of_range", "param": key, "value": new_value, "minimum": low})
                    if isinstance(high, (int, float)) and new_value > high and not is_default:
                        warnings.append({"call_id": call.id, "kind": "out_of_range", "param": key, "value": new_value, "maximum": high})
            if mode == "auto" and not is_default:
                type_name = types.get(key)
                if new_value == "" and key not in required and type_name in ("integer", "number", "boolean", "object", "array"):
                    fixes.append({"call_id": call.id, "kind": "drop_empty", "param": key})
                    continue
            coerced[key] = new_value
        for key in applied_defaults:
            fixes.append({"call_id": call.id, "kind": "default", "param": key, "to": coerced[key]})
        for name in required:
            if name not in coerced:
                warnings.append({"call_id": call.id, "kind": "missing_required", "param": name})
        for key in unknowns:
            warnings.append({"call_id": call.id, "kind": "unknown_param", "param": key})
        if apply_fixes:
            if drop_call:
                for key in unknowns:
                    coerced.pop(key, None)
            new_arguments = dumps_arguments(coerced)
        else:
            new_arguments = call.arguments
        result.append(ToolCall(call.id, call.name, new_arguments))
    if report is not None:
        existing_fixes = report.get("fixes")
        if isinstance(existing_fixes, list):
            existing_fixes.extend(fixes)
        else:
            report["fixes"] = fixes
        existing_warnings = report.get("warnings")
        if isinstance(existing_warnings, list):
            existing_warnings.extend(warnings)
        else:
            report["warnings"] = warnings
    return result
