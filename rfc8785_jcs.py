"""Zero-dependency RFC 8785 JSON Canonicalization Scheme (JCS) implementation.

Strictly implements RFC 8785 (https://www.rfc-editor.org/rfc/rfc8785):
  - Section 3.2.1: Whitespace removal (no INSIGNIFICANT whitespace).
  - Section 3.2.2.2: String serialization (minimal JSON escapes, lowercase \\u00xx for
    other control chars < 0x20, raw UTF-8 for all >= 0x20 including '/', rejecting
    lone UTF-16 surrogates).
  - Section 3.2.2.3: IEEE-754 double serialization following ECMAScript Number::toString()
    (so 1.0 and 1 both serialize as "1", -0.0 serializes as "0", exact shortest round-trip
    representation matching V8 / Node.js / Go / RFC 8785 Appendix B).
  - Section 3.2.3: Object property sorting strictly by UTF-16 code units (`utf-16-be`),
    matching RFC 8785 Section 3.2.3 even across BMP (>0xDFFF) vs supplementary planes.

License: MIT (ALSI Labs LLC).
"""

from __future__ import annotations

import math
from typing import Any

_SIMPLE_ESCAPES = {
    "\b": r"\b",
    "\t": r"\t",
    "\n": r"\n",
    "\f": r"\f",
    "\r": r"\r",
    '"': r"\"",
    "\\": r"\\",
}


def _format_es6_number(value: int | float) -> str:
    """Serialize a JSON number strictly per RFC 8785 Section 3.2.2.3 (ECMAScript Number::toString)."""
    if isinstance(value, bool):
        raise TypeError("Boolean is not a JSON number.")

    if isinstance(value, int):
        # Preserve exact integer check for IEEE-754 binary64 compliance
        try:
            f = float(value)
        except OverflowError as exc:
            raise ValueError(f"Integer out of IEEE-754 double range for RFC 8785 JCS: {value}") from exc
        if not math.isfinite(f):
            raise ValueError(f"Non-finite number not allowed in RFC 8785 JCS: {value}")
        if abs(value) <= (1 << 53):
            # Exact IEEE-754 integer in safe range [-2^53, 2^53]
            return str(value)
        # Larger integers follow IEEE-754 double serialization per RFC 8785 §3.2.2.3
    else:
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"NaN/Infinity not allowed in RFC 8785 JCS: {value!r}")

    if f == 0.0:
        # RFC 8785 §3.2.2.3: both +0.0 and -0.0 serialize as "0"
        return "0"

    sign = ""
    if f < 0.0:
        sign = "-"
        f = -f

    # CPython's repr(float) uses David Gay's dtoa shortest round-trip IEEE-754 representation,
    # guaranteeing the exact shortest significand digits s and decimal exponent n required by ES6 7.1.12.1.
    raw = repr(f)
    if "e" in raw or "E" in raw:
        mant, exp_str = raw.lower().split("e", 1)
        exp10 = int(exp_str)
    else:
        mant = raw
        exp10 = 0

    if "." in mant:
        int_part, frac_part = mant.split(".", 1)
        digits = int_part + frac_part
        # Value is int(digits) * 10^(exp10 - len(frac_part))
        # We want n such that value = 0.<stripped_digits> * 10^n
        first_nonzero = 0
        while first_nonzero < len(digits) and digits[first_nonzero] == "0":
            first_nonzero += 1
        digits_nz = digits[first_nonzero:].rstrip("0")
        n = len(int_part) - first_nonzero + exp10
    else:
        digits_nz = mant.lstrip("0").rstrip("0")
        n = len(mant.lstrip("0")) + exp10

    k = len(digits_nz)

    # Exact ECMAScript 2015+ Section 7.1.12.1 clauses:
    if k <= n <= 21:
        body = digits_nz + ("0" * (n - k))
    elif 0 < n <= 21:
        body = digits_nz[:n] + "." + digits_nz[n:]
    elif -6 < n <= 0:
        body = "0." + ("0" * (-n)) + digits_nz
    elif k == 1:
        exp_out = n - 1
        exp_sign = "+" if exp_out > 0 else "-"
        body = f"{digits_nz}e{exp_sign}{abs(exp_out)}"
    else:
        exp_out = n - 1
        exp_sign = "+" if exp_out > 0 else "-"
        body = f"{digits_nz[0]}.{digits_nz[1:]}e{exp_sign}{abs(exp_out)}"

    return sign + body


def _serialize_string(text: str) -> str:
    """Serialize a JSON string strictly per RFC 8785 Section 3.2.2.2."""
    out = ['"']
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError(f"Lone UTF-16 surrogate U+{code:04X} not allowed in RFC 8785 JCS.")
        esc = _SIMPLE_ESCAPES.get(ch)
        if esc is not None:
            out.append(esc)
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _utf16_sort_key(item: tuple[str, Any]) -> bytes:
    """RFC 8785 Section 3.2.3: sort object keys by UTF-16 code units."""
    key = item[0]
    if not isinstance(key, str):
        raise TypeError(f"JSON object keys must be strings, got {type(key).__name__}.")
    try:
        return key.encode("utf-16-be")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Invalid surrogate in JSON object key: {key!r}") from exc


def _serialize_value(obj: Any) -> str:
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return _format_es6_number(obj)
    if isinstance(obj, str):
        return _serialize_string(obj)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_serialize_value(v) for v in obj) + "]"
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=_utf16_sort_key)
        return "{" + ",".join(f"{_serialize_string(k)}:{_serialize_value(v)}" for k, v in items) + "}"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable for RFC 8785 JCS.")


def canonicalize_str(obj: Any) -> str:
    """Return canonical RFC 8785 JCS string."""
    return _serialize_value(obj)


def canonicalize(obj: Any) -> bytes:
    """Return canonical RFC 8785 JCS UTF-8 bytes."""
    return _serialize_value(obj).encode("utf-8")
