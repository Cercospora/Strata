"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.
"""
import json
import threading


class StructuredOutputError(RuntimeError):
    """`usage` (local patch): what the answer spent (OpenAI's usage object, as its last chunk would have carried it),
    sent beside the error; None when unknown.  `raw`: the answer as the model wrote it (what had come when the check
    stopped it)."""

    def __init__(self, problem, usage=None, raw=None):
        super().__init__(problem)
        self.usage = usage
        self.raw = raw


def error_reason(message):
    """(reason, path, finish_reason) of the structured-output standard v1 (projects/llm-gateway/docs/structured-output,
    section 4) for one of this module's messages."""
    if "incomplete (finish_reason=" in message:
        finish = message.split("finish_reason=", 1)[1].split(")", 1)[0]
        return "cut_off", None, finish
    finish = "check" if "while the answer was being written" in message else "stop"
    if "failed the JSON Schema at " in message:
        path = message.split("failed the JSON Schema at ", 1)[1].split(":", 1)[0].strip()
        return "schema", "" if path == "/" else path, finish
    if "not a JSON object" in message or "could not validate" in message:
        return "schema", "", finish
    return "invalid_json", None, finish


def structured_error_body(e):
    """(local patch) The structured-output standard's v1 error for a failed JSON check: `reason`, `path`,
    `finish_reason`, and beside the error the answer's usage (top level, where a chunk carries it) and its raw text."""
    reason, path, finish = error_reason(str(e))
    body = {"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(e),
                      "reason": reason, "path": path, "finish_reason": finish}}
    body["usage"] = getattr(e, "usage", None) or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    body["raw"] = getattr(e, "raw", None)
    return body


# ------------------------------------------------------------------------- (local patch) checked while written
def json_prefix_closed(text):
    """The JSON text written so far, cut after its last whole value and closed with the brackets still open, and the
    set of paths (tuples of keys / indexes) of the containers that were still open there; None before any value (or
    bracket) has come.  A value still being written (a string without its closing quote, a number that may go on) and
    a key without its value are left out, so what is checked is only what can no longer change.  (Ported from Maya.)"""
    stack = []          # [kind "{" / "[", state, current key or index, path of this container]
    best = None
    in_str = esc = False
    key_start = lit = None

    def cut(end):
        return end, [tuple(e[3]) for e in stack], [e[0] for e in stack]

    def value_done(end):
        nonlocal best
        if stack:
            stack[-1][1] = "comma"
        best = cut(end)

    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                if key_start is not None:
                    try:
                        stack[-1][2] = json.loads(text[key_start:i + 1])
                    except ValueError:
                        return best and _closed(text, best)
                    stack[-1][1] = "colon"
                    key_start = None
                else:
                    value_done(i + 1)
            i += 1
            continue
        if lit is not None:
            if ch in ",}] \t\r\n":
                value_done(i)
                lit = None
            else:
                i += 1
                continue
        if ch == '"':
            in_str = True
            if stack and stack[-1][0] == "{" and stack[-1][1] == "key":
                key_start = i
        elif ch in "{[":
            path = (stack[-1][3] + [stack[-1][2]]) if stack else []
            stack.append([ch, "key" if ch == "{" else "value", 0 if ch == "[" else None, path])
            best = cut(i + 1)
        elif ch in "}]":
            if stack:
                stack.pop()
            value_done(i + 1)
        elif ch == ":":
            if stack and stack[-1][1] == "colon":
                stack[-1][1] = "value"
        elif ch == ",":
            if stack:
                if stack[-1][0] == "[":
                    stack[-1][2] += 1
                    stack[-1][1] = "value"
                else:
                    stack[-1][1] = "key"
        elif not ch.isspace():
            lit = i
        i += 1
    return best and _closed(text, best)


def _closed(text, best):
    end, open_paths, kinds = best
    return text[:end] + "".join("}" if k == "{" else "]" for k in reversed(kinds)), set(open_paths)


class EarlyCheck:
    """What is already wrong with the JSON written so far in a way no later text can fix (push: None, or the problem),
    checked every EVERY characters.  An error on a whole value counts (a wrong type, a value outside its enum, a string
    too long, a complete object that lacks a required field, ...); on a container still open only those that more
    text cannot undo (its type, a property it may not have, too many items or properties, duplicate items).  A
    required property missing from an object still open is left to the end's check.  Only a jsonschema validator
    has anything to say this early: of() gives None for json_object and for json_schema without jsonschema."""
    EVERY = 64
    MESSAGE_MAX = 300                  # (jsonschema quotes the value: a long list would fill the error)
    OPEN_FINAL = {"type", "additionalProperties", "unevaluatedProperties", "propertyNames", "maxItems",
                  "maxProperties", "uniqueItems", "additionalItems", "unevaluatedItems"}

    def __init__(self, validator):
        self.validator = validator
        self.text, self.size, self.checked = [], 0, 0

    @classmethod
    def of(cls, validator):
        inner = getattr(validator, "inner", validator)          # (_Repairing wraps the schema's own validator)
        return None if inner is None or isinstance(inner, _ObjectOnly) else cls(inner)

    def push(self, text):
        self.text.append(text)
        self.size += len(text)
        if self.size - self.checked < self.EVERY:
            return None
        self.checked = self.size
        return self.problem_so_far()

    def problem_so_far(self):
        closed = json_prefix_closed("".join(self.text))
        if not closed:
            return None
        doc, open_paths = closed
        try:
            value = json.loads(doc)
        except ValueError:
            return None
        try:
            for error in self.validator.iter_errors(value):
                if tuple(error.absolute_path) not in open_paths or error.validator in self.OPEN_FINAL:
                    path = "/" + "/".join(str(p) for p in error.absolute_path)
                    message = error.message if len(error.message) <= self.MESSAGE_MAX else \
                        error.message[:self.MESSAGE_MAX] + "..."
                    return (f"model output failed the JSON Schema at {path}: {message} "
                            "(found while the answer was being written; the model was stopped)")
        except Exception:
            return None
        return None


class JsonStream:
    """A JSON answer streamed as it is written, cut as extract_json cuts a whole one: a code fence or a short lead-in
    before the first { is left out, and so is whatever follows the object's last brace.  An answer with no { in its
    first LEAD_MAX characters goes out as it is.  (Every format's root is an object, so a [ does not start it.)"""
    LEAD_MAX = 400

    def __init__(self):
        self.state, self.lead, self.depth, self.in_str, self.esc = "lead", "", 0, False, False

    def push(self, text):
        if self.state == "raw":
            return text
        if self.state == "after":
            return ""
        if self.state == "lead":
            self.lead += text
            s = self.lead
            i = s.find("{")
            if i < 0:
                if len(s) > self.LEAD_MAX:
                    self.state, self.lead = "raw", ""
                    return s
                return ""
            self.state, self.lead, text = "body", "", s[i:]
        out = []
        for ch in text:
            out.append(ch)
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
            elif ch == '"':
                self.in_str = True
            elif ch in "{[":
                self.depth += 1
            elif ch in "}]":
                self.depth -= 1
                if self.depth <= 0:
                    self.state = "after"
                    break
        return "".join(out)

    def flush(self):
        """What is still held at the end: a short answer that never opened an object goes out as it is."""
        s, self.lead = (self.lead if self.state == "lead" else ""), ""
        return s


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


class _Repairing:
    """A validator that also tells validated_json to retry once, after a strict parse failed, with the backslashes that
    are not valid JSON escapes doubled (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)


_HEX = "0123456789abcdefABCDEF"


def repair_latex_escapes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, so \alpha and \gamma read as text.
    The valid escapes (\b \f \n \r \t \/ \" and a well-formed \uXXXX) stay as they are: a model cannot be told
    from LaTeX there, so a \beta next to a \alpha comes back with a backspace. Pairs of backslashes are skipped."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and len(text) >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def prepare_format(response_format, messages, with_tools=False):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if modules is None:
        validator = _ObjectOnly()
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def extract_json(text: str) -> str:
    """The first JSON object in `text`: a ```-fenced block's inside when there is one, else the text
    from its first `{`.  Empty when there is nothing to take.  The server's json_schema logprobs
    alignment reads the model's own JSON form with it."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    try:
        value = json.loads(extract_json(text), object_pairs_hook=pairs, parse_constant=constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        value = None
        if getattr(validator, "repair_escapes", False):      # opt-in (#2893); only after the strict parse failed
            try:
                value = json.loads(repair_latex_escapes(extract_json(text)), object_pairs_hook=pairs,
                                   parse_constant=constant)
                canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
            except (ValueError, TypeError):
                value = None
        if value is None:
            raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical
