"""Lexical guards for user-supplied SQL (SPEC §6.2, §13.5, Appendix C rule 4).

Both storage backends accept two kinds of caller-controlled SQL:

* the ``where_sql`` filter fragment of :meth:`StorageBackend.list_traces`
  (MCP ``list_traces(where=...)``, the cockpit Traces tab), and
* the full statement passed to :meth:`StorageBackend.execute_readonly_sql`
  (MCP SQL tool, monitors, the SQL playground).

§13.5 forbids cross-project reads through either path. The checks below are
a small, dialect-aware tokenizer plus structural rules that fail closed
(``PermissionError``). They are deliberately conservative: anything the
tokenizer cannot classify with certainty is rejected rather than guessed at.

Kept inside ``storage/`` because it reasons about SQL text (Appendix C
rule 4).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

TokenKind = Literal["word", "qident", "str", "num", "punct"]


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    # ``word`` tokens are lower-cased; ``qident`` tokens hold the identifier
    # text without its quotes; ``str`` tokens hold no payload.
    text: str
    start: int
    end: int


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Decimal / float literals. Anything glued to the end of a number (``1from``,
# DuckDB's ``0x1F`` == ``0 AS x1F``) is refused by the tokenizer instead of
# being swallowed: engines split it into a number and a word.
_NUM_RE = re.compile(r"[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][+-]?[0-9]+)?")
# ClickHouse hexadecimal / binary integer literals.
_CH_RADIX_NUM_RE = re.compile(r"0(?:[xX][0-9A-Fa-f_]+|[bB][01_]+)")
_IDENT_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
)
# The only characters treated as blanks; every other control character is
# refused (engines disagree with ``str.isspace`` about them).
_BLANKS = frozenset(" \t\n\r\f")  # no \v: DuckDB rejects it
_QUOTES = "'\"`"


def tokenize(sql: str, *, dialect: Literal["duckdb", "clickhouse"]) -> list[Token]:
    """Split ``sql`` into tokens, dropping comments.

    Raises ``PermissionError`` for unterminated literals/comments and for
    lexical constructs whose meaning differs between dialects or that this
    tokenizer does not model (``#`` comments and ``$`` heredocs in
    ClickHouse, ``$$`` dollar-quoting in DuckDB). Being unable to tokenise
    exactly the way the engine does would let text hide from the checks.
    """
    ch = dialect == "clickhouse"
    out: list[Token] = []
    i = 0
    n = len(sql)
    while i < n:
        c = sql[i]
        if c in _BLANKS:
            i += 1
            continue
        if ord(c) > 0x7E or ord(c) < 0x20:
            # ClickHouse lexes U+2018/2019/201C/201D as quote characters and
            # both engines accept non-ASCII identifier characters; this
            # tokenizer models neither, so refuse rather than mis-split
            # (§13.5, fail closed). Inside quoted literals any text is fine:
            # the literal loop below consumes it before this check runs.
            raise PermissionError(
                f"Character {c!r} is not allowed outside quoted literals"
            )
        if sql.startswith("--", i):
            nl = sql.find("\n", i)
            end = n if nl == -1 else nl
            if nl != -1 and sql[end - 1] == "\r":
                end -= 1  # CRLF line ending: both engines stop here
            if "\r" in sql[i:end]:
                # DuckDB ends a line comment at CR, ClickHouse only at LF.
                raise PermissionError("Carriage return inside a line comment")
            i = n if nl == -1 else nl + 1
            continue
        if sql.startswith("/*", i):
            close = sql.find("*/", i + 2)
            if close == -1:
                raise PermissionError("Unterminated block comment")
            # ``close + 1`` includes the closer's ``*``: in ``/*/*/`` the
            # inner ``/*`` shares it, and both engines read that as a
            # nested opener (the comment stays open).
            if "/*" in sql[i + 2 : close + 1]:
                # Nested comments are dialect-dependent; refuse them.
                raise PermissionError("Nested block comments are not allowed")
            i = close + 2
            continue
        if c in "#$" or (c == "\\" and ch):
            raise PermissionError(f"Character {c!r} is not allowed outside literals")
        if c in _QUOTES:
            if i > 0 and (sql[i - 1] in _IDENT_CHARS or sql[i - 1] == "&"):
                # Prefixed literals (DuckDB/Postgres E'..' with backslash
                # escapes, U&'..', X'..', B'..', N'..'; ClickHouse x'..',
                # b'..') lex differently from plain literals; refuse them.
                raise PermissionError(
                    "Prefixed or adjacent quoted literals are not allowed"
                )
            j = i + 1
            buf: list[str] = []
            while True:
                if j >= n:
                    raise PermissionError("Unterminated quoted literal or identifier")
                d = sql[j]
                if ch and d == "\\":
                    if j + 1 >= n:
                        raise PermissionError("Unterminated escape sequence")
                    buf.append(sql[j + 1])
                    j += 2
                    continue
                if d == c:
                    if j + 1 < n and sql[j + 1] == c:
                        buf.append(c)
                        j += 2
                        continue
                    break
                buf.append(d)
                j += 1
            if c == "`" and not ch:
                raise PermissionError("Backtick identifiers are not allowed")
            kind: TokenKind = "str" if c == "'" else "qident"
            out.append(Token(kind, "" if kind == "str" else "".join(buf), i, j + 1))
            i = j + 1
            continue
        m = _WORD_RE.match(sql, i)
        if m:
            out.append(Token("word", m.group(0).lower(), i, m.end()))
            i = m.end()
            continue
        m = (_CH_RADIX_NUM_RE.match(sql, i) if ch else None) or _NUM_RE.match(sql, i)
        if m:
            if m.end() < n and sql[m.end()] in _IDENT_CHARS:
                raise PermissionError(
                    "A number may not be immediately followed by an identifier"
                )
            out.append(Token("num", m.group(0), i, m.end()))
            i = m.end()
            continue
        out.append(Token("punct", c, i, i + 1))
        i += 1
    return out


def ident_name(tok: Token) -> str | None:
    """Return the (case-folded) identifier a token names, if it is one."""
    if tok.kind == "word":
        return tok.text
    if tok.kind == "qident":
        return tok.text.lower()
    return None


def check_paren_balance(tokens: list[Token]) -> None:
    depth = 0
    for t in tokens:
        if t.kind != "punct":
            continue
        if t.text == "(":
            depth += 1
        elif t.text == ")":
            depth -= 1
            if depth < 0:
                raise PermissionError("Unbalanced parentheses")
    if depth != 0:
        raise PermissionError("Unbalanced parentheses")


# Words that may never appear (unquoted) in a ``where_sql`` fragment: any of
# them would let the fragment introduce a sub-query, a set operation, a new
# table reference or a statement of its own. ``from`` is included because
# DuckDB accepts FROM-first sub-queries.
_WHERE_FORBIDDEN_WORDS = frozenset(
    {
        "select", "from", "union", "intersect", "except", "with", "values",
        "table", "pivot", "unpivot", "join", "settings", "format", "into",
        "insert", "update", "delete", "drop", "create", "alter", "attach",
        "detach", "copy", "truncate", "optimize", "rename", "pragma", "set",
        "system", "kill", "grant", "revoke", "exchange", "use", "install",
        "load", "export", "import", "call", "describe", "show", "summarize",
    }
)


# Functions that read host state (env, files, network), whole relations, or
# column statistics: DuckDB's ``stats(col)`` prints the min and max of the
# unfiltered table, other projects included (§13.5).
# Union of both dialects: a name harmless in one engine is still refused.
FORBIDDEN_FUNCTIONS = frozenset(
    {
        "stats", "write_log", "sleep_ms", "pg_sleep",
        "getenv", "current_setting", "getvariable", "query", "query_table",
        "read_text", "read_blob", "read_csv", "read_csv_auto", "read_json",
        "read_json_auto", "read_json_objects", "read_ndjson", "read_parquet",
        "parquet_scan", "parquet_metadata", "parquet_schema", "glob",
        "sniff_csv", "duckdb_secrets", "which_secret", "file", "url",
        "urlcluster", "remote", "remotesecure", "s3", "s3cluster", "gcs",
        "azureblobstorage", "hdfs", "mysql", "postgresql", "mongodb", "redis",
        "sqlite", "jdbc", "odbc", "executable", "input", "cluster",
        "clusterallreplicas", "merge", "dictionary", "dictget", "dictgetordefault",
        "deltalake", "hudi", "iceberg", "view", "filecluster",
    }
)


def assert_where_fragment(
    where_sql: str, *, dialect: Literal["duckdb", "clickhouse"]
) -> list[Token]:
    """Validate a ``list_traces`` filter fragment (boolean expression only).

    Raises ``PermissionError`` if the fragment could do anything other than
    filter rows of the already project-scoped relation.
    """
    tokens = tokenize(where_sql, dialect=dialect)
    if not tokens:
        raise PermissionError("where_sql must not be empty")
    # The tokenizer drops comments; any non-blank text between tokens is one.
    # Characters such as ``--`` or ``$`` *inside* string literals stay usable.
    prev_end = 0
    for t in tokens:
        if where_sql[prev_end : t.start].strip():
            raise PermissionError("Comments are not allowed in where_sql")
        prev_end = t.end
    if where_sql[prev_end:].strip():
        raise PermissionError("Comments are not allowed in where_sql")
    check_paren_balance(tokens)
    for idx, t in enumerate(tokens):
        if t.kind == "punct" and t.text in (";", "\\"):
            raise PermissionError(f"{t.text!r} is not allowed in where_sql")
        if t.kind == "punct" and t.text == "?":
            raise PermissionError("Bind parameters are not allowed in where_sql")
        name = ident_name(t)
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
        # Qualified names (``schema.table.col``, ``events.col``) could name a
        # relation other than the project-scoped one; filters use bare columns.
        if name is not None and nxt is not None and nxt.kind == "punct" and nxt.text == ".":
            raise PermissionError("Qualified names are not allowed in where_sql")
        if (
            name is not None
            and name in FORBIDDEN_FUNCTIONS
            and nxt is not None
            and nxt.kind == "punct"
            and nxt.text == "("
        ):
            raise PermissionError(f"Function {name!r} is not allowed in where_sql")
        # ``x IN (name)`` with a lone identifier is ClickHouse's table form.
        if (
            t.kind == "word"
            and t.text == "in"
            and idx + 3 < len(tokens)
            and tokens[idx + 1].text == "("
            and ident_name(tokens[idx + 2]) is not None
            and tokens[idx + 3].kind == "punct"
            and tokens[idx + 3].text == ")"
        ):
            raise PermissionError("IN (<name>) is not allowed in where_sql; use a literal list")
        if t.kind == "word" and t.text in _WHERE_FORBIDDEN_WORDS:
            raise PermissionError(
                f"Keyword {t.text.upper()!r} is not allowed in where_sql"
            )
        # ClickHouse accepts ``x IN table_name``; only a parenthesised list
        # (or sub-expression) may follow IN.
        if t.kind == "word" and t.text == "in":
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if nxt is None or nxt.kind != "punct" or nxt.text != "(":
                raise PermissionError("IN must be followed by a parenthesised list")
    return tokens


def leading_keyword(tokens: list[Token]) -> str:
    for t in tokens:
        return t.text if t.kind == "word" else ""
    return ""


def assert_single_statement(tokens: list[Token]) -> list[Token]:
    """Reject ``;`` anywhere but at the very end; return tokens sans trailing ``;``."""
    end = len(tokens)
    while end and tokens[end - 1].kind == "punct" and tokens[end - 1].text == ";":
        end -= 1
    body = tokens[:end]
    if any(t.kind == "punct" and t.text == ";" for t in body):
        raise PermissionError("Multiple statements are not allowed")
    if not body:
        raise PermissionError("Empty query")
    return body


def assert_no_forbidden_words(tokens: list[Token], forbidden: frozenset[str]) -> None:
    for t in tokens:
        if t.kind == "word" and t.text in forbidden:
            raise PermissionError("Write/DDL statements are not allowed here")


def metadata_statement(
    tokens: list[Token], scoped_tables: tuple[str, ...]
) -> bool:
    """True for the bare metadata forms ``SHOW TABLES`` / ``DESCRIBE <t>``.

    Raises ``PermissionError`` for any other SHOW/DESCRIBE form: those run
    without the project-scoping rewrite, so no row data may flow through.
    """
    kw = leading_keyword(tokens)
    if kw not in {"show", "describe", "desc"}:
        return False
    words = [ident_name(t) for t in tokens]
    if kw == "show" and words == ["show", "tables"]:
        return True
    if kw in {"describe", "desc"}:
        rest = words[1:]
        if rest and rest[0] == "table":
            rest = rest[1:]
        if len(rest) == 1 and rest[0] in scoped_tables:
            return True
    raise PermissionError(
        "Only SHOW TABLES and DESCRIBE <table> metadata queries are allowed"
    )


def with_body_offset(tokens: list[Token]) -> tuple[bool, int]:
    """For a statement starting with WITH, return (recursive, offset of the
    first CTE), so scoped CTEs can be merged into the user's WITH list."""
    if leading_keyword(tokens) != "with" or len(tokens) < 2:
        raise PermissionError("Malformed WITH query")
    if tokens[1].kind == "word" and tokens[1].text == "recursive":
        if len(tokens) < 3:
            raise PermissionError("Malformed WITH query")
        return True, tokens[2].start
    return False, tokens[1].start


def top_level_cte_names(tokens: list[Token]) -> set[str]:
    """Names of the CTEs declared by the statement's leading WITH clause.

    Only these are visible to every table reference in the statement. A CTE
    declared inside a sub-query is visible only within that sub-query, so an
    outer reference to the same name resolves to a real table; such names
    are therefore never returned (and references to them are rejected by
    :func:`assert_table_refs`). Quoted CTE names are refused outright: they
    can spell internal relation names (``.inner_id.<uuid>``) and have no
    legitimate use here.
    """
    names: set[str] = set()
    if leading_keyword(tokens) != "with":
        return names
    depth = 0
    n = len(tokens)
    for i in range(1, n):
        t = tokens[i]
        if t.kind == "punct" and t.text == "(":
            depth += 1
            continue
        if t.kind == "punct" and t.text == ")":
            depth -= 1
            continue
        if depth != 0:
            continue
        if t.kind == "word" and t.text in {"select", "from"}:
            break  # end of the WITH list: the main query starts here
        nxt = tokens[i + 1] if i + 1 < n else None
        after = tokens[i + 2] if i + 2 < n else None
        if (
            nxt is not None
            and after is not None
            and nxt.kind == "word"
            and nxt.text == "as"
            and after.kind == "punct"
            and after.text == "("
        ):
            if t.kind != "word":
                raise PermissionError("Quoted CTE names are not allowed")
            names.add(t.text)
    return names


# Functions whose argument list legitimately contains a bare FROM keyword.
_FROM_IN_ARGS_FUNCS = frozenset({"extract", "trim", "substring", "substr", "overlay"})

# Words that end a FROM list at the current nesting depth.
_FROM_LIST_END = frozenset(
    {
        "where", "prewhere", "group", "order", "limit", "having", "union",
        "intersect", "except", "window", "qualify", "on", "using", "array",
        "left", "right", "inner", "outer", "full", "cross", "join", "any",
        "all", "asof", "semi", "anti", "global", "paste", "offset", "select",
    }
)


_IN_FUNCTION_RE = re.compile(r"^(global)?(not)?(null)?in(ignoreset)?$")


def assert_table_refs(
    tokens: list[Token],
    *,
    allowed: set[str],
    forbidden_functions: frozenset[str],
    clickhouse_in_functions: bool = False,
) -> None:
    """Require every table reference to be a sub-query or an allowed name.

    A table reference is the token after FROM / JOIN / IN and after each
    comma of a FROM list. It must be ``(`` (sub-query, itself checked as the
    walk continues) or a bare, unqualified name in ``allowed``. Table
    functions (``name(``) and database-qualified names (``db.t``) are
    rejected, as is any call to a function in ``forbidden_functions``.

    With ``clickhouse_in_functions`` the ClickHouse functional IN forms are
    covered too: ``in(x, tbl)`` (indistinguishable from ``x IN (tbl)`` at
    the token level) has every argument that is a bare or dotted name
    checked as a table reference, and the merged-name variants (``notIn``,
    ``globalIn``, ``nullIn``, ``...IgnoreSet``) are rejected, since their
    right-hand side may name a table.
    """
    n = len(tokens)

    def _is(t: Token | None, kind: TokenKind, text: str) -> bool:
        return t is not None and t.kind == kind and t.text == text

    def _at(i: int) -> Token | None:
        return tokens[i] if 0 <= i < n else None

    def _check_ref(j: int) -> int:
        """Check the reference starting at j; return the index after it."""
        t = _at(j)
        if t is None:
            raise PermissionError("Missing table reference")
        if _is(t, "punct", "("):
            return j + 1  # sub-query; its own FROMs are checked in the walk
        name = ident_name(t)
        if name is None or name not in allowed:
            raise PermissionError(
                "Only the project-scoped tables "
                f"({', '.join(sorted(allowed))}) can be queried"
            )
        nxt = _at(j + 1)
        if _is(nxt, "punct", ".") or _is(nxt, "punct", "("):
            raise PermissionError(
                "Qualified table names and table functions are not allowed"
            )
        return j + 1

    def _check_in_args(open_idx: int) -> None:
        """Check each top-level argument of the paren group at open_idx."""
        args: list[tuple[int, int]] = []
        depth = 0
        arg_start = open_idx + 1
        j = open_idx + 1
        while j < n:
            u = tokens[j]
            if _is(u, "punct", "("):
                depth += 1
            elif _is(u, "punct", ")"):
                if depth == 0:
                    args.append((arg_start, j))
                    break
                depth -= 1
            elif depth == 0 and _is(u, "punct", ","):
                args.append((arg_start, j))
                arg_start = j + 1
            j += 1
        for a, b in args:
            # Strip balanced wrapping parentheses: in(x, (tbl)).
            while (
                b - a >= 2
                and _is(tokens[a], "punct", "(")
                and _is(tokens[b - 1], "punct", ")")
            ):
                a, b = a + 1, b - 1
            # A (possibly dotted) name: ident ( . ident )*
            span = tokens[a:b]
            if len(span) % 2 == 1 and all(
                (u.kind in ("word", "qident")) if k % 2 == 0 else _is(u, "punct", ".")
                for k, u in enumerate(span)
            ):
                _check_ref(a)

    # Function-call contexts whose FROM keywords are argument syntax.
    paren_stack: list[bool] = []
    for i, t in enumerate(tokens):
        # ClickHouse accepts quoted function names (`file`(...), "dictGet"(...)),
        # so function checks key on the identifier, not the token kind.
        fname = ident_name(t)
        if fname is not None and _is(_at(i + 1), "punct", "("):
            if clickhouse_in_functions and _IN_FUNCTION_RE.match(fname):
                if t.kind != "word" or fname != "in":
                    raise PermissionError(f"Function {fname!r} is not allowed")
                _check_in_args(i + 1)
            if fname in forbidden_functions or fname.startswith(("dict", "joinget")):
                raise PermissionError(f"Function {fname!r} is not allowed")
        if _is(t, "punct", "("):
            prev = _at(i - 1)
            # Only the bare keyword form parses FROM as argument syntax;
            # ClickHouse rejects `extract`(x FROM y), so quoted names stay
            # subject to the table-reference check (fail closed).
            paren_stack.append(
                prev is not None
                and prev.kind == "word"
                and prev.text in _FROM_IN_ARGS_FUNCS
            )
            continue
        if _is(t, "punct", ")"):
            if paren_stack:
                paren_stack.pop()
            continue
        if t.kind != "word":
            continue
        if t.text == "in":
            nxt = _at(i + 1)
            if not _is(nxt, "punct", "("):
                _check_ref(i + 1)
            continue
        if t.text == "join":
            if not _is(_at(i - 1), "word", "array"):  # ARRAY JOIN <column>
                _check_ref(i + 1)
            continue
        if t.text != "from":
            continue
        if paren_stack and paren_stack[-1]:
            continue  # extract(x FROM y) and friends
        # Walk the FROM list at this depth and check every comma item.
        _check_ref(i + 1)
        j = i + 1
        depth = 0
        while j < n:
            u = tokens[j]
            if _is(u, "punct", "("):
                depth += 1
            elif _is(u, "punct", ")"):
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and _is(u, "punct", ","):
                _check_ref(j + 1)
            elif depth == 0 and u.kind == "word" and u.text in _FROM_LIST_END:
                break
            j += 1


__all__ = [
    "Token",
    "assert_table_refs",
    "assert_no_forbidden_words",
    "assert_single_statement",
    "assert_where_fragment",
    "check_paren_balance",
    "ident_name",
    "leading_keyword",
    "metadata_statement",
    "tokenize",
    "top_level_cte_names",
    "with_body_offset",
]
