"""`@query` AST-to-Rust compiler.

The substrate move: Oxyde Models are Pydantic; Oxyde QuerySets already
produce a structured `QueryIR` consumed by the Rust core. The
`@query`-decorated Python function is the new authoring surface —
a plain Python function whose body uses the QuerySet vocabulary. At
codegen time, the function's AST is walked, each QuerySet method call
is lowered to its IR fragment, function parameters become bind
placeholders at the right IR positions, and a Rust function emits with
matching signature + body that constructs the IR + executes via
`oxyde-query`.

Authoring shape:

    @query
    def get_user(uid: int) -> User | None:
        return User.objects.filter(id=uid).first()

Generated Rust shape (pseudo):

    pub async fn get_user(conn: &mut Connection, uid: i64) -> Result<Option<User>> {
        let ir = QueryIR {
            table: "users".into(),
            filter: FilterNode::Eq { column: "id", value: bind(uid) },
            terminal: Terminal::First,
            ...
        };
        let (sql, values) = build_sql(&ir, conn.dialect())?;
        conn.fetch_one::<User>(&sql, values).await
    }

v0 vocabulary (subset of the Oxyde QuerySet mixin set):
    Model.objects  →  query root
    .filter(**)    →  WHERE conjunction
    .exclude(**)   →  WHERE NOT conjunction
    .order_by(*)   →  ORDER BY chain
    .limit(n)      →  LIMIT
    .offset(n)     →  OFFSET
    .distinct()    →  DISTINCT
    .first()       →  Terminal::First (returns Option<T>)
    .all()         →  Terminal::All (returns Vec<T>)
    .exists()      →  Terminal::Exists (returns bool)
    .count()       →  Terminal::Count (returns i64)
    .get(**)       →  filter + Terminal::First with required-row error

New methods extend the lowering table — the QuerySet vocabulary is
enumerated and bounded.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable


# ─── @query decorator ───────────────────────────────────────────────────────


_REGISTERED_QUERIES: list[Callable[..., Any]] = []


def query(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a function as @query for codegen discovery. At runtime the
    function still executes as plain Python (the decorator is a no-op
    for runtime semantics); codegen finds these via the registry."""
    _REGISTERED_QUERIES.append(fn)
    return fn


def registered_queries() -> list[Callable[..., Any]]:
    return list(_REGISTERED_QUERIES)


# ─── IR shape ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BindParam:
    """A function parameter passed through as a bind value at runtime."""
    name: str   # the Python parameter name
    py_type: str  # the annotated Python type, source form ("int", "str", "User | None")


@dataclass(frozen=True)
class FilterClause:
    """One `key=value` pair in `.filter(**)` / `.exclude(**)`."""
    column: str
    value_kind: str   # "literal" | "bind"
    value: Any        # literal value OR BindParam


@dataclass
class QueryPlan:
    """Build-time view of a single @query function. Each terminal call
    (.first / .all / .exists / .count / .get) closes the plan."""
    model: str = ""
    filters: list[FilterClause] = field(default_factory=list)
    excludes: list[FilterClause] = field(default_factory=list)
    order_by: list[tuple[str, str]] = field(default_factory=list)  # (column, "asc"|"desc")
    limit: int | BindParam | None = None
    offset: int | BindParam | None = None
    distinct: bool = False
    terminal: str = ""  # "first" | "all" | "exists" | "count" | "get"


@dataclass
class QueryFn:
    """One emit-ready @query function — signature + plan."""
    name: str
    params: list[BindParam]
    return_type: str   # Python source form
    plan: QueryPlan


# ─── AST walker ─────────────────────────────────────────────────────────────


_TERMINAL_METHODS = {"first", "all", "exists", "count", "get"}
_CHAIN_METHODS = {"filter", "exclude", "order_by", "limit", "offset", "distinct"}


class QueryAstError(Exception):
    """Raised when an @query function uses syntax outside the supported subset."""


def lower_function(fn: Callable[..., Any]) -> QueryFn:
    """AST-walk a `@query`-decorated function and return its `QueryFn`."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    if not (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)):
        raise QueryAstError(f"{fn.__name__}: expected a single function definition")
    fn_node: ast.FunctionDef = tree.body[0]

    params = _extract_params(fn_node)
    return_type = _unparse(fn_node.returns) if fn_node.returns is not None else "None"

    # The function body must be a single `return <chain>` for v0.
    if not (len(fn_node.body) == 1 and isinstance(fn_node.body[0], ast.Return)):
        raise QueryAstError(
            f"{fn.__name__}: v0 @query supports a single `return <Model.objects.chain>` body"
        )
    ret_value = fn_node.body[0].value
    if ret_value is None:
        raise QueryAstError(f"{fn.__name__}: return value is required")

    plan = _lower_chain(ret_value, params, fn.__name__)
    return QueryFn(
        name=fn.__name__,
        params=params,
        return_type=return_type,
        plan=plan,
    )


def _extract_params(fn_node: ast.FunctionDef) -> list[BindParam]:
    params: list[BindParam] = []
    for arg in fn_node.args.args:
        py_type = _unparse(arg.annotation) if arg.annotation is not None else "Any"
        params.append(BindParam(name=arg.arg, py_type=py_type))
    return params


def _lower_chain(node: ast.AST, params: list[BindParam], fn_name: str) -> QueryPlan:
    """Walk `<Model>.objects.<chain>` outward → inward."""
    plan = QueryPlan()
    param_map = {p.name: p for p in params}

    # Outer node is the terminal call (.first(), .all(), etc.) or — for
    # `.all()`-equivalent chains — the QuerySet itself (no terminal).
    cursor: ast.AST = node

    if isinstance(cursor, ast.Call) and isinstance(cursor.func, ast.Attribute):
        method = cursor.func.attr
        if method in _TERMINAL_METHODS:
            plan.terminal = method
            if method == "get":
                # `.get(**kwargs)` is `.filter(**kwargs).first()` with row-required.
                plan.filters.extend(_kwargs_to_filters(cursor.keywords, param_map))
            cursor = cursor.func.value
        elif method in _CHAIN_METHODS:
            # Implicit `.all()` terminal — chain ends with a non-terminal.
            plan.terminal = "all"
        else:
            raise QueryAstError(f"{fn_name}: unsupported terminal call {method!r}")
    else:
        raise QueryAstError(f"{fn_name}: expected a call expression at return")

    # Walk the chain inward, recording each method.
    chain_calls: list[ast.Call] = []
    while isinstance(cursor, ast.Call) and isinstance(cursor.func, ast.Attribute):
        chain_calls.append(cursor)
        cursor = cursor.func.value

    # The innermost cursor should be `<Model>.objects`.
    if not (
        isinstance(cursor, ast.Attribute)
        and cursor.attr == "objects"
        and isinstance(cursor.value, ast.Name)
    ):
        raise QueryAstError(
            f"{fn_name}: chain root must be `<Model>.objects`, got {_unparse(cursor)}"
        )
    plan.model = cursor.value.id

    # Lower each chain call (outermost first → reverse to in-author-order).
    for call in reversed(chain_calls):
        method = call.func.attr  # type: ignore[union-attr]
        _apply_chain_method(plan, method, call, param_map, fn_name)

    return plan


def _apply_chain_method(
    plan: QueryPlan,
    method: str,
    call: ast.Call,
    param_map: dict[str, BindParam],
    fn_name: str,
) -> None:
    if method == "filter":
        plan.filters.extend(_kwargs_to_filters(call.keywords, param_map))
    elif method == "exclude":
        plan.excludes.extend(_kwargs_to_filters(call.keywords, param_map))
    elif method == "order_by":
        for arg in call.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                raise QueryAstError(
                    f"{fn_name}: order_by() args must be string literals"
                )
            field_name = arg.value
            direction = "desc" if field_name.startswith("-") else "asc"
            column = field_name.lstrip("-")
            plan.order_by.append((column, direction))
    elif method == "limit":
        plan.limit = _scalar_or_bind(call.args[0], param_map, fn_name)
    elif method == "offset":
        plan.offset = _scalar_or_bind(call.args[0], param_map, fn_name)
    elif method == "distinct":
        plan.distinct = True


def _kwargs_to_filters(
    keywords: list[ast.keyword],
    param_map: dict[str, BindParam],
) -> list[FilterClause]:
    out: list[FilterClause] = []
    for kw in keywords:
        if kw.arg is None:
            raise QueryAstError("filter()/exclude() doesn't accept **kwargs")
        if isinstance(kw.value, ast.Name) and kw.value.id in param_map:
            out.append(FilterClause(
                column=kw.arg,
                value_kind="bind",
                value=param_map[kw.value.id],
            ))
        elif isinstance(kw.value, ast.Constant):
            out.append(FilterClause(
                column=kw.arg,
                value_kind="literal",
                value=kw.value.value,
            ))
        else:
            raise QueryAstError(
                f"filter()/exclude() values must be a bind-param or a literal, "
                f"got {ast.dump(kw.value)}"
            )
    return out


def _scalar_or_bind(
    node: ast.AST,
    param_map: dict[str, BindParam],
    fn_name: str,
) -> int | BindParam:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name) and node.id in param_map:
        return param_map[node.id]
    raise QueryAstError(f"{fn_name}: expected int literal or bind-param, got {ast.dump(node)}")


def _unparse(node: ast.AST | None) -> str:
    return ast.unparse(node) if node is not None else "None"


# ─── Rust emit ───────────────────────────────────────────────────────────────


_RUST_PRIM_MAP = {
    "int": "i64",
    "float": "f64",
    "bool": "bool",
    "str": "String",
}


def py_type_to_rust(py: str) -> str:
    """Lower a Python annotation source string to a Rust type. Mirrors
    decoru's primitive map; consumers extend the mapping for project
    NewTypes (FigureId, etc.)."""
    py = py.strip()
    if py.endswith(" | None"):
        inner = py[: -len(" | None")].strip()
        return f"Option<{py_type_to_rust(inner)}>"
    if py.startswith("list[") and py.endswith("]"):
        inner = py[5:-1].strip()
        return f"Vec<{py_type_to_rust(inner)}>"
    return _RUST_PRIM_MAP.get(py, py)


def emit_rust(qfn: QueryFn) -> str:
    """Render `qfn` as a Rust function source block."""
    params = ", ".join(
        f"{p.name}: {py_type_to_rust(p.py_type)}" for p in qfn.params
    )
    plan = qfn.plan

    filter_inits = "\n".join(
        f"    ir.filters.push(({_rust_string_literal(c.column)}, "
        f"{_rust_filter_value(c)}));"
        for c in plan.filters
    )
    exclude_inits = "\n".join(
        f"    ir.excludes.push(({_rust_string_literal(c.column)}, "
        f"{_rust_filter_value(c)}));"
        for c in plan.excludes
    )
    order_inits = "\n".join(
        f"    ir.order_by.push(({_rust_string_literal(col)}, "
        f"{_rust_string_literal(direction)}));"
        for col, direction in plan.order_by
    )
    limit_init = (
        f"    ir.limit = Some({_rust_scalar_value(plan.limit)});"
        if plan.limit is not None else ""
    )
    offset_init = (
        f"    ir.offset = Some({_rust_scalar_value(plan.offset)});"
        if plan.offset is not None else ""
    )
    distinct_init = "    ir.distinct = true;" if plan.distinct else ""

    return_type = py_type_to_rust(qfn.return_type)
    terminal_call = _rust_terminal_call(plan.terminal, plan.model)

    body_lines = [
        f"    let mut ir = QueryIR::new({_rust_string_literal(plan.model)});",
        filter_inits,
        exclude_inits,
        order_inits,
        limit_init,
        offset_init,
        distinct_init,
        f"    {terminal_call}",
    ]
    body = "\n".join(line for line in body_lines if line)

    return (
        f"pub async fn {qfn.name}(conn: &mut Connection, {params}) "
        f"-> Result<{return_type}, OxydeError> {{\n{body}\n}}\n"
    )


def _rust_string_literal(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rust_filter_value(c: FilterClause) -> str:
    if c.value_kind == "bind":
        return f"Value::from({c.value.name})"  # type: ignore[attr-defined]
    return f"Value::from({_rust_literal_value(c.value)})"


def _rust_literal_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"{v}_i64"
    if isinstance(v, float):
        return f"{v}_f64"
    if isinstance(v, str):
        return _rust_string_literal(v)
    return "::std::default::Default::default()"


def _rust_scalar_value(v: int | BindParam) -> str:
    if isinstance(v, BindParam):
        return f"{v.name}"
    return f"{v}_i64"


def _rust_terminal_call(terminal: str, model: str) -> str:
    match terminal:
        case "first":
            return f"conn.fetch_one::<{model}>(&ir).await"
        case "all":
            return f"conn.fetch_all::<{model}>(&ir).await"
        case "exists":
            return "conn.exists(&ir).await"
        case "count":
            return "conn.count(&ir).await"
        case "get":
            return f"conn.fetch_one_required::<{model}>(&ir).await"
        case _:
            return "unimplemented!(\"unknown terminal\")"
