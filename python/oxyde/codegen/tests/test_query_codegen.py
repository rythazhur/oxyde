"""Smoke test — @query AST walk + Rust emit.

Validates the load-bearing path end-to-end on a small surface:
  decorator → AST walk → QueryPlan → emit_rust → Rust source.
"""

from __future__ import annotations

from oxyde.codegen.query_codegen import (
    emit_rust,
    lower_function,
    query,
)


class User:
    """Stand-in for a Pydantic Oxyde Model — codegen never instantiates."""
    pass


@query
def get_user_by_id(uid: int) -> User | None:
    return User.objects.filter(id=uid).first()


@query
def active_users() -> list[User]:
    return User.objects.filter(active=True).order_by("-created_at").all()


@query
def top_users(n: int) -> list[User]:
    return User.objects.order_by("-score").limit(n).all()


@query
def user_count() -> int:
    return User.objects.filter(active=True).count()


def test_get_user_by_id():
    qfn = lower_function(get_user_by_id)
    assert qfn.name == "get_user_by_id"
    assert [(p.name, p.py_type) for p in qfn.params] == [("uid", "int")]
    assert qfn.return_type == "User | None"
    assert qfn.plan.model == "User"
    assert qfn.plan.terminal == "first"
    assert len(qfn.plan.filters) == 1
    assert qfn.plan.filters[0].column == "id"
    assert qfn.plan.filters[0].value_kind == "bind"

    rust = emit_rust(qfn)
    assert "pub async fn get_user_by_id(conn: &mut Connection, uid: i64)" in rust
    assert "-> Result<Option<User>, OxydeError>" in rust
    assert 'ir.filters.push(("id"' in rust
    assert "Value::from(uid)" in rust
    assert "conn.fetch_one::<User>(&ir)" in rust


def test_active_users_order_by_filter_terminal_all():
    qfn = lower_function(active_users)
    assert qfn.plan.terminal == "all"
    assert qfn.plan.order_by == [("created_at", "desc")]
    assert qfn.plan.filters[0].column == "active"
    assert qfn.plan.filters[0].value_kind == "literal"
    assert qfn.plan.filters[0].value is True
    rust = emit_rust(qfn)
    assert "Value::from(true)" in rust


def test_top_users_limit_bind():
    qfn = lower_function(top_users)
    assert qfn.plan.limit is not None
    assert hasattr(qfn.plan.limit, "name")  # BindParam
    rust = emit_rust(qfn)
    assert "ir.limit = Some(n)" in rust


def test_user_count_terminal():
    qfn = lower_function(user_count)
    assert qfn.plan.terminal == "count"
    rust = emit_rust(qfn)
    assert "conn.count(&ir)" in rust
    assert "-> Result<i64, OxydeError>" in rust


if __name__ == "__main__":
    test_get_user_by_id()
    test_active_users_order_by_filter_terminal_all()
    test_top_users_limit_bind()
    test_user_count_terminal()
    print("[smoke] @query codegen pipeline green")
    print()
    for fn in [get_user_by_id, active_users, top_users, user_count]:
        print(f"=== {fn.__name__} ===")
        print(emit_rust(lower_function(fn)))
