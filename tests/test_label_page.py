import sqlite3

from sqlagent.label_page import alternative_sql, pick_items, render


def _row(i, cat, suspect=True):
    return {"id": f"q{i}", "db_id": "toy", "question": f"question {i}?", "gold_sql": "SELECT name FROM t",
            "category": cat, "suspect": suspect}


def test_pick_items_stratified_seeded_and_mixed():
    sus = [_row(i, "strong") for i in range(10)] + [_row(i, "medium") for i in range(10, 30)]
    ctl = [_row(i, "gold_supported", False) for i in range(30, 60)]
    a = pick_items(sus, ctl, 5, 4, 6, seed=1)
    b = pick_items(sus, ctl, 5, 4, 6, seed=1)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    cats = [x["category"] for x in a]
    assert cats.count("strong") == 5 and cats.count("medium") == 4 and cats.count("gold_supported") == 6
    assert cats != sorted(cats, key=["strong", "medium", "gold_supported"].index)   # shuffled, not grouped
    assert len(pick_items(sus[:2], ctl, 5, 0, 0, seed=1)) == 2                        # caps at what exists


def test_alternative_prefers_4b_consensus_then_control_prediction():
    it = {"id": "q1", "consensus_sql": {"a-model": "SELECT 1", "qwen3-4b-2507": "SELECT 2"}}
    assert alternative_sql(it, {}) == ("qwen3-4b-2507", "SELECT 2")
    ctl = {"id": "q2", "consensus_sql": {}}
    preds = {"qwen3-4b-2507": {"q2": {"pred_sql": "SELECT 3"}}}
    assert alternative_sql(ctl, preds) == ("qwen3-4b-2507", "SELECT 3")
    assert alternative_sql(ctl, {}) == ("none", None)


def test_render_escapes_and_shows_results(tmp_path):
    d = tmp_path / "database" / "toy"
    d.mkdir(parents=True)
    con = sqlite3.connect(d / "toy.sqlite")
    con.execute("CREATE TABLE t (name TEXT)")
    con.execute("INSERT INTO t VALUES ('<b>x</b>')")
    con.commit(); con.close()
    it = _row(1, "strong") | {"question": "who is <script>?", "consensus_sql": {"m": "SELECT nope FROM t"}}
    page = render([it], {}, tmp_path)
    assert "<script>?" not in page and "who is &lt;script&gt;?" in page
    assert "&lt;b&gt;x&lt;/b&gt;" in page and "1 row(s)" in page
    assert "error:" in page                      # model SQL with a bad column shows the error
