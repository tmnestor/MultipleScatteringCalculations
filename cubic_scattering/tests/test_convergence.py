"""Orders of convergence from errors: the estimators, the registry and the record the papers read."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cubic_scattering.convergence import apparent_order, least_squares_order, successive_orders
from cubic_scattering.convergence_record import (
    RegistryError,
    build_record,
    load_registry,
    render_tex,
    resolve,
    same_record,
)

ROOT = Path(__file__).resolve().parents[2]

SEQUENCE = """\
  demo:
    description: A power law
    produced_by: scripts/demo.py
    source: data.json
    n: "rows[*].n"
    error: "rows[*].error"
    pairs: [[2, 8]]
    fit: [2, 8]
    spans: [[2, 8]]
    finest_above: 1.0e-9
    expand: {}
"""
TAIL = "groups: {}\n"
HEAD = "tex_output: orders.tex\ndecimals: [2, 3]\nrecord_rtol: 1.0e-14\nsequences:\n"


def write_case(tmp_path: Path, registry_text: str = HEAD + SEQUENCE + TAIL, order: float = 4.0) -> Path:
    """A registry and a data file holding e = 3 n^-order on n = 1, 2, 4, 8."""
    rows = [{"n": n, "error": 3.0 * n**-order, "kind": "a"} for n in (1, 2, 4, 8)]
    (tmp_path / "data.json").write_text(json.dumps({"rows": rows}))
    registry = tmp_path / "orders.yml"
    registry.write_text(registry_text)
    return registry


def assert_diagnostic_error(message: str, registry: Path, key: str) -> None:
    """A registry error must say what is wrong, where (file and key), the valid form and the fix."""
    assert str(registry.resolve()) in message
    assert f"key:  {key}" in message
    assert "a valid registry looks like" in message and "pairs: [[4, 16]]" in message
    assert "to fix:" in message


def test_a_pure_power_law_gives_its_order_on_any_pair():
    assert apparent_order(3, 5.0 * 3**-6.0, 7, 5.0 * 7**-6.0) == pytest.approx(6.0, abs=1e-12)


def test_halving_is_the_binary_logarithm_of_the_error_ratio():
    assert apparent_order(8, 1.0, 16, 1 / 16) == pytest.approx(4.0, abs=1e-12)


def test_the_bias_is_that_of_the_next_term():
    # e = n^-2 (1 + a n^-2): the apparent order departs from 2 by a n1^-2 (1 - r^-2) / ln r to first order
    a, n = 0.01, np.array([4.0, 8.0, 16.0])
    error = n**-2 * (1 + a * n**-2)
    bias = np.array(successive_orders(n.tolist(), error.tolist())) - 2
    predicted = a * n[:-1] ** -2 * (1 - 0.25) / np.log(2)
    assert bias == pytest.approx(predicted, rel=2e-3)
    assert bias[0] / bias[1] == pytest.approx(4.0, rel=1e-3)


def test_the_order_across_a_span_is_the_log_weighted_mean_of_its_neighbours():
    n, error = [4.0, 6.0, 16.0], [0.3, 0.11, 0.004]
    first, second = successive_orders(n, error)
    mean = (np.log(6 / 4) * first + np.log(16 / 6) * second) / np.log(16 / 4)
    assert apparent_order(4, 0.3, 16, 0.004) == pytest.approx(mean, abs=1e-12)


def test_least_squares_agrees_with_numpy_and_reports_the_standard_error():
    n = [6.0, 8.0, 12.0, 16.0, 24.0]
    error = [3.1e-3, 1.7e-3, 7.4e-4, 4.0e-4, 1.8e-4]
    (slope, intercept), cov = np.polyfit(np.log(n), np.log(error), 1, cov=True)
    fit = least_squares_order(n, error)
    assert fit.order == pytest.approx(-slope, abs=1e-12)
    assert fit.intercept == pytest.approx(intercept, abs=1e-12)
    assert fit.standard_error == pytest.approx(np.sqrt(cov[0, 0]), rel=1e-10)
    assert fit.n == tuple(n)


def test_least_squares_is_the_weighted_mean_of_all_pairwise_orders():
    n, error = [2.0, 3.0, 8.0, 20.0], [0.2, 0.07, 0.012, 0.0011]
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    weights = np.array([np.log(n[j] / n[i]) ** 2 for i, j in pairs])
    orders = np.array([apparent_order(n[i], error[i], n[j], error[j]) for i, j in pairs])
    assert least_squares_order(n, error).order == pytest.approx(weights @ orders / weights.sum(), abs=1e-12)


def test_two_grids_have_no_standard_error():
    fit = least_squares_order([4, 8], [1e-2, 2.5e-3])
    assert fit.order == pytest.approx(2.0) and fit.standard_error is None


@pytest.mark.parametrize(
    ("n", "error", "says"),
    [
        ([4, 8], [1e-3, 0.0], "positive and finite; at fault (n, error): [(8.0, 0.0)]"),
        ([4, 8], [1e-3, -1e-4], "positive and finite"),
        ([4, 4], [1e-3, 1e-4], "repeated"),
        ([4], [1e-3], "at least two grids"),
        ([4, 8, 16], [1e-3, 1e-4], "one error per refinement"),
    ],
)
def test_a_sequence_with_no_order_is_refused(n, error, says):
    with pytest.raises(ValueError, match="successive orders") as err:
        successive_orders(n, error)
    assert says in str(err.value)


def test_resolve_follows_keys_items_and_filters():
    data = {
        "a": {"pairs": [[1, 0.5], [2, 0.25]]},
        "rows": [{"n": 1, "k": "x"}, {"n": 2, "k": "y"}, {"n": 3, "k": "x"}],
    }
    assert resolve(data, "a.pairs[*][1]") == [0.5, 0.25]
    assert resolve(data, "a.pairs[-1][0]") == 2
    assert resolve(data, "rows[*?k=x].n") == [1, 3]
    assert resolve(data, "rows[*?n=2.0&k=y].n") == [2]
    with pytest.raises(KeyError, match="no key 'missing'"):
        resolve(data, "a.missing")
    with pytest.raises(KeyError, match="expects a list"):
        resolve(data, "a[*]")


def test_the_record_holds_errors_orders_fit_and_digest(tmp_path):
    record = build_record(write_case(tmp_path), tmp_path)
    seq = record["sequences"]["demo"]
    assert seq["n"] == [1.0, 2.0, 4.0, 8.0] and seq["error"][0] == 3.0
    assert [s["order"] for s in seq["successive"]] == pytest.approx([4.0] * 3, abs=1e-12)
    assert seq["pairs"][0] == {"from": 2, "to": 8, "order": pytest.approx(4.0, abs=1e-12)}
    assert seq["fit"]["n"] == [2.0, 4.0, 8.0] and seq["fit"]["order"] == pytest.approx(4.0, abs=1e-12)
    assert seq["spans"][0]["lowest"] == pytest.approx(4.0, abs=1e-12)
    assert len(seq["source_sha256"]) == 64


def test_the_tex_defines_each_order_at_each_number_of_decimals(tmp_path):
    registry = write_case(tmp_path, order=3.98765)
    tex = render_tex(build_record(registry, tmp_path), load_registry(registry)["decimals"])
    assert "\\orddef{demo:2-8}{2}{3.99}" in tex and "\\orddef{demo:2-8}{3}{3.988}" in tex
    assert "\\orddef{demo:1-2}{2}{3.99}" in tex
    assert "\\orddef{demo:fit}{3}{3.988}" in tex
    assert "\\orddef{demo:lo:2-8}{2}{3.99}" in tex and "\\orddef{demo:hi:2-8}{2}{3.99}" in tex
    assert "\\ordsedef{demo:fit}" in tex


@pytest.mark.parametrize(
    ("old", "new", "key", "says"),
    [
        ("    fit: [2, 8]\n", "", "sequences.demo.fit", "The key 'fit' is missing"),
        (
            "    fit: [2, 8]\n",
            "    fit: [8, 2]\n",
            "sequences.demo.fit",
            "'fit' must be the first and last",
        ),
        (
            "    pairs: [[2, 8]]\n",
            "    pairs: [2, 8]\n",
            "sequences.demo.pairs",
            "'pairs' must be a list of pairs",
        ),
        ("    pairs: [[2, 8]]\n", "    pairs: [[2, 6]]\n", "sequences.demo.pairs", "There is no grid 6"),
        ("    source: data.json\n", "    source: gone.json\n", "sequences.demo.source", "does not exist"),
        (
            '    error: "rows[*].error"\n',
            '    error: "rows[*].err"\n',
            "sequences.demo.error",
            "no key 'err'",
        ),
        (
            '    error: "rows[*].error"\n',
            '    error: "rows[*].kind"\n',
            "sequences.demo.error",
            "list of numbers",
        ),
        ("decimals: [2, 3]\n", "", "decimals", "The key 'decimals' is missing"),
        ("record_rtol: 1.0e-14\n", "", "record_rtol", "The key 'record_rtol' is missing"),
        ("record_rtol: 1.0e-14", "record_rtol: 0.01", "record_rtol", "'record_rtol' must be a number"),
        ("groups: {}\n", "", "groups", "The key 'groups' is missing"),
        (
            "groups: {}\n",
            "groups: {all: ['nothing-*:fit']}\n",
            "groups.all",
            "No recorded order has the key",
        ),
        ("    expand: {}\n", "", "sequences.demo.expand", "The key 'expand' is missing"),
        (
            "    expand: {}\n",
            "    expand: {p: [0, 1]}\n",
            "sequences.demo.expand.p",
            "is not in the sequence name",
        ),
        (
            "    finest_above: 1.0e-9\n",
            "    finest_above: 10\n",
            "sequences.demo.finest_above",
            "Fewer than two grids have an error above 10",
        ),
        (
            "    spans: [[2, 8]]\n",
            "    spans: [[2, 8]]\n    colour: red\n",
            "sequences.demo.colour",
            "Unknown keys",
        ),
    ],
)
def test_a_wrong_registry_fails_with_what_where_example_and_fix(tmp_path, old, new, key, says):
    text = HEAD + SEQUENCE + TAIL
    assert old in text
    registry = write_case(tmp_path, text.replace(old, new))
    with pytest.raises(RegistryError) as err:
        build_record(registry, tmp_path)
    assert says in str(err.value)
    assert_diagnostic_error(str(err.value), registry, key)


FAMILY = """\
  run-{body}-p{p}:
    description: Body {body}, degree {p}
    produced_by: scripts/demo.py
    source: family.json
    n: "[?body={body}&p={p}].n"
    error: "[?body={body}&p={p}].error"
    pairs: []
    fit: null
    spans: []
    finest_above: 1.0e-7
    expand: {body: {shell: graded shell, sharp: sharp sphere}, p: [0, 1]}
groups:
  shell-finest: ["run-shell-p*:finest"]
"""


def test_one_entry_stands_for_a_family_and_a_group_spans_its_orders(tmp_path):
    runs = [
        {"body": body, "p": p, "n": [8, 4, 16, 32], "error": [c * 8**-q, c * 4**-q, c * 16**-q, 1e-9]}
        for body, c in (("graded shell", 1.0), ("sharp sphere", 2.0))
        for p, q in ((0, 2.0), (1, 4.0))
    ]
    (tmp_path / "family.json").write_text(json.dumps(runs))
    registry = tmp_path / "orders.yml"
    registry.write_text(HEAD + FAMILY)
    record = build_record(registry, tmp_path)
    assert sorted(record["sequences"]) == ["run-sharp-p0", "run-sharp-p1", "run-shell-p0", "run-shell-p1"]
    seq = record["sequences"]["run-sharp-p1"]
    assert seq["description"] == "Body sharp sphere, degree 1"
    assert seq["n"] == [4.0, 8.0, 16.0, 32.0], "the grids are put in increasing order"
    # the grid of 32 is below the floor, so the finest pair is 8 to 16
    assert (seq["finest"]["from"], seq["finest"]["to"]) == (8.0, 16.0)
    assert seq["finest"]["order"] == pytest.approx(4.0, abs=1e-12)
    group = record["groups"]["shell-finest"]
    assert sorted(group["members"]) == ["run-shell-p0:finest", "run-shell-p1:finest"]
    assert (group["lowest"], group["highest"]) == (pytest.approx(2.0), pytest.approx(4.0))
    tex = render_tex(record, [2])
    assert "\\orddef{run-shell-p0:finest}{2}{2.00}" in tex
    assert "\\orddef{shell-finest:lo}{2}{2.00}" in tex and "\\orddef{shell-finest:hi}{2}{4.00}" in tex
    assert "\\ordrangedef{shell-finest}{2}{$2.00$ to $4.00$}" in tex


def test_a_range_whose_ends_print_alike_is_one_number(tmp_path):
    registry = write_case(tmp_path, order=3.98765)
    tex = render_tex(build_record(registry, tmp_path), [2])
    assert "\\ordrangedef{demo:2-8}{2}{$3.99$}" in tex


def test_the_one_row_selector_needs_exactly_one_row():
    rows = [{"k": "x", "v": 1}, {"k": "x", "v": 2}, {"k": "y", "v": 3}]
    assert resolve(rows, "[?k=y].v") == 3
    with pytest.raises(KeyError, match="2 items have 'k=x'"):
        resolve(rows, "[?k=x].v")
    with pytest.raises(KeyError, match="0 items have 'k=z'"):
        resolve(rows, "[?k=z].v")


def test_the_record_check_allows_a_last_digit_and_finds_any_real_change(tmp_path):
    """A rounding difference passes; a changed number, checksum, type, key or length does not."""
    record = json.loads(json.dumps(build_record(write_case(tmp_path), tmp_path)))
    rtol = load_registry(tmp_path / "orders.yml")["record_rtol"]
    order = record["sequences"]["demo"]["successive"][0]["order"]

    def changed(value, *keys):
        other = json.loads(json.dumps(record))
        part = other
        for key in keys[:-1]:
            part = part[key]
        part[keys[-1]] = value
        return other

    where = ("sequences", "demo", "successive", 0, "order")
    assert same_record(record, record, 0.0)
    last_digit = changed(float(np.nextafter(order, np.inf)), *where)
    assert same_record(record, last_digit, rtol)
    assert not same_record(record, last_digit, 0.0)
    for other in (
        changed(order * (1 + 1e-13), *where),
        changed(int(order), *where),
        changed(None, *where),
        changed("0" * 64, "sequences", "demo", "source_sha256"),
        changed(record["sequences"]["demo"]["n"][:-1], "sequences", "demo", "n"),
        changed(record["sequences"]["demo"], "sequences", "another"),
    ):
        assert not same_record(record, other, rtol)


def test_the_stored_record_and_definitions_are_what_the_stored_errors_give():
    """The papers' orders are current: no data file has changed since they were computed."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compute_convergence_orders.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_the_interface_shell_contributions_are_what_the_stored_references_give():
    """The sequences reduced from the 40-digit interface references are current."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "extract_interface_shell_contributions.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
