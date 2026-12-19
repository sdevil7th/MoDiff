"""Upgrade reviews must follow live execution profiles, including retained exceptions."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from scripts import runtime_upgrade_review as review


def test_checked_in_review_matches_resolved_dependencies():
    actual = review.inventory(review.consumers())
    problems = review.validate_review(actual, json.loads(review.REVIEW.read_bytes()))
    assert not problems, "\n".join([*problems, "Inspect python -m scripts.runtime_upgrade_review"])


@pytest.mark.parametrize('change', ['declarationDigest', 'installerDigest', 'lockDigest', 'consumersDigest',
                                    'new-profile', 'old-alias', 'provider', 'missing-retest', 'stale-exception'])
def test_stale_or_incomplete_reviews_fail(change):
    record = json.loads(review.REVIEW.read_bytes())
    current = deepcopy(record)
    old = next(name for name, row in record['profiles'].items() if row['delivery'] == 'historical')
    dev = next(name for name, row in record['profiles'].items() if 'reviewedAgainst' in row)
    if change == 'new-profile':
        current['profiles']['unknown'] = current['profiles'][dev]
    elif change == 'old-alias':
        for snapshot in (current, record):
            snapshot['profiles'][old]['consumers'].append('new-task')
    elif change == 'provider':
        current['profiles'][dev]['spec'] = 'unreviewed'
    elif change == 'missing-retest':
        record['profiles'][dev]['retest'] = ''
    elif change == 'stale-exception':
        for snapshot in (current, record):
            snapshot['lockedBase']['diffusers'] = ['1.0.0']
    else:
        current[change] = 'changed'
    assert review.validate_review(current, record)


@pytest.mark.parametrize('outcome', ['absent', 'deselected', 'skipped', 'xfail', 'passed'])
def test_ci_demands_actual_passing_stable_probes(outcome):
    checks = review.RequiredChecks()
    for name in review.REQUIRED:
        node = f'tests/{name}.py::test_api'
        result = outcome if name == 'test_flux3_tiny_stage_dispatch' else 'passed'
        if result == 'absent':
            continue
        checks.pytest_itemcollected(SimpleNamespace(nodeid=node))
        if result == 'deselected':
            continue
        report = SimpleNamespace(nodeid=node, when='call', passed=result != 'skipped')
        if result == 'xfail':
            report.wasxfail = 'compatibility'
        checks.pytest_runtest_logreport(report)
    manager = SimpleNamespace(get_plugin=lambda name: None)
    session = SimpleNamespace(config=SimpleNamespace(pluginmanager=manager), exitstatus=0)
    checks.pytest_sessionfinish(session, 0)
    assert session.exitstatus == (0 if outcome == 'passed' else 1)
