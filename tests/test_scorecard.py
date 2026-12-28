import pytest

from loops.scorecard import TASKS, summarize


def row(task, **changes):
    values = dict(task=task, gains=[.04, .03, .05], low=.01, high=.07,
                  guard_delta=0., matched=True, held_out=True)
    return dict(values, **changes)


def test_incomplete_card_never_reports_a_release_rate():
    assert len(TASKS) == len(set(TASKS)) == 20
    card = summarize([row(TASKS[0]), row(TASKS[1], low=-.01)])
    assert card["wins"] == 1 and card["missing"] == list(TASKS[2:])
    assert card["rate"] is None
    assert summarize([row(t) for t in TASKS])["rate"] == .9


def test_invalid_or_reused_comparisons_cannot_raise_the_score():
    for changes in (dict(guard_delta=-.02), dict(matched=False), dict(held_out=False),
                    dict(gains=[-.01, .08, .05])):
        assert summarize([row(TASKS[0], **changes)])["wins"] == 0
    for rows in ([row(TASKS[0])]*2, [row("new")], [row(TASKS[0], low=float("nan"))],
                 [row(TASKS[0], gains=[1.])]):
        with pytest.raises(ValueError):
            summarize(rows)


def test_rejected_entries_cannot_be_submitted_again():
    with pytest.raises(ValueError):
        summarize([row(TASKS[0], matched=False), row(TASKS[0])])
    card = summarize([row(t, gains=[.11, .13, .12], high=.2) for t in TASKS])
    assert card["rate"] == 1
