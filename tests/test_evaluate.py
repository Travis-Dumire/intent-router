import pytest

from intent_router.evaluate import in_scope_accuracy, oos_recall

OOS_ID = 9


def test_in_scope_accuracy_ignores_oos_examples() -> None:
    true_labels = [1, 2, 3, OOS_ID, OOS_ID]
    predicted_labels = [1, 2, OOS_ID, OOS_ID, 1]

    result = in_scope_accuracy(true_labels, predicted_labels, OOS_ID)

    assert result == pytest.approx(2 / 3)


def test_in_scope_accuracy_all_correct() -> None:
    result = in_scope_accuracy([1, 2, OOS_ID], [1, 2, 5], OOS_ID)

    assert result == 1.0


def test_in_scope_accuracy_raises_when_no_in_scope_examples() -> None:
    with pytest.raises(ValueError):
        in_scope_accuracy([OOS_ID, OOS_ID], [1, OOS_ID], OOS_ID)


def test_oos_recall_ignores_in_scope_examples() -> None:
    true_labels = [1, 2, 3, OOS_ID, OOS_ID]
    predicted_labels = [1, 2, OOS_ID, OOS_ID, 1]

    result = oos_recall(true_labels, predicted_labels, OOS_ID)

    assert result == pytest.approx(1 / 2)


def test_oos_recall_none_flagged() -> None:
    result = oos_recall([1, OOS_ID, OOS_ID], [1, 2, 3], OOS_ID)

    assert result == 0.0


def test_oos_recall_raises_when_no_oos_examples() -> None:
    with pytest.raises(ValueError):
        oos_recall([1, 2], [1, OOS_ID], OOS_ID)


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        in_scope_accuracy([1, 2], [1], OOS_ID)
    with pytest.raises(ValueError):
        oos_recall([1, OOS_ID], [1], OOS_ID)
