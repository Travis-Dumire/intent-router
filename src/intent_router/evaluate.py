"""Score a model's predictions with in-scope accuracy and out-of-scope recall."""


def check_same_length(true_labels: list[int], predicted_labels: list[int]) -> None:
    """Raise ValueError if the two label lists have different lengths."""
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length")


def in_scope_accuracy(
    true_labels: list[int], predicted_labels: list[int], oos_id: int
) -> float:
    """Return the share of in-scope examples predicted with the correct intent."""
    check_same_length(true_labels, predicted_labels)

    in_scope_total = 0
    in_scope_correct = 0
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        if true_label == oos_id:
            continue
        in_scope_total += 1
        if predicted_label == true_label:
            in_scope_correct += 1

    if in_scope_total == 0:
        raise ValueError("no in-scope examples to score")
    return in_scope_correct / in_scope_total


def oos_recall(
    true_labels: list[int], predicted_labels: list[int], oos_id: int
) -> float:
    """Return the share of out-of-scope examples predicted as out-of-scope."""
    check_same_length(true_labels, predicted_labels)

    oos_total = 0
    oos_flagged = 0
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        if true_label != oos_id:
            continue
        oos_total += 1
        if predicted_label == oos_id:
            oos_flagged += 1

    if oos_total == 0:
        raise ValueError("no out-of-scope examples to score")
    return oos_flagged / oos_total
