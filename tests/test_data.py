from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

from intent_router.data import get_oos_id, get_texts_and_labels

FAKE_INTENT_NAMES = ["weather", "oos", "timer"]


def make_fake_split(texts: list[str], labels: list[int]) -> Dataset:
    """Build a tiny in-memory split shaped like CLINC150, so tests need no download."""
    features = Features(
        {"text": Value("string"), "intent": ClassLabel(names=FAKE_INTENT_NAMES)}
    )
    return Dataset.from_dict({"text": texts, "intent": labels}, features=features)


def test_get_oos_id_finds_label_by_name() -> None:
    dataset = DatasetDict({"train": make_fake_split(["hi"], [0])})

    assert get_oos_id(dataset) == 1


def test_get_texts_and_labels_returns_plain_lists() -> None:
    split = make_fake_split(["what's the weather", "set a timer"], [0, 2])

    texts, labels = get_texts_and_labels(split)

    assert isinstance(texts, list)
    assert isinstance(labels, list)


def test_get_texts_and_labels_keeps_row_order() -> None:
    split = make_fake_split(
        ["what's the weather", "fix my sink", "set a timer"], [0, 1, 2]
    )

    texts, labels = get_texts_and_labels(split)

    assert texts == ["what's the weather", "fix my sink", "set a timer"]
    assert labels == [0, 1, 2]
