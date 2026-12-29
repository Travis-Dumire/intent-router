"""Load CLINC150 and turn its splits into plain lists for models and the eval harness."""

from datasets import Dataset, DatasetDict, load_dataset

DATASET_NAME = "clinc/clinc_oos"
DATASET_CONFIG = "plus"
OOS_INTENT_NAME = "oos"


def load_clinc150() -> DatasetDict:
    """Load the CLINC150 plus config with its train, validation, and test splits."""
    return load_dataset(DATASET_NAME, DATASET_CONFIG)


def get_oos_id(dataset: DatasetDict) -> int:
    """Return the label ID of the out-of-scope intent, looked up by name."""
    labels = dataset["train"].features["intent"]
    return labels.str2int(OOS_INTENT_NAME)


def get_texts_and_labels(split: Dataset) -> tuple[list[str], list[int]]:
    """Return a split's texts and intent label IDs as two plain lists, in row order."""
    return list(split["text"]), list(split["intent"])
