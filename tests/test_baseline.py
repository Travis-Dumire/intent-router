from intent_router.baseline import predict_intents, train_baseline

WEATHER_ID = 0
BALANCE_ID = 1

TRAIN_TEXTS = [
    "what is the weather",
    "weather forecast today",
    "is it going to rain",
    "what is my balance",
    "check my account balance",
    "how much money do i have",
]
TRAIN_LABELS = [WEATHER_ID, WEATHER_ID, WEATHER_ID, BALANCE_ID, BALANCE_ID, BALANCE_ID]


def test_predict_intents_returns_one_int_per_text() -> None:
    model = train_baseline(TRAIN_TEXTS, TRAIN_LABELS)

    predictions = predict_intents(model, ["weather tomorrow", "my balance", "hello"])

    assert len(predictions) == 3
    assert all(type(label) is int for label in predictions)


def test_predict_intents_picks_obvious_intents() -> None:
    model = train_baseline(TRAIN_TEXTS, TRAIN_LABELS)

    predictions = predict_intents(model, ["weather tomorrow", "my balance"])

    assert predictions == [WEATHER_ID, BALANCE_ID]
