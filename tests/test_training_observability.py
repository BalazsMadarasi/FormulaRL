import json

import pytest

from formularl.training_observability import operational_monitor


def test_disabled_without_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "ignored")
    with operational_monitor(True) as monitor, monitor.operation("training"):
        assert monitor.sdk is None


def test_sentry_reports_once_with_filtered_payload(monkeypatch):
    sdk = pytest.importorskip("sentry_sdk")
    from sentry_sdk.transport import Transport

    envelopes = []

    class MemoryTransport(Transport):
        def capture_envelope(self, envelope):
            envelopes.append(envelope)

    initialize = sdk.Client

    def initialize_in_memory(**options):
        return initialize(**options, transport=MemoryTransport)

    monkeypatch.setattr(sdk, "Client", initialize_in_memory)
    monkeypatch.setenv("SENTRY_DSN", "https://example@example.invalid/123")
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "1")
    with (
        pytest.raises(RuntimeError, match="private payload"),
        operational_monitor(True) as monitor,
        monitor.operation("training"),
    ):
        assert monitor.sdk is sdk
        with monitor.operation("evaluation"):
            raise RuntimeError("private payload")

    errors = [event for envelope in envelopes if (event := envelope.get_event())]
    transactions = [
        event for envelope in envelopes if (event := envelope.get_transaction_event())
    ]
    assert len(errors) == 1
    assert errors[0]["tags"] == {"phase": "evaluation"}
    assert "private payload" not in json.dumps(errors[0])
    assert {event["transaction"] for event in transactions} == {
        "formularl.training",
        "formularl.evaluation",
    }
