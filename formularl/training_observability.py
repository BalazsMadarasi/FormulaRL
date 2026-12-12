"""Opt-in operational reporting for the parent training process."""

import os
from contextlib import contextmanager, nullcontext
from typing import Any


def _safe_error(event: dict, _hint: dict) -> dict:
    exceptions = []
    for exception in event.get("exception", {}).get("values", []):
        frames = [
            {
                "filename": frame["module"].replace(".", "/") + ".py",
                **{
                    key: frame[key]
                    for key in ("module", "function", "lineno")
                    if key in frame
                },
            }
            for frame in exception.get("stacktrace", {}).get("frames", [])
            if frame.get("module", "").startswith(
                ("formularl.", "scripts.", "stable_baselines3.")
            )
        ]
        exceptions.append(
            {
                "type": exception.get("type", "Exception"),
                "value": "FormulaRL operation failed",
                "stacktrace": {"frames": frames},
            }
        )
    return {
        "event_id": event["event_id"],
        "timestamp": event["timestamp"],
        "platform": "python",
        "level": "error",
        "tags": {"phase": event.get("tags", {}).get("phase", "training")},
        "exception": {"values": exceptions},
    }


def _safe_transaction(event: dict, _hint: dict) -> dict:
    trace = event.get("contexts", {}).get("trace", {})
    return {
        **{
            key: event[key]
            for key in (
                "event_id",
                "timestamp",
                "start_timestamp",
                "transaction",
                "type",
            )
            if key in event
        },
        "platform": "python",
        "contexts": {
            "trace": {
                key: trace[key]
                for key in ("trace_id", "span_id", "op", "status")
                if key in trace
            }
        },
        "spans": [],
    }


class OperationalMonitor:
    """Track a failing phase and emit at most one exception per invocation."""

    def __init__(self, sdk: Any = None) -> None:
        self.sdk = sdk
        self.phase = "initialization"

    @contextmanager
    def operation(self, phase: str):
        previous, self.phase = self.phase, phase
        transaction = (
            self.sdk.start_transaction(name=f"formularl.{phase}", op="rl")
            if self.sdk is not None
            else nullcontext()
        )
        with transaction:
            yield
        self.phase = previous


@contextmanager
def operational_monitor(enabled: bool):
    dsn = os.environ.get("SENTRY_DSN") if enabled else None
    if not dsn:
        yield OperationalMonitor()
        return

    try:
        import sentry_sdk
    except ImportError as error:
        raise RuntimeError(
            "Install the project's sentry extra to enable monitoring."
        ) from error

    rate = float(os.environ.get("SENTRY_TRACES_SAMPLE_RATE", "0"))
    if not 0 <= rate <= 1:
        raise ValueError("SENTRY_TRACES_SAMPLE_RATE must be in [0, 1].")
    monitor = OperationalMonitor(sentry_sdk)
    client = sentry_sdk.Client(
        dsn=dsn,
        traces_sample_rate=rate,
        default_integrations=False,
        auto_enabling_integrations=False,
        auto_session_tracking=False,
        send_client_reports=False,
        data_collection={
            "user_info": False,
            "frame_context_lines": 0,
            "stack_frame_variables": False,
            "gen_ai": {"inputs": False, "outputs": False},
        },
        spotlight=False,
        before_send=_safe_error,
        before_send_transaction=_safe_transaction,
    )
    try:
        with sentry_sdk.isolation_scope() as scope:
            scope.set_client(client)
            try:
                yield monitor
            except Exception as error:
                with sentry_sdk.new_scope() as error_scope:
                    error_scope.set_tag("phase", monitor.phase)
                    sentry_sdk.capture_exception(error)
                raise
    finally:
        client.close()
