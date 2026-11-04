from app.middleware.request_id import _trace_id_from_headers


def test_traceparent_extracts_only_valid_trace_id() -> None:
    headers = [
        (
            b"traceparent",
            b"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        )
    ]

    assert _trace_id_from_headers(headers) == "4bf92f3577b34da6a3ce929d0e0e4736"


def test_traceparent_ignores_invalid_and_zero_identifiers() -> None:
    invalid_headers = [
        [(b"traceparent", b"malformed.trace.identifier")],
        [(b"traceparent", b"\xff")],
        [(b"traceparent", b"00-00000000000000000000000000000000-00f067aa0ba902b7-01")],
        [(b"traceparent", b"00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01")],
    ]

    assert all(_trace_id_from_headers(headers) is None for headers in invalid_headers)
