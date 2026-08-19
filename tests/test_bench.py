def test_latency_summary_reports_distribution_not_a_single_timing():
    from adamantium.bench import summarize

    result = summarize([9.0, 2.0, 4.0, 3.0, 8.0])

    assert result["samples"] == 5
    assert result["median_ms"] == 4.0
    assert result["min_ms"] == 2.0
    assert result["p95_ms"] > result["median_ms"]
