from jobagent.evals import main


def test_mock_eval_produces_no_unsupported_claims():
    # The mock copies evidence verbatim, so any unsupported claim means the checker is broken.
    assert main(["--provider", "mock"]) == 0
