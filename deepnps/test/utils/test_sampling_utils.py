import pytest

from deepnps.utils.sampling_utils import (
    UniqueSamplingError,
    collect_unique_samples,
)


class SequenceSampler:
    def __init__(self, values):
        self.values = list(values)
        self.offset = 0

    def __call__(self, count):
        result = self.values[self.offset : self.offset + count]
        self.offset += count
        return result


def test_collects_requested_number_of_unique_canonical_molecules():
    sampler = SequenceSampler(["C", "C", "not_smiles", "OC", "CO", "CC"])

    samples, stats = collect_unique_samples(
        sample_fn=sampler,
        num_unique=3,
        batch_size=2,
        max_attempts=6,
    )

    assert samples == ["C", "CO", "CC"]
    assert stats == {
        "requested_unique": 3,
        "unique_collected": 3,
        "raw_generated": 6,
        "valid_generated": 5,
        "invalid_generated": 1,
        "duplicate_generated": 2,
        "rounds": 3,
    }


def test_raises_clear_error_when_attempt_limit_is_reached():
    sampler = SequenceSampler(["C", "C", "C"])

    with pytest.raises(UniqueSamplingError, match="collected 1 after 3 raw samples"):
        collect_unique_samples(
            sample_fn=sampler,
            num_unique=2,
            batch_size=2,
            max_attempts=3,
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"num_unique": -1}, "num_unique must be non-negative"),
        ({"num_unique": 1, "batch_size": 0}, "batch_size must be positive"),
        ({"num_unique": 2, "max_attempts": 1}, "max_attempts must be at least num_unique"),
    ],
)
def test_rejects_invalid_limits(kwargs, message):
    with pytest.raises(ValueError, match=message):
        collect_unique_samples(lambda count: ["C"] * count, **kwargs)
