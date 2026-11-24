import pytest

from ml.validation.splits import chronological_window_slices


@pytest.mark.unit
class TestChronologicalWindowSlices:
    def test_contiguous_non_overlapping_full_coverage(self):
        s = chronological_window_slices(n_rows=1000, seq_length=16)
        assert s.train == (0, 700)
        assert s.val == (700, 800)
        assert s.test == (800, 1000)
        # ordered in time, contiguous, no gaps, no overlaps
        assert s.train[1] == s.val[0]
        assert s.val[1] == s.test[0]

    def test_slices_longer_than_seq_length(self):
        s = chronological_window_slices(n_rows=1000, seq_length=16)
        for lo, hi in (s.train, s.val, s.test):
            assert hi - lo > 16

    def test_windows_never_cross_boundaries(self):
        # A window dataset built on a slice [lo, hi) touches rows only within
        # [lo, hi): max touched row is hi-1 (window i = len-sqlen-1 uses rows
        # up to i + sqlen = len-1). Verify on a synthetic window builder.
        seq_length = 16
        s = chronological_window_slices(n_rows=500, seq_length=seq_length)

        def touched_rows(lo, hi):
            n_windows = (hi - lo) - seq_length
            rows = set()
            for i in range(n_windows):
                rows.update(range(lo + i, lo + i + seq_length + 1))  # + target row
            return rows

        train_rows = touched_rows(*s.train)
        val_rows = touched_rows(*s.val)
        test_rows = touched_rows(*s.test)
        assert train_rows.isdisjoint(val_rows)
        assert val_rows.isdisjoint(test_rows)
        assert train_rows.isdisjoint(test_rows)

    def test_test_fraction_default_20_percent(self):
        s = chronological_window_slices(n_rows=10000, seq_length=32)
        assert (s.test[1] - s.test[0]) == 2000

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=0, seq_length=16)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=0)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=16, train_frac=1.0)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=16, train_frac=0.9, val_frac=0.2)
        # too few rows to populate every slice beyond seq_length
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=50, seq_length=40)
