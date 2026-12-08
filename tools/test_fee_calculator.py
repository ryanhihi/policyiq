"""Unit tests for the fee calculator.

The point of moving the arithmetic out of the LLM is that it becomes testable.
This file is that claim made good.
"""

from fee_calculator import compute_overdraft_fees as calc


def f(*a, **kw):
    return calc(*a, **kw)["total_fees"]


def test_single_ordinary_overdraft_not_first_of_month():
    assert f([50.00], is_first_overdraft_of_month=False) == 34.00


def test_first_of_month_is_free():
    assert f([50.00], is_first_overdraft_of_month=True) == 0.00


def test_courtesy_threshold_exactly_ten_is_free():
    # "overdraws by $10 or less" - $10.00 itself is inside the threshold.
    assert f([10.00], is_first_overdraft_of_month=False) == 0.00


def test_one_cent_over_the_threshold_is_charged():
    assert f([10.01], is_first_overdraft_of_month=False) == 34.00


def test_daily_cap_binds_at_three():
    assert f([20.0] * 5, is_first_overdraft_of_month=False) == 102.00


def test_courtesy_items_do_not_consume_the_daily_cap():
    # Five items, one under the threshold. Four chargeable, capped to three.
    assert f([8.00] + [20.0] * 4, is_first_overdraft_of_month=False) == 102.00


def test_the_worked_example_from_the_docstring():
    # 5 items, one by $8, first overdraft of the month, good standing.
    # $8 free -> 4 chargeable -> capped to 3 -> $102 -> one waived -> $68.
    assert f([8.00, 42.50, 19.00, 60.00, 15.00],
             is_first_overdraft_of_month=True) == 68.00


def test_waiver_withheld_when_not_in_good_standing():
    assert f([42.50], is_first_overdraft_of_month=True,
             account_in_good_standing=False) == 34.00


def test_waiver_cannot_push_the_total_negative():
    # First of the month, and the only item was under the threshold.
    assert f([5.00], is_first_overdraft_of_month=True) == 0.00


def test_no_items_is_no_fee():
    assert f([], is_first_overdraft_of_month=True) == 0.00


def test_continuous_fee_starts_on_the_fifth_day():
    assert f([], is_first_overdraft_of_month=False,
             consecutive_business_days_overdrawn=4) == 0.00
    assert f([], is_first_overdraft_of_month=False,
             consecutive_business_days_overdrawn=5) == 15.00


def test_continuous_fee_recurs_every_fifth_day():
    assert f([], is_first_overdraft_of_month=False,
             consecutive_business_days_overdrawn=10) == 30.00


def test_continuous_fee_caps_at_three_charges():
    assert f([], is_first_overdraft_of_month=False,
             consecutive_business_days_overdrawn=40) == 45.00


def test_continuous_and_per_item_fees_both_apply():
    r = calc([42.50], is_first_overdraft_of_month=False,
             consecutive_business_days_overdrawn=5)
    assert r["overdraft_fees"] == 34.00
    assert r["continuous_overdraft_fees"] == 15.00
    assert r["total_fees"] == 49.00


def test_breakdown_cites_the_rules_it_applied():
    r = calc([8.00] + [20.0] * 4, is_first_overdraft_of_month=True)
    joined = " ".join(r["breakdown"])
    assert "4.1" in joined   # courtesy threshold
    assert "4.3" in joined   # daily cap
    assert "4.4" in joined   # monthly waiver


def test_counts_reconcile_with_the_items_submitted():
    r = calc([8.00] + [20.0] * 4, is_first_overdraft_of_month=True)
    assert r["items_submitted"] == 5
    assert r["items_below_courtesy_threshold"] == 1
    assert r["items_waived"] == 1
    assert r["items_billed"] == 2
    assert r["items_billed"] * 34.00 == r["overdraft_fees"]
