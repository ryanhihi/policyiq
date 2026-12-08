"""Deterministic overdraft fee calculation for Meridian Harbor Bank.

WHY THIS IS A TOOL AND NOT RETRIEVAL
------------------------------------
Retrieval can find the overdraft rules. It cannot reliably apply them.

Answering "I had five items overdraw me on Tuesday, one by $8, and this is my
first overdraft this month" requires four interacting rules from two different
documents:

    1. items overdrawing by $10.00 or less are never charged  (Agreement 4.1)
    2. at most 3 overdraft fees per business day               (Agreement 4.3)
    3. the first fee of a calendar month is waived             (Agreement 4.4)
    4. the fee amount itself                                   (Fee Schedule)

An LLM asked to do that arithmetic over retrieved text gets it wrong often
enough to matter, and when it is wrong it is wrong confidently and in dollars.
So the rules live here, in code, where they are testable and auditable, and
the knowledge base is left to do what it is good at: finding and citing the
policy text that explains the answer.

The split is the point: retrieval for what the policy SAYS, a tool for what
the policy COMPUTES.

A second split, one level down: the rules live in a plain function
(`compute_overdraft_fees`) and the @tool-decorated `calculate_overdraft_fees`
is a thin adapter over it. The decorator wraps its return value in a
ToolResponse, so testing the decorated function means unwrapping ADK plumbing
on every assertion. Keeping the rules in a plain function means
test_fee_calculator.py tests the rules and nothing else.

All fee amounts below are transcribed from corpus/02-fee-schedule.txt and the
rule numbers above. Changing a fee means changing one constant here and one
line in the corpus.
"""

from ibm_watsonx_orchestrate.agent_builder.tools import ToolPermission, tool

# --- transcribed from the published Fee Schedule, effective 2026-03-01 -------
OVERDRAFT_FEE = 34.00       # per item paid into overdraft
COURTESY_THRESHOLD = 10.00  # items overdrawing by this much or less are free
DAILY_FEE_CAP = 3           # max overdraft fees per account per business day
MONTHLY_WAIVED_FEES = 1     # first fee of a calendar month, if in good standing
CONTINUOUS_FEE = 15.00      # charged every 5th consecutive day overdrawn
CONTINUOUS_FEE_MAX = 3      # per overdraft episode
SCHEDULE_VERSION = "2026-03-01"


def compute_overdraft_fees(
    overdraft_amounts: list[float],
    is_first_overdraft_of_month: bool,
    account_in_good_standing: bool = True,
    consecutive_business_days_overdrawn: int = 0,
) -> dict:
    """Apply the four overdraft rules, in order. Pure function, no ADK.

    Args:
        overdraft_amounts: How much each item overdrew the account, in dollars,
            one entry per item, all from the same business day. For example
            [8.00, 42.50, 19.00] is three items, the first of which overdrew
            the account by $8.
        is_first_overdraft_of_month: True if this is the customer's first
            overdraft in the current calendar month. Ask the customer if you
            do not know; do not assume.
        account_in_good_standing: True unless the account has been overdrawn
            more than five consecutive business days in the past 12 months.
            The monthly waiver only applies to accounts in good standing.
        consecutive_business_days_overdrawn: How many consecutive business days
            the account has now been overdrawn. 0 if it is not currently
            overdrawn or this is day one.

    Returns:
        A breakdown with the total owed, the per-rule working, and the fee
        schedule version the amounts came from.
    """
    breakdown: list[str] = []

    # Rule 1 - courtesy threshold, applied per item before anything else.
    chargeable = [a for a in overdraft_amounts if a > COURTESY_THRESHOLD]
    free = len(overdraft_amounts) - len(chargeable)
    if free:
        breakdown.append(
            f"{free} item(s) overdrew by ${COURTESY_THRESHOLD:.2f} or less - "
            f"no fee (courtesy threshold, Agreement 4.1)"
        )

    # Rule 2 - daily cap.
    billed = min(len(chargeable), DAILY_FEE_CAP)
    if len(chargeable) > DAILY_FEE_CAP:
        breakdown.append(
            f"{len(chargeable)} chargeable item(s), capped at {DAILY_FEE_CAP} "
            f"per business day (Agreement 4.3)"
        )
    gross = billed * OVERDRAFT_FEE
    if billed:
        breakdown.append(
            f"{billed} x ${OVERDRAFT_FEE:.2f} overdraft fee = ${gross:.2f}"
        )

    # Rule 3 - monthly waiver, applied after the cap, never below zero.
    waived_count = 0
    if is_first_overdraft_of_month and account_in_good_standing and billed:
        waived_count = min(MONTHLY_WAIVED_FEES, billed)
        breakdown.append(
            f"first fee of the calendar month waived "
            f"(-${waived_count * OVERDRAFT_FEE:.2f}, Agreement 4.4)"
        )
    elif is_first_overdraft_of_month and not account_in_good_standing:
        breakdown.append(
            "monthly waiver not applied - account is not in good standing "
            "(Agreement 4.4)"
        )
    overdraft_total = (billed - waived_count) * OVERDRAFT_FEE

    # Rule 4 - continuous overdraft, a separate charge from the per-item fee.
    continuous_count = min(
        consecutive_business_days_overdrawn // 5, CONTINUOUS_FEE_MAX
    )
    continuous_total = continuous_count * CONTINUOUS_FEE
    if continuous_count:
        breakdown.append(
            f"{continuous_count} x ${CONTINUOUS_FEE:.2f} continuous-overdraft "
            f"fee after {consecutive_business_days_overdrawn} consecutive days "
            f"overdrawn (Agreement 4.6)"
        )

    total = overdraft_total + continuous_total

    return {
        "total_fees": round(total, 2),
        "overdraft_fees": round(overdraft_total, 2),
        "continuous_overdraft_fees": round(continuous_total, 2),
        "items_submitted": len(overdraft_amounts),
        "items_below_courtesy_threshold": free,
        "items_billed": billed - waived_count,
        "items_waived": waived_count,
        "breakdown": breakdown,
        "fee_schedule_version": SCHEDULE_VERSION,
    }


@tool(permission=ToolPermission.READ_ONLY)
def calculate_overdraft_fees(
    overdraft_amounts: list[float],
    is_first_overdraft_of_month: bool,
    account_in_good_standing: bool = True,
    consecutive_business_days_overdrawn: int = 0,
) -> dict:
    """Calculate the exact overdraft fees owed on a Meridian Harbor Bank account.

    Use this whenever the customer asks what they will be or were charged for
    overdrafts, or asks you to add up overdraft fees. Do not do this arithmetic
    yourself - the courtesy threshold, the daily cap and the monthly waiver
    interact, and this applies them in the right order.

    Args:
        overdraft_amounts: How much each item overdrew the account, in dollars,
            one entry per item, all from the same business day. For example
            [8.00, 42.50, 19.00] is three items, the first of which overdrew
            the account by $8.
        is_first_overdraft_of_month: True if this is the customer's first
            overdraft in the current calendar month. Ask the customer if you
            do not know; do not assume.
        account_in_good_standing: True unless the account has been overdrawn
            more than five consecutive business days in the past 12 months.
            The monthly waiver only applies to accounts in good standing.
        consecutive_business_days_overdrawn: How many consecutive business days
            the account has now been overdrawn. 0 if it is not currently
            overdrawn or this is day one.

    Returns:
        A breakdown with the total owed, the per-rule working, and the fee
        schedule version the amounts came from.
    """
    return compute_overdraft_fees(
        overdraft_amounts=overdraft_amounts,
        is_first_overdraft_of_month=is_first_overdraft_of_month,
        account_in_good_standing=account_in_good_standing,
        consecutive_business_days_overdrawn=consecutive_business_days_overdrawn,
    )
