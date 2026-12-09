"""Roll days of Yahoo's continuous futures (ZC=F, ZS=F), used later to drop report events near a roll.

Yahoo switches ZC=F / ZS=F to the next contract around the 15th of each delivery month without
adjusting the price, so the 1-day return on those days mixes two contracts (see README, Known data issues).

  is_near_roll(date, crop)  True if date is within +-2 trading days of the 15th of a delivery month.

Trading days = Monday to Friday. Exchange holidays are ignored: none falls near the 15th
except Martin Luther King Day (third Monday of January), which can widen the January soy window by a day.
"""
import datetime

import numpy as np
import pandas as pd

DELIVERY_MONTHS = {
    "corn": [3, 5, 7, 9, 12],          # Mar, May, Jul, Sep, Dec
    "soy": [1, 3, 5, 7, 8, 9, 11],     # Jan, Mar, May, Jul, Aug, Sep, Nov
}
ROLL_DAY = 15         # Yahoo's roll lands around the 15th of the delivery month
WINDOW = 2            # trading days on either side


def trading_days_apart(day_a, day_b):
    """Number of weekdays you step over going from the earlier day to the later one."""
    earlier, later = min(day_a, day_b), max(day_a, day_b)
    # busday_count counts weekdays in [earlier, later): a weekday 15th to the Monday 2 days later gives 2.
    # A 15th on a weekend counts as 0 days from the next Monday, i.e. that Monday is the roll day.
    return int(np.busday_count(earlier, later))


def is_near_roll(date, crop):
    """True if date is within WINDOW trading days of the 15th of one of the crop's delivery months."""
    day = pd.Timestamp(date).date()
    for month in DELIVERY_MONTHS[crop]:
        roll = datetime.date(day.year, month, ROLL_DAY)
        if trading_days_apart(day, roll) <= WINDOW:
            return True
    return False
