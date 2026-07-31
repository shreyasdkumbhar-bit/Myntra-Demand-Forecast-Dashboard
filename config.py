"""
config.py  -  every weight, threshold and toggle in one place.
Change values here; the logic files read from this. Nothing else to touch.
"""

# ---- FILE HINTS (filename fragments, case-insensitive) ----
PO_HINTS    = ("po", "style")
SALES_HINTS = ("myntra", "sales")
CAT_HINTS   = ("catalog",)   # matches "Catalogue" and "Cataloging"

# ---- INVENTORY ----
SNAP_DAY    = 5     # opening-stock snapshot day each month
GOLIVE_LAG  = 4     # go-live = delivery + this many days

# ---- RECENCY RAMP (recent months weighted heavier) ----
RECENCY_WEIGHTS = [4, 3, 2, 1]   # most recent x4, then 3, 2, then 1 for older

# ---- REORDER SCORE (Phase 1, style level) : 0.5 / 0.5 ----
REORDER_ROS_W  = 0.50    # recency-weighted ROS
REORDER_FREQ_W = 0.50    # reorder frequency (lots since first appearance)

# ---- PERENNIAL (BS/PBS, PO-only) ----
PERENNIAL_WEIGHTS = {
    "po_run_rate": 0.35,
    "cadence":     0.25,
    "po_trend":    0.15,
    "seasonal":    0.15,
    "yoy":         0.10,
}
PERENNIAL_ROS_BAR = 1.5     # TOGGLE: BS/PBS must clear this ROS
PERENNIAL_MONTHS  = 6       # evaluation window

# ---- RISING (NSM/OSM/OLD, PO + sales) ----
RISING_WEIGHTS = {
    "ros":          0.28,
    "sell_through": 0.22,
    "sales_moment": 0.18,
    "po_run_rate":  0.12,
    "po_trend":     0.08,
    "yoy":          0.12,
}
RISING_ROS_BAR = 0.8        # TOGGLE: lower bar for new styles

# ---- CATEGORY ENVELOPE ----
ENVELOPE_WEIGHTS = {
    "c1_trend":   0.50,
    "c4_trend":   0.15,
    "size_trend": 0.35,
}

# ---- PHASE 2 QUANTITY ----
QTY_SALES_W = 0.70          # base run-rate: sales share
QTY_PO_W    = 0.30          # base run-rate: PO share
QTY_BASE_MONTHS = 3         # base window (months, recency-weighted 4-3-2-1)
MOMENTUM_CAP_UP   = 1.5     # combined momentum product cap (upper)
MOMENTUM_CAP_DOWN = 0.6     # combined momentum product cap (lower)
MOM_SMOOTH_UP   = 1.3       # smooth style-momentum bounds (was coarse 1.1/0.9)
MOM_SMOOTH_DOWN = 0.8
STOCKOUT_LIFT_MAX = 1.3     # max lift for supply-constrained (sold-out) styles
SEASONAL_MIN_UNITS = 10     # seasonal applies only if last-year >= this
CAT_MOMENTUM_MIN_STYLES = 5 # leave-one-out only if category has >= this many styles
PO_ONLY_DISCOUNT = 0.5      # down-weight styles ordered but never sold (no demand validation)

# ---- DRR / DOH ----
DRR_RECENT_W = 0.70         # last 3 months
DRR_SEASONAL_W = 0.30       # last-year same month
DOH_REPLENISH_DAYS = 15     # TOGGLE: below = replenish now
DOH_LAGGING_DAYS   = 60     # TOGGLE: above = overstocked / slow

# ---- FOCUS / DATA-INTEGRITY GATES ----
PARETO_CUTOFF = 0.80        # top styles covering this share of volume (per category)
MIN_INSTOCK_MONTHS = 2      # below this, fall back to category rate
REPEATER_MIN_LOTS = 4       # proven repeater vs emerging
PARTIAL_MONTH_RATIO = 0.60  # last month excluded from momentum if < this x prior avg
ROS_CAP = 10.0              # cap ROS to bound sold-out doubling

# ---- HORIZON ----
import datetime as _dt
def _dynamic_horizon(today=None):
    """If today's day < 15: horizon = this month + next. Else: next 2 months."""
    today = today or _dt.date.today()
    start = today.replace(day=1) if today.day < 15 else (today.replace(day=1)+_dt.timedelta(days=32)).replace(day=1)
    m1 = start
    m2 = (start+_dt.timedelta(days=32)).replace(day=1)
    return [m1.strftime("%b %Y"), m2.strftime("%b %Y")], [m1.strftime("%Y-%m"), m2.strftime("%Y-%m")]
FH_MONTHS, FH_PERIODS = _dynamic_horizon()   # recomputed each run from today's date

# ---- CHANNELS / SIZES ----
PO_CHANNELS = {"Myntra SOR": "SOR", "Myntra Mnow": "MNOW"}
APPAREL_SIZES = ["XS", "S", "M", "L", "XL", "XXL", "3XL"]

# ---- LIFECYCLE TAGS ----
PERENNIAL_TAGS = {"BS", "PBS"}
NEW_TAGS = {"NSM", "OSM", "OLD"}

# ---- DARK THEME ----
BURG="#C8324A"; BURG_D="#A32035"; BURG_L="#E0617A"
YEL="#F2C75C"; YEL_D="#D9A93B"
BG="#13131A"; PANEL="#1C1C26"; PANEL2="#24242F"
TXT="#ECECF0"; MUT="#9A9AA8"; LINE="#33333F"
GREEN="#3FB57A"; RED="#E0617A"
PORT = 8080

# ---- PHASE 2 v2: base=last-2-lots + agreement signals (perennial vs rising) ----
QTY_LAST_N_LOTS = 2          # base = avg of last N lots at style x size
QTY_HORIZON_FACTOR = 1.15    # single-lot avg -> 2-month volume; backtested (WAPE 81%, bias -10%)
QTY_CONSERVATIVE = 0.75      # conservative point = base x this (under-order preferred; backtested lowest WAPE 73%)
QTY_CEILING_FACTOR = 1.30    # upper range = base x this (modest upside headroom)
SIGNAL_CLAMP = 0.30          # each direction signal bounded +/- this
RISING_UPSIDE = 0.40         # rising sales_velocity gets extra upside
PERENNIAL_COMBINED_CAP = (0.5, 1.6)
RISING_COMBINED_CAP    = (0.5, 1.7)
SEASONAL_CLAMP = (0.6, 1.4)
SEASONAL_CAT_W = 0.50        # seasonal blend: category vs size
SEASONAL_SIZE_W = 0.50
RECENCY_TAPER_BASE = 0.90    # rising: 0.9^(lots since last appeared)
RECENCY_TAPER_FLOOR = 0.50
CV_RANGE_K_PERENNIAL = 0.50
CV_RANGE_K_RISING = 0.60

# ---- ROS (sell-through %, ros_engine.py) ----
ROS_RECENCY = [5, 4, 3, 3, 2, 2, 1]   # newest month first; older = 1
ROS_CAP_PCT = 100                     # ROS is a percentage, 0-100%
# Bucket rules:
#   total inventory = 0        -> EXCLUDED (re-enters when a new PO lands)
#   sold > delivered           -> 100% + supply_constrained flag + shortfall ratio
#   otherwise                  -> sold / inventory * 100
GAP_DOH_DAYS = 14                     # supply-gap list: Myntra cover below this


# ================= SIGNAL MODEL (backtested, 2 holdout windows) =================
# Composite factor: each signal's percentile rank maps to (1-spread)..(1+spread),
# missing signal -> 1.0 (NEUTRAL, never a penalty). Weighted avg centres on 1.000,
# so base x factor redistributes between styles without changing the total.
#   qty = base x CONSERVATIVE x composite_factor

# ---- HERO (BS/PBS): 0.5 sales / 0.5 PO ----
HERO_SIGNAL_W = {
    "ros":          0.20,   # recency-weighted sell-through %
    "sell_through": 0.20,   # recency-weighted volume
    "sales_slope":  0.10,   # demand trend
    "po_run_rate":  0.20,   # units per month ordered
    "reorder_freq": 0.20,   # HOW OFTEN Myntra reorders it
    "po_trend":     0.10,   # lot-size direction
}
HERO_SPREAD       = 0.50   # +/- around 1.0
HERO_CONSERVATIVE = 0.90     # calibrated: expected total within 2% of actual run rate

# ---- EMERGING / LIQUIDATION (NSM/OSM/OLD) ----
EMERGING_SIGNAL_W = {
    "ros":              0.25,
    "supply_shortfall": 0.15,
    "sell_through":     0.15,
    "sales_slope":      0.15,
    "sales_moment":     0.10,
    "po_run_rate":      0.10,
    "po_trend":         0.10,
}
EMERGING_SPREAD       = 0.75
EMERGING_CONSERVATIVE = 0.90 # raised to match HERO

# YoY dropped: needs 12+ months of sales history; with 9 months every value is
# NaN, so the old 0.12 weight was dead. Re-add once sales history reaches 15 months.


# ---- MULTIPLIER BOUNDS (hard cap: max gain +0.5, max loss -0.5) ----
MULT_MIN = 0.50
MULT_MAX = 1.50

# ---- RANGE from COEFFICIENT OF VARIATION (symmetric, so avg(lo,hi) == qty) ----
# range = qty x (1 +/- CV_RANGE_K x CV)   where CV = std/mean of that style-size's lots
CV_RANGE_K_HERO     = 0.50
CV_RANGE_K_EMERGING = 0.60
CV_MIN = 0.10        # floor so a 1-lot style still shows a sensible band
CV_MAX = 1.00        # cap so a wild style does not produce a meaningless range

# ---- SEASON SOURCE PRIORITY: SOH "New Season" -> PO -> Sales ----
SEASON_PRIORITY = ["SOH", "PO", "SALES"]

# ---- CLIENT-SAFE LABELS (never state "sold more than shipped") ----
LABEL_FULLY_SOLD = "Fully sold"     # was: supply_constrained


# ---- COVER ADJUSTMENT (stock Myntra already holds dampens the reorder) ----
# If Myntra is sitting on cover, they will not reorder much; if they are nearly out,
# they must. Applied on top of the signal multiplier, bounded so it cannot dominate.
COVER_TARGET_DAYS = 45      # cover considered "normal" - no adjustment at this level
COVER_ADJ_MIN     = 0.60    # heavily stocked  -> order less
COVER_ADJ_MAX     = 1.25    # nearly out       -> order more
COVER_MIN_CONF    = 1       # need at least this many months of clean sales to trust cover


# ---- REPLENISHMENT (push list: we hold stock, it is selling, propose shipping it) ----
REPL_TARGET_COVER_DAYS = 30     # ship enough to give Myntra this many days of cover
REPL_MIN_UNITS         = 5      # below this a line is not worth shipping
REPL_MAX_SHARE_OF_SOH  = 0.80   # never propose more than this share of warehouse stock


# ---- REORDER PROBABILITY ----
# Only ~23% of style-sizes are reordered in any 2-month window. The quantity model
# answers "how many IF reordered"; probability turns that into an expected total.
REORDER_PROB_WINDOW = 2      # months per window when measuring the empirical rate
REORDER_PROB_MIN    = 0.05   # floor so a style is never impossible
REORDER_PROB_MAX    = 0.95

# ---- MYNTRA COVER SUBTRACTION ----
# A real replenishment number = demand over the horizon MINUS stock already at Myntra.
HORIZON_DAYS        = 60     # two-month forecast horizon
NEED_BLEND          = 0.60   # weight on demand-minus-stock where inventory is reliable


# ---- CONSTANT-SIGNAL HANDLING ----
# A signal that is flat across a population carries no information but still consumes
# weight, diluting the signals that do discriminate (e.g. ROS is pinned at 100% for
# every fully-sold style). Below this spread it is dropped and its weight redistributed.
SIGNAL_MIN_SPREAD = 0.02     # fraction of rows that must differ from the modal value