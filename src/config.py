"""Every choice and assumption in one place."""
STORE = "CA_1"
SEED = 7

# Backtest: the last 4 blocks of 28 days, each forecast only from earlier days
HORIZON = 28
FOLDS = 4
TRAIN_DAYS = 365          # history given to the statistical methods
ML_TRAIN_DAYS = 365       # rows given to the machine learning model
ITEMS_PER_PATTERN = 50    # sample used for the error comparison
SHOWCASE_PER_PATTERN = 2  # items shown on the page

# Inventory simulation: the last year is held out; rules see only earlier days
SIM_DAYS = 365
STATS_DAYS = 365          # history used to calculate the rules

# ASSUMPTIONS: M5 has no lead times, stock levels or service targets
LEAD_TIMES = [3, 7, 14, 21]              # average days from order to delivery
LEAD_TIME_CV = 0.25                      # lead time std / mean
SERVICE_LEVELS = [0.80, 0.90, 0.95, 0.98, 0.99]
ORDER_DAYS = 14                          # each order covers about 14 days of demand
COVER_DAYS = 7                           # fixed-cover rule: extra days held as safety
LEAD_TIME_DRAWS = 20                     # simulation repeats with random lead times
PATH_DAYS = 120                          # days of stock history shown on the page
