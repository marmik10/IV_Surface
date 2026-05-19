#how do we need IV surface, cause rather than having one volatility number, we create a surface that shows how the volatility changes with strike price and expiry date
# why are taking only specific dates
# we take a reasonable set to get a clean picture of market volatility

import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional

warnings.filterwarnings("ignore", category=FutureWarning)


LIQUIDITY_FILTERS = {
    "min_open_interest": 10,       # low open interest mean very few people are trading that option, can be weird or outdated or bid ask spread is wide or option value may not reflect true value
    "min_volume": 0,               # its a daily thing, open interest is more stable
    "max_bid_ask_spread_pct": 0.5, # remove the options whose bid - ask is really wide
    "min_mid_price": 0.05,         # remove option with very tiny prices
}

MONEYNESS_BOUNDS = (0.7, 1.3)  #current stock price / strike price
# very far strikes (deep ITM or OTM) are often illiquid and noisy, which can make the IV surface messy, we are trying to keep the strikes near to the market


#Risk Free
def get_risk_free_rate() -> float:  #this function is supposed to give decimal output (float)
    try:
        tbill = yf.Ticker("^IRX") #we are getting the risk-free data, t-bill data
        hist = tbill.history(period="5d") # so like we are taking the 5 day values and than taking the most recent value on that
        if hist.empty:
            raise ValueError("Empty T-bill history")
        rate = float(hist["Close"].iloc[-1]) / 100.0
        print(f"[data] Risk-free rate (^IRX): {rate:.4f} ({rate*100:.2f}%)")
        return rate
    except Exception as e:
        print(f"[data] WARNING: Could not fetch risk-free rate ({e}). Using 5%.")
        return 0.05


# Spot price + dividend yield
def get_spot_and_dividend(ticker: str) -> tuple[float, float]:
    t = yf.Ticker(ticker)
    hist = t.history(period="5d")
    if hist.empty:
        raise ValueError(f"Cannot fetch spot price for {ticker}")
    spot = float(hist["Close"].iloc[-1])
    # Trailing dividend yield from info (fallback to 0)
    info = t.info
    div_yield = info.get("dividendYield", 0.0) or 0.0
    print(f"[data] {ticker} spot={spot:.2f}, div_yield={div_yield:.4f}")
    return spot, div_yield


# Option chain fetcher
#Option chain also called options matrix, its like real time list of all available option contracts of both puts and calls, for any specific security
def fetch_option_chain(
    ticker: str = "SPY",
    max_expiries: int = 8, # we are only taking 8 expires cause if we take more expires that the dataset will be really big, it can be like one date might have multiple strikes
    min_days_to_expiry: int = 7, 
    max_days_to_expiry: int = 365, # so very short term or super long term expiries are ignored
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        expiry, T, option_type, strike, bid, ask, mid, open_interest,
        volume, spot, risk_free_rate, dividend_yield
    """
    t = yf.Ticker(ticker) 
    spot, div_yield = get_spot_and_dividend(ticker) #spot price and divident yield
    r = get_risk_free_rate()
    today = datetime.today().date()

    # Filter expiry dates by DTE window
    all_expiries = t.options  # tuple of "YYYY-MM-DD"
    valid_expiries = []
    for exp_str in all_expiries:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date() #converting into actual date format
        dte = (exp_date - today).days #calculates DTE as in date to expiry
        if min_days_to_expiry <= dte <= max_days_to_expiry: #between 7 and 365 days 
            valid_expiries.append((dte, exp_str)) #storing the valid expiry dates

    valid_expiries.sort() #sorts nearest to farthest
    selected = [e[1] for e in valid_expiries[:max_expiries]]
    print(f"[data] Fetching {len(selected)} expiries for {ticker}: {selected}")

    records = []
    for exp_str in selected:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        T = (exp_date - today).days / 365.0

        try:
            chain = t.option_chain(exp_str)
        except Exception as e:
            print(f"[data] WARNING: Could not fetch chain for {exp_str}: {e}")
            continue

        for opt_type, df in [("call", chain.calls), ("put", chain.puts)]:
            df = df.copy()
            df["expiry"] = exp_str
            df["T"] = T
            df["option_type"] = opt_type
            df["spot"] = spot
            df["risk_free_rate"] = r
            df["dividend_yield"] = div_yield
            records.append(df)

    if not records:
        raise ValueError("No option data fetched — check ticker or network.")

    raw = pd.concat(records, ignore_index=True)
    raw["mid"] = (raw["bid"] + raw["ask"]) / 2.0
    return raw


# Liquidity and sanity filters

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    # Basic sanity
    df = df[df["bid"] > 0].copy() #only option where the bid price is positive
    df = df[df["ask"] > df["bid"]].copy()
    df = df[df["mid"] >= LIQUIDITY_FILTERS["min_mid_price"]].copy() #keeping the options whose mid price is not too tiny

    # Open interest filter
    if "openInterest" in df.columns:
        df = df[df["openInterest"] >= LIQUIDITY_FILTERS["min_open_interest"]].copy()

    # Bid-ask spread filter
    df["spread_pct"] = (df["ask"] - df["bid"]) / df["mid"]
    df = df[df["spread_pct"] <= LIQUIDITY_FILTERS["max_bid_ask_spread_pct"]].copy() #keep the option with enough open interest

    # Moneyness filter
    df["moneyness"] = df["strike"] / df["spot"]
    lo, hi = MONEYNESS_BOUNDS
    df = df[(df["moneyness"] >= lo) & (df["moneyness"] <= hi)].copy()

    # Keep only OTM options (standard practice)
    calls_otm = (df["option_type"] == "call") & (df["strike"] >= df["spot"])
    puts_otm  = (df["option_type"] == "put")  & (df["strike"] <= df["spot"])
    df = df[calls_otm | puts_otm].copy()

    # Remove any T <= 0
    df = df[df["T"] > 0].copy()

    print(f"[data] Filtered: {n0} → {len(df)} options kept")
    return df.reset_index(drop=True)



# Public API
def load_options(
    ticker: str = "SPY",
    max_expiries: int = 8,
    min_dte: int = 7,
    max_dte: int = 365,
) -> pd.DataFrame:
    """
    Main entry point. Returns a clean DataFrame of OTM options ready
    for IV extraction.
    """
    raw = fetch_option_chain(ticker, max_expiries, min_dte, max_dte)
    clean = apply_filters(raw)

    # Standardise column names used downstream
    rename = {
        "strike": "strike",
        "openInterest": "open_interest",
        "impliedVolatility": "yf_iv",  # yfinance's own IV (kept for reference)
    }
    clean = clean.rename(columns={k: v for k, v in rename.items() if k in clean.columns})

    return clean[
        [
            "expiry", "T", "option_type", "strike", "bid", "ask", "mid",
            "open_interest", "spot", "risk_free_rate", "dividend_yield",
            "moneyness",
        ]
        + (["yf_iv"] if "yf_iv" in clean.columns else [])
    ]

if __name__ == "__main__":
    df = load_options("SPY", max_expiries=6)
    print(df.head(10).to_string())
    print(f"\nExpiries: {sorted(df['expiry'].unique())}")
    print(f"Shape: {df.shape}")