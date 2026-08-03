import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create charts folder if it doesn't exist
os.makedirs("charts", exist_ok=True)

# Load datasets
sentiment = pd.read_csv("data/fear_greed_index.csv")
trades = pd.read_excel("data/historical_data.xlsx")

# Dataset information
print("Sentiment:", sentiment.shape)
print("Trades:", trades.shape)

print("\nMissing Values")
print(sentiment.isnull().sum())
print(trades.isnull().sum())

print("\nDuplicates")
print(sentiment.duplicated().sum())
print(trades.duplicated().sum())

# Convert dates
sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.date
trades["Date"] = pd.to_datetime(trades["Timestamp"], unit="ms").dt.date

# Merge datasets
merged = trades.merge(
    sentiment,
    left_on="Date",
    right_on="date",
    how="left"
)
print("\nColumns in merged dataset:")
print(merged.columns.tolist())
# Win/Loss column
merged["Win"] = merged["Closed PnL"] > 0

# PnL Summary
print("\nPnL Summary")
print(
    merged.groupby("classification")["Closed PnL"]
    .agg(["mean", "sum", "count"])
)
# Average Trade Size
print("\nAverage Trade Size (USD)")
avg_trade_size = merged.groupby("classification")["Size USD"].mean()
print(avg_trade_size)

# Win Rate
print("\nWin Rate (%)")
print(
    merged.groupby("classification")["Win"]
    .mean() * 100
)

# Boxplot
plt.figure(figsize=(8,5))
sns.boxplot(
    data=merged,
    x="classification",
    y="Closed PnL"
)
plt.xticks(rotation=30)
plt.title("Closed PnL by Market Sentiment")
plt.tight_layout()
plt.savefig("charts/pnl_boxplot.png", dpi=300)
plt.show()

print("\nChart saved successfully in charts/pnl_boxplot.png")
# -----------------------------
# Trades Per Day
# -----------------------------
trades_per_day = merged.groupby("Date").size().reset_index(name="Trades")

print("\nTrades Per Day")
print(trades_per_day.head())

plt.figure(figsize=(12,5))
plt.plot(trades_per_day["Date"], trades_per_day["Trades"])
plt.title("Number of Trades Per Day")
plt.xlabel("Date")
plt.ylabel("Number of Trades")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/trades_per_day.png", dpi=300)
plt.show()

# -----------------------------
# Long vs Short Ratio
# -----------------------------
print("\nLong vs Short Ratio")
print(merged["Side"].value_counts())

plt.figure(figsize=(6,6))
merged["Side"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)
plt.ylabel("")
plt.title("Long vs Short Ratio")
plt.savefig("charts/long_short_ratio.png", dpi=300)
plt.show()

# -----------------------------
# Win Rate Chart
# -----------------------------
win_rate = merged.groupby("classification")["Win"].mean() * 100

plt.figure(figsize=(7,5))
win_rate.plot(kind="bar")
plt.title("Win Rate by Market Sentiment")
plt.ylabel("Win Rate (%)")
plt.tight_layout()
plt.savefig("charts/win_rate.png", dpi=300)
plt.show()

# -----------------------------
# Daily PnL Per Trader
# -----------------------------
daily_pnl = merged.groupby(["Date","Account"])["Closed PnL"].sum().reset_index()

print("\nDaily PnL Per Trader")
print(daily_pnl.head())

# -----------------------------
# Frequent vs Infrequent Traders
# -----------------------------
trade_counts = merged.groupby("Account").size().reset_index(name="Trade Count")

median_trade = trade_counts["Trade Count"].median()

trade_counts["Trader Type"] = trade_counts["Trade Count"].apply(
    lambda x: "Frequent" if x >= median_trade else "Infrequent"
)

print("\nTrader Segments")
print(trade_counts["Trader Type"].value_counts())

# -----------------------------
# Consistent Winners
# -----------------------------
account_win = merged.groupby("Account")["Win"].mean().reset_index()

account_win["Category"] = account_win["Win"].apply(
    lambda x: "Consistent Winner" if x >= 0.60 else "Inconsistent"
)

print("\nTrader Categories")
print(account_win["Category"].value_counts())