import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dates = pd.date_range(start='2015-01-01', end='2023-12-01', freq='MS')

np.random.seed(42)

seasonal_pattern = 5 + 0.3 * np.sin(2 * np.pi * dates.month / 12)

covid_spike = np.where(
    (dates >= '2020-04-01') & (dates <= '2020-09-01'),
    np.linspace(8, 6, len(dates)),
    0
)

noise = np.random.normal(0, 0.2, len(dates))

unemployment_rate = seasonal_pattern + covid_spike + noise

data = pd.DataFrame({
    "Date": dates,
    "Unemployment_Rate": unemployment_rate
})

data["Unemployment_Rate"] = data["Unemployment_Rate"].round(2)
data.dropna(inplace=True)

print("\nFirst 5 Rows:")
print(data.head())

print("\nSummary Statistics:")
print(data["Unemployment_Rate"].describe())

print("\nMissing Values:")
print(data.isnull().sum())

plt.figure()
plt.plot(data["Date"], data["Unemployment_Rate"])
plt.title("Unemployment Rate Trend (2015–2023)")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.show()

covid_period = data[
    (data["Date"] >= "2020-01-01") &
    (data["Date"] <= "2021-12-01")
]

plt.figure()
plt.plot(covid_period["Date"], covid_period["Unemployment_Rate"])
plt.title("Unemployment Rate During Covid-19 (2020–2021)")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.show()

data["Month"] = data["Date"].dt.month
monthly_avg = data.groupby("Month")["Unemployment_Rate"].mean()

plt.figure()
plt.plot(monthly_avg.index, monthly_avg.values)
plt.title("Average Unemployment Rate by Month")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.show()

print("\nMonthly Average Unemployment Rate:")
print(monthly_avg)


pre_covid_avg = data[data["Date"] < "2020-01-01"]["Unemployment_Rate"].mean()
covid_avg = data[
    (data["Date"] >= "2020-01-01") &
    (data["Date"] <= "2021-12-01")
]["Unemployment_Rate"].mean()

print("\nAverage Unemployment Rate Before Covid:", round(pre_covid_avg, 2))
print("Average Unemployment Rate During Covid:", round(covid_avg, 2))

