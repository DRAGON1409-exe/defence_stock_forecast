import yfinance as yf
import pandas as panda
import matplotlib.pyplot as graphtool
from sklearn.linear_model import LinearRegression
import numpy

#Main Menu + User Input

stocks = {
    "LMT" : "Lockheed Martin",
    "NOC" : "Northrop Grumman",
    "RTX" : "RTX Corporation",
    "GD" : "General Dynamics",
    "BA" : "Boeing",
}
for stock, name in stocks.items():
    print(f" {stock} - {name}")
enterbox = input("Enter a defence stock from above :  ").upper()

while(enterbox not in stocks):
    print("!!!INVALID ENTRY, PLEASE CHOOSE AN OPTION FROM THE LIST!!!")
    enterbox = input("Enter a defence stock from above :  ").upper()

#Extra parameters
period_in = input("History period (e.g., 6mo, 1y, 2y) [default 1y] : ").strip()
period = period_in if period_in else "1y"



#Fetch data using yfinance

print(f"Fetching {period} data for {enterbox} ({stocks[enterbox]})...\n")
try:
    data = yf.download(enterbox, period = period, auto_adjust = True, progress = False)
except Exception as e:
    print("Download failed:", e)
    exit()

if data is None or data.empty:
    print("Error: No data found. Try again later.")
    exit()

#Indicators

data['SMA20'] = data['Close'].rolling(window = 20).mean()
data['SMA50'] = data['Close'].rolling(window = 50).mean()

#Graph plotting using matplot

graphtool.figure(figsize = (10, 5), facecolor = "black")
ax = graphtool.gca()
ax.set_facecolor("black")

graphtool.plot(data['Close'], color = "white", label = "Closing Price")

graphtool.plot(data['SMA20'], color = "purple", linewidth = 1, label = "SMA 20")
graphtool.plot(data['SMA50'], color = "blue", linewidth = 1, label = "SMA 50")

graphtool.title(f"{enterbox} - Closing Price ({period})", color = "white")
graphtool.xlabel("Date", color = "white")
graphtool.ylabel("Price (USD)", color = "white")

ax.tick_params(colors = "white")
for spine in ax.spines.values():
    spine.set_color("white")

legend = graphtool.legend()
for text in legend.get_texts():
    text.set_color("white")
legend.get_frame().set_facecolor("black")
legend.get_frame().set_edgecolor("white")

graphtool.grid(color = "gray", linestyle = "--", alpha = 0.5)
graphtool.tight_layout()
graphtool.savefig(f"{enterbox}_price.png", facecolor = "black")
graphtool.show()

#Forecasting user prompt

predict  = input(f"Would you like a prediction of a chosen range? (y/n) : ").lower()
if predict != "y":
    exit()

horizon_in = input("Forecast horizon in days [default 7] : ").strip()
horizon = int(horizon_in) if horizon_in.isdigit() else 7

biz_only_in = input("Use business days for forecast? (y/n) [default y] : ").strip()
biz_only = 'n' if biz_only_in == 'n' else 'y'

#Regression Data preperation

data = data.reset_index()
data['Date_ordinal'] = panda.to_datetime(data['Date']).map(panda.Timestamp.toordinal)

train_rows = 30 if len(data) >= 30 else len(data)
recent = data[-train_rows:]
X = recent['Date_ordinal'].values.reshape(-1, 1)
y = recent['Close'].values

#ML model training using Linear Regression

model = LinearRegression()
model.fit(X, y)

#Predict using future date range

last_date = recent['Date'].max()

if biz_only == 'y':
    biz_dates = panda.bdate_range(start = last_date + panda.Timedelta(days = 1), periods = horizon)
    future_dates = list(biz_dates.to_pydatetime())
else:
    future_dates = [last_date + panda.Timedelta(days = i) for i in range(1, horizon + 1)]

future_ordinals = [d.toordinal() for d in future_dates]
future_prediction = model.predict(numpy.array(future_ordinals).reshape(-1, 1))

#Forecast graph plotting using Matlib

graphtool.figure(figsize = (10, 5), facecolor = "black")
ax2 = graphtool.gca()
ax2.set_facecolor("black")

graphtool.plot(recent['Date'], recent['Close'], color = "white", label = f"Last {train_rows} Days")

exdates = [recent['Date'].iloc[-1]] + future_dates
expreds = [recent['Close'].iloc[-1]] + list(future_prediction)
graphtool.plot(exdates, expreds, linestyle = "--", color = "red", label = f"{horizon}-Day Forecast")

graphtool.title(f"{enterbox} - {horizon}-Day Price Forecast", color = "white")
graphtool.xlabel("Date", color = "white")
graphtool.ylabel("Price (USD)", color = "white")
ax2.tick_params(colors = "white")

for spine in ax2.spines.values():
    spine.set_color("white")

legend2 = graphtool.legend()
for text in legend2.get_texts():
    text.set_color("black")
legend2.get_frame().set_facecolor("black")
legend2.get_frame().set_edgecolor("white")

graphtool.grid(color = "gray", linestyle = "--", alpha = 0.5)

lookback = 40 if train_rows >= 40 else train_rows
left = recent['Date'].iloc[-lookback]
graphtool.xlim(left, future_dates[-1])

y_recent_min = numpy.min(recent['Close'].values[-lookback:])
y_recent_max = numpy.max(recent['Close'].values[-lookback:])
y_future_min = numpy.min(future_prediction)
y_future_max = numpy.max(future_prediction)
pad = max(5, (y_recent_max - y_recent_min) * 0.05)  # 5 units or 5%

y_min = min(y_recent_min, y_future_min) - pad
y_max = max(y_recent_max, y_future_max) + pad
graphtool.ylim(y_min, y_max)

graphtool.tight_layout()
graphtool.savefig(f"{enterbox}_forecast.png", facecolor = "black")
graphtool.show()

#Console table of predictions

print(f"\nPredicted next {horizon} days : ")
print("-" * 32)
print(f"{'Date' : <12} | {'Predicted($)' : >14}")
print("-" * 32)
for d, p in zip(future_dates, future_prediction):
    print(f"{str(d.date()):<12} | ${p.item():>14.2f}")
print("-" * 32)

#CSV saved predictions

out = panda.DataFrame({
    "date" : [d.date() for d in future_dates],
    "predicted_close" : [p.item() for p in future_prediction]
})
csv_filename = f"{enterbox}_forecast.csv"
out.to_csv(csv_filename, index = False)
print(f"\nSaved forecast to {csv_filename}")
