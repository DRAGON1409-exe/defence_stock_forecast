import streamlit as st
import yfinance as yf
import pandas as panda
import matplotlib.pyplot as graphtool
from sklearn.linear_model import LinearRegression
import numpy

st.set_page_config(page_title="Defence Stock Forecast", page_icon="📈", layout="wide")
st.title("Defence Stock Forecast")

stocks = {
    "LMT" : "Lockheed Martin",
    "NOC" : "Northrop Grumman",
    "RTX" : "RTX Corporation",
    "GD" :  "General Dynamics",
    "BA" :  "Boeing",
}

st.write("Available Defence Stocks:")
st.write(", ".join([f"{short} — {long}" for short, long in stocks.items()]))

enterbox = st.selectbox("Choose a defence stock:", list(stocks.keys()), index=0)
unit = st.selectbox("History unit", ["Days", "Months", "Years"], index=1)

if unit == "Days":
    quantity = st.selectbox("How many days?", list(range(1, 31)), index=6)   # default 7 days
    period = f"{quantity}d"
elif unit == "Months":
    quantity = st.selectbox("How many months?", list(range(1, 12)), index=5) # default 6 months
    period = f"{quantity}mo"
else:  # Years
    quantity = st.selectbox("How many years?", [1, 2, 5, 10], index=1)       # default 2 years
    period = f"{quantity}y"
horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=30, value=7, step=1)
bizman_only = st.checkbox("Use business days for forecast?", value=True)

run = st.button("Run Forecast")

if run:

    st.write(f"Fetching {period} data for **{enterbox}** ({stocks[enterbox]})...")
    try:
        data = yf.download(enterbox, period=period, auto_adjust=True, progress=False)
    except Exception as e:
        st.error(f"Download failed: {e}")
        st.stop()

    if data is None or data.empty:
        st.error("No data found. Try another ticker or later.")
        st.stop()

    # Indicators
    data['SMA20'] = data['Close'].rolling(window=20).mean()
    data['SMA50'] = data['Close'].rolling(window=50).mean()

    fig1 = graphtool.figure(figsize=(10, 5), facecolor="black")
    ax = fig1.gca()
    ax.set_facecolor("black")

    graphtool.plot(data['Close'], color="white", label="Closing Price")
    graphtool.plot(data['SMA20'], color="purple", linewidth=1, label="SMA 20")
    graphtool.plot(data['SMA50'], color="blue",   linewidth=1, label="SMA 50")

    graphtool.title(f"{enterbox} - Closing Price ({period})", color="white")
    graphtool.xlabel("Date", color="white")
    graphtool.ylabel("Price (USD)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    leg = graphtool.legend()
    for t in leg.get_texts(): t.set_color("white")
    leg.get_frame().set_facecolor("black")
    leg.get_frame().set_edgecolor("white")

    graphtool.grid(color="gray", linestyle="--", alpha=0.5)
    graphtool.tight_layout()
    st.pyplot(fig1)

    datafrag = data.reset_index()
    datafrag['Date_ordinal'] = panda.to_datetime(datafrag['Date']).map(panda.Timestamp.toordinal)

    train_rows = 30 if len(datafrag) >= 30 else len(datafrag)
    recent = datafrag[-train_rows:]
    X = recent['Date_ordinal'].values.reshape(-1, 1)
    y = recent['Close'].values

    model = LinearRegression()
    model.fit(X, y)

    last_date = recent['Date'].max()
    if bizman_only:
        bizman_dates = panda.bdate_range(start=last_date + panda.Timedelta(days=1), periods=horizon)
        future_dates = list(bizman_dates.to_pydatetime())
    else:
        future_dates = [last_date + panda.Timedelta(days=i) for i in range(1, horizon + 1)]

    future_ordinals = [d.toordinal() for d in future_dates]
    future_prediction = model.predict(numpy.array(future_ordinals).reshape(-1, 1))

    # Forecast chart (dark)
    fig2 = graphtool.figure(figsize=(10, 5), facecolor="black")
    ax2 = fig2.gca()
    ax2.set_facecolor("black")

    graphtool.plot(recent['Date'], recent['Close'], color="white", label=f"Last {train_rows} Days")
    exdates = [recent['Date'].iloc[-1]] + future_dates
    expreds = [recent['Close'].iloc[-1]] + list(future_prediction)
    graphtool.plot(exdates, expreds, linestyle="--", color="red", label=f"{horizon}-Day Forecast")

    graphtool.title(f"{enterbox} - {horizon}-Day Price Forecast", color="white")
    graphtool.xlabel("Date", color="white")
    graphtool.ylabel("Price (USD)", color="white")
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_color("white")
    legend2 = graphtool.legend()
    for text in legend2.get_texts(): text.set_color("white")
    legend2.get_frame().set_facecolor("black")
    legend2.get_frame().set_edgecolor("white")

    lookback = 40 if train_rows >= 40 else train_rows
    left = recent['Date'].iloc[-lookback]
    graphtool.xlim(left, future_dates[-1])

    y_recent_min = numpy.min(recent['Close'].values[-lookback:])
    y_recent_max = numpy.max(recent['Close'].values[-lookback:])
    y_future_min = numpy.min(future_prediction)
    y_future_max = numpy.max(future_prediction)
    pad = max(5, (y_recent_max - y_recent_min) * 0.05)
    y_min = min(y_recent_min, y_future_min) - pad
    y_max = max(y_recent_max, y_future_max) + pad
    graphtool.ylim(y_min, y_max)

    graphtool.grid(color="gray", linestyle="--", alpha=0.5)
    graphtool.tight_layout()
    st.pyplot(fig2)

    out = panda.DataFrame({
        "date": [d.date() for d in future_dates],
        "predicted_close": [p.item() for p in future_prediction]
    })
    st.subheader("Forecast Data")
    st.dataframe(out, width="stretch")

    csv = out.to_csv(index=False).encode("utf-8")
    st.download_button("Download forecast CSV", data=csv, file_name=f"{enterbox}_forecast.csv", mime="text/csv")