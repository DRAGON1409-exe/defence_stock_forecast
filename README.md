# defence_stock_forecast
Python Streamlit app for defence stock data visualization and forecasting

A personal Python project that retrieves, data from Yahoo Finance and generates customised graphs using Matplotlib. It fetches stock data about defence stocks, visualises the historical performance in a range given by the user. It also uses a Machine learning Linear Regression model implemented by scikit-learn and predicts future short term stock values using the data from the past 30 days.

**Options for user to select**
- Choose from 5 major defence companies:
  - Lockheed Martin (LMT)
  - Northrop Grumman (NOC)
  - RTX Corporation (RTX)
  - General Dynamics (GD)
  - Boeing (BA)
- Flexible history period:
  - Days (1–30)
  - Months (1–11)
  - Years (1, 2, 5, 10)
- Forecasting:
  - Horizon 1-30 days
  - Option to use only business days

A: **Console version (`consolepredictor.py`)**
- Runs directly in the terminal
- Takes following user input 
  - Defence stock ticker
  - Forecast horizon 
  - Option to include Business days
- Gives following outputs
  - History, SMA20, and SMA50 graph generated using Matplotlib
  - Forecast graph generated using Matplotlib
  - Table in console with predicted values as per date
  - CSV export with forecasted prices

  B: **Streamlit version (`streamlitpredictor.py`)**
  - Runs an interactive web app
  - Drop down for stock selection
  - 2 factor drop down for history period (days, months, years)
  - Slider for forecast range
  - Option to include Business days
  - Gives following outputs
    - History, SMA20, and SMA50 graph generated using Matplotlib
    - Forecast graph generated using Matplotlib
    - Table with predicted values as per date
    - CSV export option containing forecasted prices

**Libraries/Packages used**  
- yfinance - fetches historical stock data directly from Yahoo Finance  
- pandas - handles and transforms numbers into stock data (dates, moving averages, DataFrame operations)
- matplotlib-generates the stock price and forecast charts (customized)
- scikit-learn (LinearRegression) - trains a simple Machine Learning regression model to predict future stock prices
- numpy - performs numerical operations (date conversion, array reshaping, min/max values)
- streamlit - builds interactive web application (used in version B)


# Run the Project

### Install dependencies
```bash
pip install -r requirements.txt
python consolepredictor.py
streamlit run streamlitpredictor.py
