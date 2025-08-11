import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

class MeanReversionBacktest:
    def __init__(self, symbol, start_date, end_date, initial_capital=10000, strategy_type='short'):
        """
        Initialize the backtesting framework
        
        Parameters:
        symbol (str): Stock symbol to test
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        initial_capital (float): Starting capital amount
        strategy_type (str): 'short' for shorting after gains, 'long' for buying after declines
        """
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.strategy_type = strategy_type
        
        # Performance tracking
        self.trades = []
        self.daily_portfolio_value = []
        self.win_count = 0
        self.loss_count = 0
        
        # Position tracking for multi-day holds (long strategy)
        self.open_positions = []  # List of open positions with entry date, shares, entry price
        self.cash = initial_capital  # Available cash
        
    def fetch_data(self):
        """Fetch historical stock data"""
        try:
            ticker = yf.Ticker(self.symbol)
            self.data = ticker.history(start=self.start_date, end=self.end_date)
            
            if self.data.empty:
                raise ValueError(f"No data found for {self.symbol}")
                
            # Calculate daily returns
            self.data['Daily_Return'] = self.data['Close'].pct_change()
            self.data['Previous_Return'] = self.data['Daily_Return'].shift(1)
            
            print(f"Fetched {len(self.data)} days of data for {self.symbol}")
            return True
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def identify_signals(self):
        """Identify days when previous day return > 2%"""
        # Signal when previous day's return was > 2%
        self.data['Signal'] = (self.data['Previous_Return'] > 0.02).astype(int)
        signal_days = self.data['Signal'].sum()
        print(f"Found {signal_days} trading signals (days after 2%+ gains)")
        
    def execute_backtest(self):
        """Execute the backtesting strategy"""
        
        if self.strategy_type == 'short':
            self._execute_short_strategy()
        else:
            self._execute_long_strategy()
    
    def _execute_short_strategy(self):
        """Execute short strategy (same-day trades)"""
        portfolio_value = self.initial_capital
        
        for date, row in self.data.iterrows():
            if row['Signal'] == 1:  # Short signal
                open_price = row['Open']
                close_price = row['Close']
                
                if pd.isna(open_price) or pd.isna(close_price):
                    continue
                
                # Short selling: we profit when price goes down
                shares_traded = portfolio_value / open_price
                daily_pnl = shares_traded * (open_price - close_price)
                portfolio_value += daily_pnl
                trade_return = (open_price - close_price) / open_price
                
                # Track the trade
                trade_info = {
                    'Date': date,
                    'Strategy': 'SHORT',
                    'Entry_Date': date,
                    'Exit_Date': date,
                    'Hold_Days': 1,
                    'Open_Price': open_price,
                    'Close_Price': close_price,
                    'Shares_Traded': shares_traded,
                    'Daily_PnL': daily_pnl,
                    'Trade_Return': trade_return,
                    'Portfolio_Value': portfolio_value,
                    'Win': daily_pnl > 0
                }
                
                self.trades.append(trade_info)
                
                if daily_pnl > 0:
                    self.win_count += 1
                else:
                    self.loss_count += 1
            
            # Track daily portfolio value
            self.daily_portfolio_value.append({
                'Date': date,
                'Portfolio_Value': portfolio_value
            })
        
        self.final_capital = portfolio_value
    
    def _execute_long_strategy(self):
        """Execute long strategy (5-day holds)"""
        self.cash = self.initial_capital
        
        for i, (date, row) in enumerate(self.data.iterrows()):
            current_price = row['Close']
            
            # Check for new long signals
            if row['Signal'] == 1:
                open_price = row['Open']
                
                if pd.isna(open_price) or self.cash < open_price:
                    continue
                
                # Buy with all available cash
                shares_to_buy = self.cash // open_price  # Use floor division to avoid fractional shares
                cost = shares_to_buy * open_price
                
                if shares_to_buy > 0:
                    self.cash -= cost
                    
                    # Add to open positions
                    position = {
                        'entry_date': date,
                        'entry_price': open_price,
                        'shares': shares_to_buy,
                        'days_held': 0
                    }
                    self.open_positions.append(position)
            
            # Update days held and close positions after 5 days
            positions_to_close = []
            for j, position in enumerate(self.open_positions):
                position['days_held'] += 1
                
                if position['days_held'] >= 5:
                    positions_to_close.append(j)
            
            # Close positions (in reverse order to maintain indices)
            for j in reversed(positions_to_close):
                position = self.open_positions.pop(j)
                
                # Sell at current close price
                exit_price = current_price
                if pd.isna(exit_price):
                    continue
                    
                proceeds = position['shares'] * exit_price
                self.cash += proceeds
                
                # Calculate P&L
                cost_basis = position['shares'] * position['entry_price']
                pnl = proceeds - cost_basis
                trade_return = (exit_price - position['entry_price']) / position['entry_price']
                
                # Track the trade
                trade_info = {
                    'Date': date,
                    'Strategy': 'LONG',
                    'Entry_Date': position['entry_date'],
                    'Exit_Date': date,
                    'Hold_Days': position['days_held'],
                    'Open_Price': position['entry_price'],
                    'Close_Price': exit_price,
                    'Shares_Traded': position['shares'],
                    'Daily_PnL': pnl,
                    'Trade_Return': trade_return,
                    'Portfolio_Value': self._calculate_portfolio_value(current_price),
                    'Win': pnl > 0
                }
                
                self.trades.append(trade_info)
                
                if pnl > 0:
                    self.win_count += 1
                else:
                    self.loss_count += 1
            
            # Track daily portfolio value
            portfolio_value = self._calculate_portfolio_value(current_price)
            self.daily_portfolio_value.append({
                'Date': date,
                'Portfolio_Value': portfolio_value
            })
        
        # Close any remaining positions at the end
        if self.open_positions:
            final_price = self.data['Close'].iloc[-1]
            for position in self.open_positions:
                proceeds = position['shares'] * final_price
                self.cash += proceeds
                
                cost_basis = position['shares'] * position['entry_price']
                pnl = proceeds - cost_basis
                trade_return = (final_price - position['entry_price']) / position['entry_price']
                
                trade_info = {
                    'Date': self.data.index[-1],
                    'Strategy': 'LONG',
                    'Entry_Date': position['entry_date'],
                    'Exit_Date': self.data.index[-1],
                    'Hold_Days': position['days_held'],
                    'Open_Price': position['entry_price'],
                    'Close_Price': final_price,
                    'Shares_Traded': position['shares'],
                    'Daily_PnL': pnl,
                    'Trade_Return': trade_return,
                    'Portfolio_Value': self.cash,
                    'Win': pnl > 0
                }
                
                self.trades.append(trade_info)
                
                if pnl > 0:
                    self.win_count += 1
                else:
                    self.loss_count += 1
        
        self.final_capital = self.cash
    
    def _calculate_portfolio_value(self, current_price):
        """Calculate total portfolio value including cash and open positions"""
        total_value = self.cash
        
        for position in self.open_positions:
            if not pd.isna(current_price):
                total_value += position['shares'] * current_price
        
        return total_value
    
    def calculate_metrics(self):
        """Calculate performance metrics"""
        if not self.trades:
            print("No trades executed!")
            return
        
        trades_df = pd.DataFrame(self.trades)
        
        # Basic metrics
        total_trades = len(trades_df)
        win_rate = (self.win_count / total_trades) * 100 if total_trades > 0 else 0
        total_return = ((self.final_capital - self.initial_capital) / self.initial_capital) * 100
        
        # Trade statistics
        avg_win = trades_df[trades_df['Daily_PnL'] > 0]['Daily_PnL'].mean() if self.win_count > 0 else 0
        avg_loss = trades_df[trades_df['Daily_PnL'] < 0]['Daily_PnL'].mean() if self.loss_count > 0 else 0
        
        # Risk metrics
        daily_returns = trades_df['Trade_Return'].values
        volatility = np.std(daily_returns) * np.sqrt(252) * 100  # Annualized volatility
        
        max_drawdown = self.calculate_max_drawdown()
        
        # Sharpe ratio (assuming risk-free rate of 2%)
        risk_free_rate = 0.02
        excess_returns = daily_returns
        sharpe_ratio = (np.mean(excess_returns) * 252 - risk_free_rate) / (np.std(excess_returns) * np.sqrt(252)) if np.std(excess_returns) > 0 else 0
        
        self.metrics = {
            'Total Trades': total_trades,
            'Winning Trades': self.win_count,
            'Losing Trades': self.loss_count,
            'Win Rate (%)': round(win_rate, 2),
            'Initial Capital': self.initial_capital,
            'Final Capital': round(self.final_capital, 2),
            'Total Return (%)': round(total_return, 2),
            'Total P&L': round(self.final_capital - self.initial_capital, 2),
            'Average Win': round(avg_win, 2),
            'Average Loss': round(avg_loss, 2),
            'Volatility (%)': round(volatility, 2),
            'Max Drawdown (%)': round(max_drawdown, 2),
            'Sharpe Ratio': round(sharpe_ratio, 2)
        }
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        portfolio_df = pd.DataFrame(self.daily_portfolio_value)
        if portfolio_df.empty:
            return 0
        
        portfolio_df['Running_Max'] = portfolio_df['Portfolio_Value'].expanding().max()
        portfolio_df['Drawdown'] = (portfolio_df['Portfolio_Value'] - portfolio_df['Running_Max']) / portfolio_df['Running_Max']
        
        return abs(portfolio_df['Drawdown'].min()) * 100
    
    def print_results(self):
        """Print backtest results"""
        print("\n" + "="*50)
        strategy_desc = "SHORT (1-day hold)" if self.strategy_type == 'short' else "LONG (5-day hold)"
        print(f"BACKTEST RESULTS FOR {self.symbol} ({strategy_desc})")
        print("="*50)
        
        for key, value in self.metrics.items():
            print(f"{key}: {value}")
        
        print("\n" + "="*50)
        
        # Print first few trades with holding period info
        if self.trades:
            print("\nFirst 5 Trades:")
            trades_df = pd.DataFrame(self.trades)
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', None)
            
            if self.strategy_type == 'long':
                print(trades_df.head()[['Entry_Date', 'Exit_Date', 'Hold_Days', 'Open_Price', 'Close_Price', 'Daily_PnL', 'Win']].to_string(index=False))
            else:
                print(trades_df.head()[['Date', 'Strategy', 'Open_Price', 'Close_Price', 'Daily_PnL', 'Win']].to_string(index=False))
    
    def plot_results(self):
        """Create visualization of results"""
        if not self.daily_portfolio_value:
            print("No data to plot!")
            return
        
        portfolio_df = pd.DataFrame(self.daily_portfolio_value)
        portfolio_df['Date'] = pd.to_datetime(portfolio_df['Date'])
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Portfolio value over time
        ax1.plot(portfolio_df['Date'], portfolio_df['Portfolio_Value'], 'b-', linewidth=2)
        ax1.axhline(y=self.initial_capital, color='r', linestyle='--', alpha=0.7, label='Initial Capital')
        ax1.set_title('Portfolio Value Over Time')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Stock price chart with signals
        ax2.plot(self.data.index, self.data['Close'], 'k-', linewidth=1, alpha=0.7, label='Close Price')
        signal_dates = self.data[self.data['Signal'] == 1].index
        
        if self.strategy_type == 'short':
            ax2.scatter(signal_dates, self.data.loc[signal_dates, 'Close'], 
                       color='red', marker='v', s=50, label='Short Signals', alpha=0.8)
            ax2.set_title(f'{self.symbol} Price Chart with SHORT Signals')
        else:  # long
            ax2.scatter(signal_dates, self.data.loc[signal_dates, 'Close'], 
                       color='green', marker='^', s=50, label='Long Signals', alpha=0.8)
            ax2.set_title(f'{self.symbol} Price Chart with LONG Signals')
        
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Price ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Trade P&L distribution
        if self.trades:
            trades_df = pd.DataFrame(self.trades)
            ax3.hist(trades_df['Daily_PnL'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax3.axvline(x=0, color='red', linestyle='--', alpha=0.7)
            ax3.set_title('Trade P&L Distribution')
            ax3.set_xlabel('Daily P&L ($)')
            ax3.set_ylabel('Frequency')
            ax3.grid(True, alpha=0.3)
        
        # Key Statistics Display (replacing pie chart)
        ax4.axis('off')  # Turn off axis for text display
        strategy_name = "SHORT STRATEGY" if self.strategy_type == 'short' else "LONG STRATEGY"
        ax4.set_title(f'Key Performance Statistics - {strategy_name}', fontsize=14, fontweight='bold', pad=20)
        
        # Create stats text
        stats_text = f"""
Total Trades: {self.metrics['Total Trades']}
Winning Trades: {self.metrics['Winning Trades']}
Losing Trades: {self.metrics['Losing Trades']}
Win Rate (%): {self.metrics['Win Rate (%)']}%
Initial Capital: ${self.metrics['Initial Capital']:,.0f}
Final Capital: ${self.metrics['Final Capital']:,.2f}
Total Return (%): {self.metrics['Total Return (%)']}%
Total P&L: ${self.metrics['Total P&L']:,.2f}
Average Win: ${self.metrics['Average Win']:,.2f}
Average Loss: ${self.metrics['Average Loss']:,.2f}
Sharpe Ratio: {self.metrics['Sharpe Ratio']}
Max Drawdown (%): {self.metrics['Max Drawdown (%)']}%
        """
        
        # Display stats with appropriate styling
        ax4.text(0.05, 0.95, stats_text.strip(), transform=ax4.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
        
        # Add win/loss visual indicator
        win_rate = self.metrics['Win Rate (%)']
        if win_rate >= 60:
            color = 'green'
            status = 'STRONG'
        elif win_rate >= 50:
            color = 'orange'
            status = 'MODERATE'
        else:
            color = 'red'
            status = 'WEAK'
        
        ax4.text(0.05, 0.15, f"Strategy Performance: {status}", 
                transform=ax4.transAxes, fontsize=12, fontweight='bold', 
                color=color, bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.2))
        
        # Add profit/loss indicator
        total_return = self.metrics['Total Return (%)']
        profit_color = 'green' if total_return > 0 else 'red'
        profit_text = f"Total Return: {total_return:+.2f}%"
        
        ax4.text(0.05, 0.05, profit_text, transform=ax4.transAxes, 
                fontsize=12, fontweight='bold', color=profit_color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor=profit_color, alpha=0.2))
        
        plt.tight_layout()
        plt.show()
    
    def run_backtest(self):
        """Run the complete backtest"""
        strategy_name = "SHORT" if self.strategy_type == 'short' else "LONG"
        print(f"Starting {strategy_name} backtest for {self.symbol}")
        print(f"Period: {self.start_date} to {self.end_date}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        
        if self.strategy_type == 'short':
            print("Strategy: Short stocks after 3%+ gains")
        else:
            print("Strategy: Long stocks after 5%+ declines")
        
        if not self.fetch_data():
            return False
        
        self.identify_signals()
        self.execute_backtest()
        self.calculate_metrics()
        self.print_results()
        self.plot_results()
        
        return True

# Example usage
def main():
    # Configuration
    SYMBOL = "XOM"  # Change this to test different stocks
    START_DATE = "2010-01-01"
    END_DATE = "2024-01-01"
    INITIAL_CAPITAL = 10000
    
    # Run backtest
    backtest = MeanReversionBacktest(SYMBOL, START_DATE, END_DATE, INITIAL_CAPITAL, strategy_type='long')
    backtest.run_backtest()

if __name__ == "__main__":
    main()