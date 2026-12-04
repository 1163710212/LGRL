import numpy as np
import numpy.random as rd
import math
from typing import Dict, Optional, Union, Any
from v3.env.stock_env  import StockTradingEnv



def softmax(x: np.ndarray) -> np.ndarray:
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)


def build_sector_ids(num_stocks: int, num_sectors: int) -> np.ndarray:
    sector_ids = np.repeat(np.arange(num_sectors), num_stocks // num_sectors)
    if len(sector_ids) < num_stocks:
        sector_ids = np.concatenate([
            sector_ids, np.full(num_stocks - len(sector_ids), num_sectors - 1)]
        )
    return sector_ids.astype(int)

def build_B_from_sector_ids(sector_ids: np.ndarray, sector_num: int) -> np.ndarray:
    """B in {0,1}^{SxN}, B[s,i]=1 if stock i belongs to sector s."""
    sector_ids = np.asarray(sector_ids, dtype=int)
    n = sector_ids.shape[0]
    B = np.zeros((sector_num, n), dtype=np.float64)
    B[sector_ids, np.arange(n)] = 1.0
    return B


class LERLStockTradingEnv(StockTradingEnv):
    """
    LERL-compatible env:
      - maintain high-level guidance (z_k, risk_pref)
      - low-level action outputs weights (cash + N stocks)
      - reward includes tracking penalty, tc penalty, risk penalty
      - optional entropy constraint penalty (HC4Nov style)
    """

    def __init__(
        self,
        *args,
        sector_num: int = 9,
        high_level_interval: int = 5,
        lambda_track: float = 0,
        lambda_tc: float = 0.001,
        risk_window: int = 20,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.sector_num = int(sector_num)
        self.high_level_interval = int(high_level_interval)

        sector_ids = build_sector_ids(self.stocks_num, self.sector_num)
        self.B = build_B_from_sector_ids(sector_ids=sector_ids, sector_num=self.sector_num)

        # --- LERL coefficients ---
        self.lambda_track = float(lambda_track)
        self.lambda_tc = float(lambda_tc)
        self.risk_window = int(risk_window)

        # --- High-level guidance state ---
        self.k = 0
        self.z_k = np.ones(self.sector_num, dtype=np.float64) / self.sector_num  # target sector weights
        self.risk_pref = "moderate"

        # --- Additional rolling stats ---
        self.rolling_logrets = []
        self.peak_asset = None

        # --- Override state_dim: base_state + w_full + u + z + risk_pref(onehot) ---
        # base_state from parent: [cash_scaled, shares_scaled, close_scaled, tech]
        base_dim = self.state_dim
        w_dim = self.action_dim                 # cash + N
        u_dim = self.sector_num
        z_dim = self.sector_num
        rp_dim = 3                              # conservative/moderate/aggressive
        self.state_dim = base_dim + u_dim + z_dim + rp_dim 

        self.env_name = "LERLStockTradingEnv-v1"
    

    # ========= High-level API =========
    def set_guidance(
        self,
        z: np.ndarray,
        risk_pref: Optional[str] = None,
    ):
        z = np.asarray(z, dtype=np.float64)
        assert z.shape == (self.sector_num,)
        z = np.clip(z, 0.0, None)
        self.z_k = z / (z.sum() + 1e-12)

        if risk_pref is not None:
            self.risk_pref = str(risk_pref)

    
    def step(self, action):
        """
        Execute one trading step.
        action (np.array): shape (action_dim,) = (shares_num + 1,)
                           represents [stock 1...N logits, cash logit]
        """
        # 1. Save total assets at t-1 for reward calculation.
        previous_total_asset = self.total_asset

        # 2. Current stock prices.
        current_prices = self.close_ary[self.day]  # Get prices at time t.

        # 3. Compute total assets at time t before trading.
        current_portfolio_value = (current_prices * self.shares).sum() + self.amount

        # Record pre-trade holdings for turnover calculation.
        prev_shares = self.shares.copy()

        # 4. Convert action logits to target weights.
        #action = softmax(np.asarray(action, dtype=np.float64))
        # action[:] = 1.
        # action = action / action.shape[0]

        if np.sum(np.abs(action)) == 0:
            target_weights_full = np.zeros(self.action_dim)
            target_weights_full[0] = 1.0  # 100% cash.
        else:
            target_weights_full = action / np.sum(action)

        target_stock_weights = target_weights_full[1:]

        # 5. Compute target market values.
        target_stock_values = current_portfolio_value * target_stock_weights

        # 6. Compute current stock market values.
        current_stock_values = current_prices * self.shares

        # 7. Compute market value differences (target - current).
        delta_stock_values = target_stock_values - current_stock_values

        # 8. Execute trades, selling before buying to avoid cash shortfalls.
        # --- 8.1 Handle sells (delta_values < 0) ---
        sell_indices = np.where(delta_stock_values < 0)[0]
        for index in sell_indices:
            value_to_sell = -delta_stock_values[index]

            if current_prices[index] > 0:
                shares_to_sell = (value_to_sell / current_prices[index]).astype(int)
            else:
                shares_to_sell = 0

            shares_to_sell = min(shares_to_sell, self.shares[index])

            self.amount += current_prices[index] * shares_to_sell * self.sell_cost_rate
            self.shares[index] -= shares_to_sell

        # --- 8.2 Handle buys (delta_values > 0) ---
        buy_indices = np.where(delta_stock_values > 0)[0]
        sorted_buy_indices = sorted(buy_indices, key=lambda i: delta_stock_values[i], reverse=True)

        for index in sorted_buy_indices:
            value_to_buy = delta_stock_values[index]

            price_with_cost = current_prices[index] * self.buy_cost_rate
            if price_with_cost <= 1e-6:
                continue

            desired_shares = (value_to_buy / price_with_cost).astype(int)
            affordable_shares = (self.amount / price_with_cost).astype(int)

            shares_to_buy = min(desired_shares, affordable_shares)

            cost = shares_to_buy * price_with_cost
            if self.amount < 0:
                print(self.amount)
            self.amount -= cost
            self.shares[index] += shares_to_buy

        # 9. Compute turnover for this period based on prices at time t.
        # Traded value = |delta shares| * price, counting both buys and sells.
        trade_values = np.abs(self.shares - prev_shares) * current_prices
        turnover = trade_values.sum() / (previous_total_asset + 1e-8)

        # Use the close price at t + 1 to compute post-trade total assets at t + 1.
        self.day += 1
        current_prices = self.close_ary[min(self.day, self.close_ary.shape[0] - 1)]
        new_total_asset = (current_prices * self.shares).sum() + self.amount

        # Raw return component: log return.
        raw_return = math.log(new_total_asset / previous_total_asset)

        # compute tracking penalty using *current* exposure after trading (approx using t+1 prices)
        prices_tp1 = self.close_ary[min(self.day, self.close_ary.shape[0] - 1)]
        w_full_tp1 = self._portfolio_weights_full(prices_tp1)
        u_tp1 = self._sector_exposure(w_full_tp1)
        track_err = float(np.sum(np.abs(u_tp1 - self.z_k)))

        # final LERL reward
        reward = (
            raw_return
            - self.lambda_tc * turnover
            - self.lambda_track * track_err
        )

        self.total_asset = new_total_asset

        done = self.day == self.max_step - 1
        if done:
            self.cumulative_returns = self.total_asset / self.init_asset

        info = {
            "cumret": self.cumulative_returns if done else None,
        }
        state = self.get_state()

        return state, reward, done, info

    def reset(self):
        super().reset()
        self.k = 0
        self.rolling_logrets = []
        self.peak_asset = self.total_asset

        # reset guidance to uniform unless user sets it externally
        self.z_k = np.ones(self.sector_num, dtype=np.float64) / self.sector_num
        self.risk_pref = "moderate"

        return self.get_state()
