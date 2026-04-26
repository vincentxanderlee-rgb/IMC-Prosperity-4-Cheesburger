from datamodel import OrderDepth, TradingState, Order, Symbol
import math
import json

# ══════════════════════════════════════════════════════════════════════════════
#  HYDROPACK GELS — SINUSOIDAL MARKET-MAKING BOT
#  IMC Prosperity · Position Limit: 200
# ══════════════════════════════════════════════════════════════════════════════

HG = "HYDROGEL_PACK"

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     TUNABLE HYPERPARAMETERS                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class Params:

    # ── Position ────────────────────────────────────────────────────────────
    POSITION_LIMIT: int   = 200     
    HARD_BUFFER:    int   = 5       

    # ── Sine-Wave Model ──────────────────────────────────────────────────────
    HG_PERIOD:      float = 25_000  # Corrected fast cycle length
    HG_BASELINE:    float = 10_000  

    # ── Macro Trend Model (EMA Detrending) ───────────────────────────────────
    MACRO_ALPHA:    float = 0.005   # Tracks the 800k slow wave

    # ── History / Warm-Up ────────────────────────────────────────────────────
    HISTORY_WINDOW: int   = 300     

    # ── Noise / Spread ───────────────────────────────────────────────────────
    NOISE_STD:      float = 8.0     # True market half-spread
    BASE_HALF_SPREAD_MULT: float = 0.875  
    EDGE_THRESHOLD_MULT:   float = 1.25  

    # ── Avellaneda-Stoikov Inventory Penalty ─────────────────────────────────
    GAMMA:          float = 0.2     

    # ── Slope-Based Quote Skew ───────────────────────────────────────────────
    SKEW_INTENSITY: float = 0.5     
    INFLECTION_DAMP: float = 0.6    

    # ── Model Sanity Clamp ───────────────────────────────────────────────────
    FAIR_VALUE_CLAMP: float = 15.0  # Tightened safely due to exact noise tracking


# ══════════════════════════════════════════════════════════════════════════════
#  Derived constants 
# ══════════════════════════════════════════════════════════════════════════════
_OMEGA           = 2 * math.pi / Params.HG_PERIOD
_SIGMA2          = Params.NOISE_STD ** 2
_BASE_HALF_SPREAD = max(2, int(Params.NOISE_STD * Params.BASE_HALF_SPREAD_MULT))
_EDGE_THRESHOLD   = Params.NOISE_STD * Params.EDGE_THRESHOLD_MULT


# ══════════════════════════════════════════════════════════════════════════════
#  Trader
# ══════════════════════════════════════════════════════════════════════════════

class Trader:

    def bid(self, *args, **kwargs) -> int:
        return 0

    def _compute_mid_and_best(self, order_depth: OrderDepth):
        best_bid = max(order_depth.buy_orders.keys())  if order_depth.buy_orders  else None
        best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

        if best_bid is not None and best_ask is not None:
            mid = (best_bid + best_ask) / 2.0
        elif best_bid is not None:
            mid = float(best_bid)
        elif best_ask is not None:
            mid = float(best_ask)
        else:
            mid = 0.0

        return best_bid, best_ask, mid

    def _fit_sine_ols(self, timestamps: list[float], prices: list[float]) -> tuple[float, float, float] | None:
        n = len(timestamps)
        ss2 = sc = s1 = c2 = c1 = 0.0
        sy  = cy = y1  = 0.0

        for t, p in zip(timestamps, prices):
            s = math.sin(_OMEGA * t)
            c = math.cos(_OMEGA * t)
            ss2 += s * s;  sc += s * c;  s1  += s
            c2  += c * c;  c1 += c
            sy  += s * p;  cy += c * p;  y1  += p

        mat = [
            [ss2, sc,  s1, sy],
            [sc,  c2,  c1, cy],
            [s1,  c1,  float(n), y1],
        ]

        for col in range(3):
            pivot = max(range(col, 3), key=lambda r: abs(mat[r][col]))
            mat[col], mat[pivot] = mat[pivot], mat[col]
            if abs(mat[col][col]) < 1e-10:
                return None
            for row in range(col + 1, 3):
                f = mat[row][col] / mat[col][col]
                for k in range(col, 4):
                    mat[row][k] -= f * mat[col][k]

        coeffs = [0.0] * 3
        for row in range(2, -1, -1):
            coeffs[row] = mat[row][3]
            for col in range(row + 1, 3):
                coeffs[row] -= mat[row][col] * coeffs[col]
            coeffs[row] /= mat[row][row]

        return coeffs[0], coeffs[1], coeffs[2]

    def _fair_value(self, t: float, A: float, B: float, C: float) -> float:
        return A * math.sin(_OMEGA * t) + B * math.cos(_OMEGA * t) + C

    def _wave_slope(self, t: float, A: float, B: float) -> float:
        return _OMEGA * (A * math.cos(_OMEGA * t) - B * math.sin(_OMEGA * t))

    def _trade_hg(
        self,
        state:         TradingState,
        price_history: list[list],   
        macro_ema:     float | None
    ) -> tuple[list[Order], list[list], float | None]:
        
        orders: list[Order] = []
        if HG not in state.order_depths:
            return orders, price_history, macro_ema

        order_depth = state.order_depths[HG]
        position    = state.position.get(HG, 0)
        timestamp   = state.timestamp

        best_bid, best_ask, mid_price = self._compute_mid_and_best(order_depth)
        if mid_price == 0.0:
            return orders, price_history, macro_ema

        # ── 1. Update Macro EMA ───────────────────────────────────────────────
        if macro_ema is None:
            macro_ema = mid_price
        else:
            macro_ema = (mid_price * Params.MACRO_ALPHA) + (macro_ema * (1 - Params.MACRO_ALPHA))

        # ── 2. Update rolling history ─────────────────────────────────────────
        price_history.append([timestamp, mid_price])
        if len(price_history) > Params.HISTORY_WINDOW:
            price_history = price_history[-Params.HISTORY_WINDOW:]

        if len(price_history) < 2:
            return orders, price_history, macro_ema 

        # ── 3. EMA Detrending & OLS Fit ───────────────────────────────────────
        ts  = [row[0] for row in price_history]
        ps  = [row[1] for row in price_history]

        time_span = ts[-1] - ts[0]
        
        # Default tight spread while warming up
        active_spread_buffer = 2.0 
        A = B = slope = 0.0
        
        if time_span < Params.HG_PERIOD * 0.9:
            fair_value = mid_price
        else:
            # Detrend the prices
            detrended_ps = [p - macro_ema for p in ps]
            fit = self._fit_sine_ols(ts, detrended_ps)

            if fit is None:
                fair_value = mid_price
            else:
                A, B, C = fit
                predicted_residual = self._fair_value(timestamp, A, B, C)
                fair_value = macro_ema + predicted_residual
                slope = self._wave_slope(timestamp, A, B)

                if abs(fair_value - mid_price) > Params.FAIR_VALUE_CLAMP:
                    fair_value = mid_price 
                    A = B = slope = 0.0
                else:
                    active_spread_buffer = _BASE_HALF_SPREAD

        # ── 4. Avellaneda-Stoikov & Dynamic Skew ──────────────────────────────
        reservation = fair_value - (position * Params.GAMMA * _SIGMA2)

        if A != 0.0 or B != 0.0:
            max_slope  = _OMEGA * (abs(A) + abs(B)) + 1e-9
            norm_slope = max(-1.0, min(1.0, slope / max_slope))  
            damp   = 1.0 - Params.INFLECTION_DAMP * (1.0 - abs(norm_slope))
            skew   = norm_slope * active_spread_buffer * Params.SKEW_INTENSITY * damp
        else:
            skew = 0.0

        bid_half = max(1, active_spread_buffer - skew)
        ask_half = max(1, active_spread_buffer + skew)

        bid_volume = Params.POSITION_LIMIT - position
        ask_volume = -(Params.POSITION_LIMIT - (-position))   

        if position >= Params.POSITION_LIMIT - Params.HARD_BUFFER:
            bid_volume = 0   
        if position <= -Params.POSITION_LIMIT + Params.HARD_BUFFER:
            ask_volume = 0   

        # ── 5. Market-taking ──────────────────────────────────────────────────
        for ask, vol in sorted(order_depth.sell_orders.items()):
            if ask < fair_value - _EDGE_THRESHOLD and bid_volume > 0:
                take_vol = min(bid_volume, -vol)
                orders.append(Order(HG, ask, take_vol))
                bid_volume -= take_vol

        for bid_p, vol in sorted(order_depth.buy_orders.items(), reverse=True):
            if bid_p > fair_value + _EDGE_THRESHOLD and ask_volume < 0:
                take_vol = max(ask_volume, -vol)
                orders.append(Order(HG, bid_p, take_vol))
                ask_volume -= take_vol

        # ── 6. Market-making ──────────────────────────────────────────────────
        my_bid = int(math.floor(reservation - bid_half))
        my_ask = int(math.ceil(reservation  + ask_half))

        if best_bid is not None:
            my_bid = min(best_bid + 1, my_bid)
        if best_ask is not None:
            my_ask = max(best_ask - 1, my_ask)

        if my_bid >= my_ask:
            my_bid = my_ask - 1

        if bid_volume > 0:
            orders.append(Order(HG, my_bid, bid_volume))
        if ask_volume < 0:
            orders.append(Order(HG, my_ask, ask_volume))

        return orders, price_history, macro_ema

    # ──────────────────────────────────────────────────────────────────────────
    # IMC entry point
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, state: TradingState) -> tuple[dict[Symbol, list[Order]], int, str]:
        try:
            trader_data: dict = json.loads(state.traderData) if state.traderData else {}
        except Exception:
            trader_data = {}

        hg_history: list[list] = trader_data.get("hg_history", [])
        macro_ema = trader_data.get("macro_ema", None)

        result: dict[Symbol, list[Order]] = {}
        
        hg_orders, hg_history, macro_ema = self._trade_hg(state, hg_history, macro_ema)
        
        if hg_orders:
            result[HG] = hg_orders

        trader_data["hg_history"] = hg_history
        trader_data["macro_ema"]  = macro_ema
        traderData = json.dumps(trader_data)

        conversions = 0
        return result, conversions, traderData