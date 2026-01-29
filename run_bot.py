import requests
from binance.client import Client
from binance.exceptions import BinanceAPIException
import time
import numpy as np
import configparser
import datetime
import logging
from strategy import calculate_ema, calculate_rsi

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()

# --- Configuration ---
config = configparser.ConfigParser()
config.read('config.ini')

API_KEY = config['binance']['api_key']
API_SECRET = config['binance']['api_secret']
ENABLE_TESTNET = config['settings'].getboolean('testnet')
ENABLE_TELEGRAM = config['settings'].getboolean('enable_telegram')

if ENABLE_TELEGRAM:
    TELEGRAM_API = config['settings']['telegram_api_key']
    TELEGRAM_CHAT_ID = config['settings']['telegram_chat_id']

# Initialize Client
client = Client(api_key=API_KEY, api_secret=API_SECRET, testnet=ENABLE_TESTNET)

def send_telegram_message(message):
    """
    Sends a message to Telegram safely.
    Never allows a network error to crash the bot.
    """
    logger.info(message) # Always log to console/file

    if not ENABLE_TELEGRAM:
        return

    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_API}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML"
        }
        # Short timeout so trading isn't delayed by bad internet
        requests.post(url, json=payload, timeout=5)
    except Exception as e:
        logger.error(f"Failed to send Telegram message: {e}")

def get_interval_in_minutes(interval_str):
    unit = interval_str[-1]
    value = int(interval_str[:-1])
    if unit == 'm': return value
    elif unit == 'h': return value * 60
    elif unit == 'd': return value * 60 * 24
    elif unit == 'w': return value * 60 * 24 * 7
    return 60 # Default to 1h if unknown

def get_historical_data(symbol, interval):
    try:
        # Fetch slightly more candles to ensure EMA calculation is stable
        limit = 100
        klines = client.futures_klines(symbol=symbol, interval=interval, limit=limit)
        close_prices = [float(entry[4]) for entry in klines]
        return close_prices
    except BinanceAPIException as e:
        logger.error(f"Error fetching data for {symbol}: {e}")
        return []

def get_latest_price(symbol):
    try:
        ticker = client.futures_ticker(symbol=symbol)
        return float(ticker['lastPrice'])
    except Exception:
        return None

def adjust_precision(value, precision):
    format_string = "{:0.0" + str(precision) + "f}"
    return format_string.format(value)

def get_precision_info(symbol):
    """Fetch precision for quantity and price."""
    try:
        exchange_info = client.get_exchange_info()
        pair_info = next((item for item in exchange_info['symbols'] if item['symbol'] == symbol), None)

        if not pair_info:
            return 2, 2 # Default fallback

        qty_filter = next((f for f in pair_info['filters'] if f['filterType'] == 'LOT_SIZE'), None)
        price_filter = next((f for f in pair_info['filters'] if f['filterType'] == 'PRICE_FILTER'), None)

        qty_precision = 0
        if qty_filter:
            step = str(qty_filter['stepSize'])
            if '.' in step:
                qty_precision = len(step.rstrip('0').split('.')[1])

        price_precision = 2
        if price_filter:
            tick = str(price_filter['tickSize'])
            if '.' in tick:
                price_precision = len(tick.rstrip('0').split('.')[1])

        return qty_precision, price_precision
    except Exception as e:
        logger.error(f"Error getting precision for {symbol}: {e}")
        return 2, 2

def get_balance(asset='USDT'):
    try:
        account_info = client.futures_account()
        for asset_balance in account_info['assets']:
            if asset_balance['asset'] == asset:
                return float(asset_balance['walletBalance'])
    except Exception as e:
        logger.error(f"Error fetching balance: {e}")
    return 0.0

def sync_positions(managed_symbols):
    """
    CRITICAL: Recover state from Binance on startup or crash.
    This ensures the bot knows about existing trades.
    """
    try:
        positions = client.futures_position_information()
        current_state = {}

        for pos in positions:
            amt = float(pos['positionAmt'])
            symbol = pos['symbol']

            # Only track symbols we care about or have substantial position in
            if amt != 0 and (symbol in managed_symbols or len(managed_symbols) == 0):
                side = client.SIDE_BUY if amt > 0 else client.SIDE_SELL
                current_state[symbol] = {
                    'side': side,
                    'quantity': abs(amt),
                    'entry_price': float(pos['entryPrice'])
                }
                send_telegram_message(f"♻️ <b>Restored State</b>: Found existing {side} position on {symbol}.")

        return current_state
    except Exception as e:
        send_telegram_message(f"⚠️ Error syncing positions: {e}")
        return {}

def select_coins(top_n=5):
    try:
        tickers = client.futures_ticker()
        usdt_futures = [t for t in tickers if t['symbol'].endswith('USDT')]

        # Filter out massive outliers or anomalies if needed
        valid_futures = []
        for t in usdt_futures:
            try:
                t['priceChangePercent'] = float(t['priceChangePercent'])
                valid_futures.append(t)
            except ValueError:
                continue

        sorted_futures = sorted(valid_futures, key=lambda x: abs(x['priceChangePercent']), reverse=True)
        top_symbols = [t['symbol'] for t in sorted_futures[:top_n]]

        return top_symbols
    except Exception as e:
        logger.error(f"Error selecting coins: {e}")
        return []

def calculate_quantity_and_orders(symbol, side, leverage, percentage):
    """Calculates quantity and price targets."""
    qty_prec, price_prec = get_precision_info(symbol)
    balance = get_balance('USDT')

    if balance < 5: # Minimum balance safety
        return None, None, None

    margin = (percentage / 100) * balance
    latest_price = get_latest_price(symbol)

    if not latest_price: return None, None, None

    notional = margin * leverage
    raw_qty = notional / latest_price
    quantity = adjust_precision(raw_qty, qty_prec)

    # Check min quantity (simplified check)
    if float(quantity) == 0:
        return None, None, None

    # Calculate Stops
    stop_loss_pct = float(config['settings']['stop_loss_percentage'])
    take_profit_pct = float(config['settings']['take_profit_percentage'])

    if side == client.SIDE_BUY:
        sl_price = latest_price * (1 - stop_loss_pct / 100)
        tp_price = latest_price * (1 + take_profit_pct / 100)
    else:
        sl_price = latest_price * (1 + stop_loss_pct / 100)
        tp_price = latest_price * (1 - take_profit_pct / 100)

    return quantity, adjust_precision(sl_price, price_prec), adjust_precision(tp_price, price_prec)

def place_order(symbol, side, leverage, percentage):
    try:
        # 1. Set Leverage
        try:
            client.futures_change_leverage(symbol=symbol, leverage=leverage)
        except BinanceAPIException:
            pass # Leverage might already be set

        # 2. Calculate Params
        qty, sl_price, tp_price = calculate_quantity_and_orders(symbol, side, leverage, percentage)

        if not qty:
            send_telegram_message(f"⚠️ Insufficient balance or quantity too small for {symbol}.")
            return None

        # 3. Cancel Open Orders (TP/SL from previous trades)
        client.futures_cancel_all_open_orders(symbol=symbol)

        # 4. Place Market Entry
        market_order = client.futures_create_order(
            symbol=symbol, side=side, type=client.ORDER_TYPE_MARKET, quantity=qty
        )

        entry_price = float(market_order.get('avgPrice', 0))
        if entry_price == 0: entry_price = get_latest_price(symbol)

        # 5. Place Stop Loss (STOP_MARKET)
        sl_side = client.SIDE_SELL if side == client.SIDE_BUY else client.SIDE_BUY
        client.futures_create_order(
            symbol=symbol, side=sl_side, type=client.ORDER_TYPE_STOP_MARKET,
            stopPrice=sl_price, closePosition=True
        )

        # 6. Place Take Profit (TAKE_PROFIT_MARKET)
        client.futures_create_order(
            symbol=symbol, side=sl_side, type=client.ORDER_TYPE_TAKE_PROFIT_MARKET,
            stopPrice=tp_price, closePosition=True
        )

        send_telegram_message(
            f"🚀 <b>Opened {side}</b> on {symbol}\n"
            f"💰 Entry: {entry_price}\n"
            f"🛑 SL: {sl_price} | 🎯 TP: {tp_price}"
        )

        return {'side': side, 'entry_price': entry_price}

    except BinanceAPIException as e:
        send_telegram_message(f"❌ Order Failed {symbol}: {e}")
        return None

def close_position(symbol):
    try:
        # Check current position amount to close exactly that amount
        positions = client.futures_position_information(symbol=symbol)
        if not positions:
            amt = 0.0
        else:
            amt = float(positions[0].get('positionAmt', 0))

        if amt == 0: return True # Already closed

        side = client.SIDE_SELL if amt > 0 else client.SIDE_BUY

        client.futures_create_order(
            symbol=symbol, side=side, type=client.ORDER_TYPE_MARKET, quantity=abs(amt)
        )

        client.futures_cancel_all_open_orders(symbol=symbol)
        send_telegram_message(f"🔒 Closed position for {symbol}.")
        return True
    except BinanceAPIException as e:
        send_telegram_message(f"⚠️ Failed to close {symbol}: {e}")
        return False

def main():
    # Load Settings
    short_period = int(config['settings']['short_ema_period'])
    long_period = int(config['settings']['long_ema_period'])
    interval = config['settings']['interval']
    leverage = int(config['settings']['leverage'])
    percentage = float(config['settings']['order_size'])
    top_coins_limit = int(config['settings']['top_coins_limit'])

    send_telegram_message("🤖 <b>Bot Started</b> - Initializing State Recovery...")

    # --- Initial State Recovery ---
    # We pass an empty list initially to sync ALL positions on account
    last_actions = sync_positions([])

    while True:
        try:
            # 1. Update Coin Selection
            new_top_coins = select_coins(top_n=top_coins_limit)

            # Keep managing coins we have positions in, even if they drop out of top volatility
            active_symbols = list(last_actions.keys())
            symbols_to_process = list(set(new_top_coins + active_symbols))

            logger.info(f"Scanning: {symbols_to_process}")

            for symbol in symbols_to_process:
                # 2. Check Logic
                close_prices = get_historical_data(symbol, interval)
                if len(close_prices) < long_period: continue

                short_ema = calculate_ema(close_prices, short_period)
                long_ema = calculate_ema(close_prices, long_period)
                rsi = calculate_rsi(close_prices)

                if short_ema is None or long_ema is None or rsi is None:
                    continue

                # Check actual position on exchange (Source of Truth)
                try:
                    positions = client.futures_position_information(symbol=symbol)
                    if not positions:
                        current_amt = 0.0
                    else:
                        current_amt = float(positions[0].get('positionAmt', 0))
                except Exception as e:
                    logger.error(f"Error checking position for {symbol}: {e}")
                    continue

                # Update internal state if it drifted
                if current_amt == 0 and symbol in last_actions:
                    del last_actions[symbol] # Position closed manually or by TP/SL
                elif current_amt != 0 and symbol not in last_actions:
                     # We found a position we didn't know about (maybe manually opened)
                    last_actions[symbol] = {'side': client.SIDE_BUY if current_amt > 0 else client.SIDE_SELL}

                current_side = last_actions.get(symbol, {}).get('side')

                # --- STRATEGY LOGIC ---

                # ENTRY: LONG
                if short_ema > long_ema and rsi < 70 and current_side != client.SIDE_BUY:
                    if current_side == client.SIDE_SELL:
                        close_position(symbol)

                    state = place_order(symbol, client.SIDE_BUY, leverage, percentage)
                    if state: last_actions[symbol] = state

                # ENTRY: SHORT
                elif short_ema < long_ema and rsi > 30 and current_side != client.SIDE_SELL:
                    if current_side == client.SIDE_BUY:
                        close_position(symbol)

                    state = place_order(symbol, client.SIDE_SELL, leverage, percentage)
                    if state: last_actions[symbol] = state

            # 3. Wait for Next Candle
            minutes = get_interval_in_minutes(interval)
            now = datetime.datetime.now(datetime.timezone.utc)

            # Calculate next candle time (e.g., 14:00, 14:15, 14:30)
            next_candle = now + datetime.timedelta(minutes=minutes)
            next_candle = next_candle.replace(second=0, microsecond=0)

            # Align to the grid (e.g. if 15m interval, align to 0, 15, 30, 45)
            # This logic ensures we don't drift
            timestamp = next_candle.timestamp()
            remainder = timestamp % (minutes * 60)
            next_candle_aligned = datetime.datetime.fromtimestamp(timestamp - remainder, datetime.timezone.utc)

            # If alignment pushed us back to the past, add one interval
            if next_candle_aligned <= now:
                next_candle_aligned += datetime.timedelta(minutes=minutes)

            sleep_seconds = (next_candle_aligned - now).total_seconds()

            # Add a small buffer (5s) to ensure data is ready at Binance
            sleep_seconds += 5

            logger.info(f"Sleeping for {sleep_seconds/60:.2f} mins...")
            time.sleep(sleep_seconds)

        except KeyboardInterrupt:
            send_telegram_message("🛑 Bot stopped by user.")
            break
        except Exception as e:
            logger.error(f"Critical Loop Error: {e}")
            send_telegram_message(f"⚠️ <b>Critical Error</b>: {str(e)}\nBot is retrying in 30s...")
            time.sleep(30)

if __name__ == "__main__":
    main()
