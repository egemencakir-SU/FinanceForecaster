style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def ms_to_iso(ms: int) -> str:
    from datetime import datetime, timezone
#   Convert milliseconds since epoch to an ISO-8601 UTC timestamp.
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()
##################################################################################
def get_json(url, params, MAX_RETRY=5):  # Sends a retry-controlled HTTP request and returns the decoded JSON response.
    import sys
    import time
    import requests
    from rich.console import Console
    from rich.text    import Text
    console = Console()

    for retry in range(MAX_RETRY):
        try:
            r = requests.get(url,params=params,timeout=20,)  # Uses a finite timeout so failed API calls cannot block indefinitely.
            if r.status_code == 200: return r.json()
            msg = f'\t HTTP {r.status_code}: {r.text}'
            console.print(Text(msg, style=style2))
                
            wait = 1.0 + retry
            time.sleep(wait)

        except requests.RequestException as exc:
            msg = f'\t Request error: {exc}'
            console.print(Text(msg, style=style2))
            wait = 1.0 + retry
            time.sleep(wait)

    msg1 = f'\t RuntimeError: Binance API error {r.status_code}: {r.text}'
    msg2 = f('RuntimeError Failed request: {url} {params}')
    console.print(Text(msg1,style=style1))
    console.print(Text(msg2,style=style1))
    sys.exit()
##################################################################################
def GET_DATA(DATA_FILE='DATA.csv', SYMBOL='BTCUSDT', INTERVAL='1h', NUM_ROWS=500):  # Downloads Binance kline data and writes it as a tab-separated dataset.
    import sys
    import csv
    import time
    import requests
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom GET_DATA function in E_DATA.py:'
    console.print(Text(msg0,style=style3))

    spot_url   = 'https://api.binance.com/api/v3/klines'
    fut_url    = 'https://fapi.binance.com/fapi/v1/klines'
    coinm_url  = 'https://dapi.binance.com/dapi/v1/klines'
    BINANCE_KLINES_URL  = fut_url  # Selects Binance USD-M Futures klines as the active market-data source.
    USE_AGG_TRADES      = False
    REQUEST_SLEEP_SEC   = 0.10
    MAX_LIMIT_KLINES    = 1000
    MAX_LIMIT_AGG       = 1000
    EPS = 1e-12
    
    INTERVAL_MS_MAP     = {# Interval in milliseconds
        '1s' : 1000,
        '1m' : 60_000,
        '3m' : 60_000 * 3,
        '5m' : 60_000 * 5,
        '15m': 60_000 * 15,
        '30m': 60_000 * 30,
        '1h' : 60_000 * 60,
        '2h' : 60_000 * 60 * 2,
        '4h' : 60_000 * 60 * 4,
        '6h' : 60_000 * 60 * 6,
        '8h' : 60_000 * 60 * 8,
        '12h': 60_000 * 60 * 12,
        '1d' : 60_000 * 60 * 24,
        '3d' : 60_000 * 60 * 24 * 3,
        '1w' : 60_000 * 60 * 24 * 7,
        '1M' : 60_000 * 60 * 24 * 30,
    }
    if INTERVAL not in INTERVAL_MS_MAP:
        msg = f'\t ValueError: Unsupported interval: {INTERVAL}'
        console.print(Text(msg,style=style1))
        sys.exit()
        
    SYMBOL          = SYMBOL.strip().upper()
    interval_ms     = INTERVAL_MS_MAP[INTERVAL]
    end_time_ms     = int(time.time() * 1000) # now (UTC) in milliseconds
    start_time_ms   = end_time_ms - NUM_ROWS * interval_ms # NUM_ROWS * interval before end
    start_iso       = ms_to_iso(start_time_ms)
    end_iso         = ms_to_iso(end_time_ms)

    msg1 = f'\t Requesting {NUM_ROWS} rows for {SYMBOL} at interval {INTERVAL}'
    msg2 = f'\t Time range approx: {start_iso}  ->  {end_iso} (UTC)'
    console.print(Text(msg1,style=style2))
    console.print(Text(msg2,style=style2))

    rows_needed   = NUM_ROWS
    current_start = start_time_ms
    all_klines    = []

    max_limit = 1000 # Binance returns max 1000 rows per request

    while rows_needed > 0:
        limit = min(rows_needed, max_limit)
        params1 = {'symbol'   : SYMBOL,
                   'interval' : INTERVAL,
                   'startTime': current_start,
                   'endTime'  : end_time_ms,
                   'limit'    : limit,}
                   
        klines = get_json(BINANCE_KLINES_URL, params1)
        if not klines: break
        all_klines.extend(klines)  # Accumulates paginated Binance responses into one chronological dataset.
        rows_got = len(klines)
        rows_needed -= rows_got
        last_close_time = klines[-1][6]
        current_start = last_close_time + 1 # Next request should start after last candle's close_time
        if rows_got < limit: break

    all_klines.sort(key=lambda x: x[0])  # Restores strict chronological ordering before writing the dataset.
    if len(all_klines) > NUM_ROWS:
        all_klines = all_klines[-NUM_ROWS:]

    if not all_klines:
        msg = f'\t No data retrieved.'
        console.print(Text(msg,style=style1))
        sys.exit()
    # ------------------------------------------------------------
    header = ['T_STAMP',
              'Open_time_iso',
              'Open',
              'High',
              'Low',
              'Close',
              'Volume',
              'Close_time_ms',
              'Close_time_iso',
              'Quote_asset_volume',
              'Number_of_trades',
              'Taker_buy_base_volume',
              'Taker_buy_quote_volume',
              'Ignore',]
    
    with open(DATA_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(header)

        for k in all_klines:
            open_time_ms  = int(k[0])
            close_time_ms = int(k[6]) + 1

            row = [ open_time_ms,
                    ms_to_iso(open_time_ms),
                    k[1],    # Open
                    k[2],    # High
                    k[3],    # Low
                    k[4],    # Close
                    k[5],    # Volume
                    close_time_ms,
                    ms_to_iso(close_time_ms),
                    k[7],    # Quote_asset_volume
                    k[8],    # Number_of_trades
                    k[9],    # Taker_buy_base_volume
                    k[10],   # Taker_buy_quote_volume
                    k[11],]  # Ignore

            writer.writerow(row)

    first_ts = int(all_klines[0][0])
    last_ts = int(all_klines[-1][0])

    msg3 = f'\t Saved {len(all_klines)} rows to {DATA_FILE}'
    msg4 = f'\t First candle: {ms_to_iso(first_ts)} | Last candle: {ms_to_iso(last_ts)} (UTC)'
    console.print(Text(msg3, style=style2))
    console.print(Text(msg4, style=style2))
    console.print(Text('\t Done', style=style2))
##################################################################################
def safe_div(a, b, eps = 1e-8): return a / (b + eps)  # Performs division with a small denominator stabilizer.
##################################################################################
def ADD_MARKET_FEATURES(df, WIN=512):  # Builds candle, execution-flow, volume, VWAP, and market-pressure features.
    import E_DATA_AUX
    import pandas as pd
    import numpy  as np
    from rich.console import Console
    from rich.text import Text
    console = Console()
    msg0    = f'\nfrom ADD_MARKET_FEATURES function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    def has(col): return col in df.columns
    
    o = df['Open'].astype(float)
    h = df['High'].astype(float)
    l = df['Low'].astype(float)
    c = df['Close'].astype(float)
    v = df['Volume'].astype(float)
    rng    = h - l
    body   = c - o
    ret_oc = safe_div(c, o) - 1.0
    new_cols = {}
    # 9 24 12 4 opt 4
    # ============================================================
    # 1) Candle structure features
    new_cols['MKT_BODY_ABS']          = safe_div(body.abs(), o)
    new_cols['MKT_BODY_SIGNED']       = safe_div(body, o)
    new_cols['MKT_RANGE_PCT']         = safe_div(rng, o)
    new_cols['MKT_BODY_TO_RANGE']     = safe_div(body.abs(), rng)
    new_cols['MKT_CLOSE_LOCATION']    = safe_div(c - l, rng)
    new_cols['MKT_UPPER_WICK_RATIO']  = safe_div(h - np.maximum(o, c), rng)
    new_cols['MKT_LOWER_WICK_RATIO']  = safe_div(np.minimum(o, c) - l, rng)
    new_cols['MKT_WICK_IMBALANCE']    = new_cols['MKT_LOWER_WICK_RATIO'] - new_cols['MKT_UPPER_WICK_RATIO']
    new_cols['MKT_CANDLE_EFFICIENCY'] = safe_div(ret_oc.abs(),safe_div(rng, o))
    # 2) Binance kline execution fields
    if has('Quote_asset_volume'):
        qv = df['Quote_asset_volume'].astype(float)
        new_cols['MKT_QUOTE_VOLUME'] = qv
        new_cols['MKT_QUOTE_PER_BASE_VOLUME'] = safe_div(qv, v)

    if has('Number_of_trades'):
        nt = df['Number_of_trades'].astype(float)
        new_cols['MKT_NUMBER_OF_TRADES'] = nt
        new_cols['MKT_VOLUME_PER_TRADE'] = safe_div(v, nt)

        if has('Quote_asset_volume'):
            new_cols['MKT_QUOTE_VOLUME_PER_TRADE'] = safe_div(qv, nt)

    if has('Taker_buy_base_volume'):
        tbv = df['Taker_buy_base_volume'].astype(float)
        sell_base = v - tbv
        new_cols['MKT_TAKER_BUY_BASE_VOLUME']  = tbv
        new_cols['MKT_TAKER_SELL_BASE_VOLUME'] = sell_base
        new_cols['MKT_TAKER_BUY_RATIO']        = safe_div(tbv, v)
        new_cols['MKT_TAKER_SELL_RATIO']       = safe_div(sell_base, v)
        new_cols['MKT_TAKER_IMBALANCE']        = safe_div(tbv - sell_base, v)
        new_cols['MKT_TAKER_IMBALANCE_ABS']    = new_cols['MKT_TAKER_IMBALANCE'].abs()
        new_cols['MKT_TAKER_IMBALANCE_CHANGE'] = new_cols['MKT_TAKER_IMBALANCE'].diff()
        new_cols['MKT_TAKER_PRESSURE_S']       = new_cols['MKT_TAKER_IMBALANCE'].rolling(8).mean()
        new_cols['MKT_TAKER_PRESSURE_M']       = new_cols['MKT_TAKER_IMBALANCE'].rolling(16).mean()
        new_cols['MKT_TAKER_PRESSURE_L']       = new_cols['MKT_TAKER_IMBALANCE'].rolling(32).mean()
        new_cols['MKT_TAKER_PRESSURE_VOL']     = new_cols['MKT_TAKER_IMBALANCE'].rolling(32).std()
        new_cols['MKT_TAKER_PRESSURE_ACC']     = new_cols['MKT_TAKER_IMBALANCE'].diff().diff()
        new_cols['MKT_BUY_ABSORPTION']         = ((new_cols['MKT_TAKER_IMBALANCE'] > 0.0) & (ret_oc <= 0.0)).astype(float)
        new_cols['MKT_SELL_ABSORPTION']        = ((new_cols['MKT_TAKER_IMBALANCE'] < 0.0) & (ret_oc >= 0.0)).astype(float)
        new_cols['MKT_UP_ON_SELL_PRESSURE']    = ((ret_oc > 0.0) & (new_cols['MKT_TAKER_IMBALANCE'] < 0.0)).astype(float)
        new_cols['MKT_DOWN_ON_BUY_PRESSURE']   = ((ret_oc < 0.0) & (new_cols['MKT_TAKER_IMBALANCE'] > 0.0)).astype(float)

    if has('Taker_buy_quote_volume') and has('Quote_asset_volume'):
        tbq = df['Taker_buy_quote_volume'].astype(float)
        sell_quote = qv - tbq
        new_cols['MKT_TAKER_BUY_QUOTE_VOLUME']  = tbq
        new_cols['MKT_TAKER_SELL_QUOTE_VOLUME'] = sell_quote
        new_cols['MKT_TAKER_BUY_QUOTE_RATIO']   = safe_div(tbq, qv)
    # 3) Volume / activity ratios
    new_cols['MKT_VOLUME_RATIO_S'] = safe_div(v, v.rolling(8).mean())
    new_cols['MKT_VOLUME_RATIO_M'] = safe_div(v, v.rolling(16).mean())
    new_cols['MKT_VOLUME_RATIO_L'] = safe_div(v, v.rolling(32).mean())  # Compares current volume with its longer rolling baseline.
    new_cols['MKT_VOLUME_ACCEL'] = safe_div(v, v.shift(1)) - 1.0

    if has('Quote_asset_volume'):
        new_cols['MKT_QUOTE_VOLUME_RATIO_S'] = safe_div(qv, qv.rolling(8).mean())
        new_cols['MKT_QUOTE_VOLUME_RATIO_M'] = safe_div(qv, qv.rolling(16).mean())
        new_cols['MKT_QUOTE_VOLUME_RATIO_L'] = safe_div(qv, qv.rolling(32).mean())
        new_cols['MKT_QUOTE_VOLUME_ACCEL']   = safe_div(qv, qv.shift(1)) - 1.0

    if has('Number_of_trades'):
        new_cols['MKT_TRADE_INTENSITY_S'] = safe_div(nt, nt.rolling(8).mean())
        new_cols['MKT_TRADE_INTENSITY_M'] = safe_div(nt, nt.rolling(16).mean())
        new_cols['MKT_TRADE_INTENSITY_L'] = safe_div(nt, nt.rolling(32).mean())
        new_cols['MKT_TRADE_COUNT_ACCEL'] = safe_div(nt, nt.shift(1)) - 1.0
    # 4) 4 VWAP relation
    if has('Quote_asset_volume'):
        candle_vwap = safe_div(qv, v)  # Derives candle VWAP from quote volume divided by base volume.
        rolling_vwap_s = safe_div(qv.rolling(8).sum(), v.rolling(8).sum())
        rolling_vwap_m = safe_div(qv.rolling(16).sum(), v.rolling(16).sum())
        rolling_vwap_l = safe_div(qv.rolling(32).sum(), v.rolling(32).sum())

        new_cols['MKT_CANDLE_VWAP_DEV'] = safe_div(c,  candle_vwap  ) - 1.0
        new_cols['MKT_ROLL_VWAP_DEV_S'] = safe_div(c, rolling_vwap_s) - 1.0
        new_cols['MKT_ROLL_VWAP_DEV_M'] = safe_div(c, rolling_vwap_m) - 1.0
        new_cols['MKT_ROLL_VWAP_DEV_L'] = safe_div(c, rolling_vwap_l) - 1.0
        
    # 5) 7 EXTRA
        new_cols['MKT_RET_CC'] = safe_div(c, c.shift(1)) - 1.0
        new_cols['MKT_GAP_OC'] = safe_div(o, c.shift(1)) - 1.0
        new_cols['MKT_HIGH_LOW_ATR'] = safe_div(h - l, df['ATR_14'])
        new_cols['MKT_CLOSE_TO_HIGH'] = safe_div(h - c, rng)
        new_cols['MKT_CLOSE_TO_LOW'] = safe_div(c - l, rng)
        new_cols['MKT_VOLUME_PRICE_CONFIRM'] = np.sign(c - o) * safe_div(v, v.rolling(16).mean())
        new_cols['MKT_RANGE_EXPANSION'] = safe_div(rng, rng.rolling(16).mean())
    # 6) Normalize only newly created MKT_ columns
    bounded_cols = [
        'MKT_TAKER_BUY_RATIO',
        'MKT_TAKER_SELL_RATIO',
        'MKT_TAKER_BUY_QUOTE_RATIO',
        'MKT_CLOSE_LOCATION',
        'MKT_BODY_TO_RANGE',
        'MKT_UPPER_WICK_RATIO',
        'MKT_LOWER_WICK_RATIO',
        'MKT_CANDLE_EFFICIENCY',
        'MKT_BUY_ABSORPTION',
        'MKT_SELL_ABSORPTION',
        'MKT_UP_ON_SELL_PRESSURE',
        'MKT_DOWN_ON_BUY_PRESSURE',
        'MKT_CLOSE_TO_HIGH',
        'MKT_CLOSE_TO_LOW',]
    sigmoid_cols = [
        'MKT_TAKER_IMBALANCE',
        'MKT_TAKER_IMBALANCE_CHANGE',
        'MKT_TAKER_PRESSURE_S',
        'MKT_TAKER_PRESSURE_M',
        'MKT_TAKER_PRESSURE_L',
        'MKT_TAKER_PRESSURE_ACC',
        'MKT_RET_CC',
        'MKT_GAP_OC',
        'MKT_VOLUME_PRICE_CONFIRM',]
    mkt_cols = [col for col in new_cols if col.startswith('MKT_')]
    for col in mkt_cols: new_cols[col] = new_cols[col].replace([np.inf, -np.inf], np.nan)

    for col in mkt_cols:
        if   col in bounded_cols: new_cols[col] = new_cols[col].clip(0.0, 1.0)
        elif col in sigmoid_cols: new_cols[col] = E_DATA_AUX.roll_sigmoid_aux(new_cols[col], WIN=WIN)  # Uses robust rolling sigmoid scaling for signed or heavy-tailed market features.
        else:                     new_cols[col] = E_DATA_AUX.roll_minmax_aux(new_cols[col], WIN=WIN)  # Uses rolling min-max scaling for the remaining market features.

    new_df = pd.DataFrame(new_cols, index=df.index)
#   new_df[mkt_cols] = new_df[mkt_cols].bfill().fillna(0.0)
#   new_df[mkt_cols] = new_df[mkt_cols].ffill().fillna(0.0)
    new_df[mkt_cols] = new_df[mkt_cols].fillna(0.0)

    drop_cols = [
        'Quote_asset_volume',
        'Number_of_trades',
        'Taker_buy_base_volume',
        'Taker_buy_quote_volume',
    ]

    df = df.drop(columns=drop_cols, errors='ignore')
    df = pd.concat([df, new_df], axis=1)

    return df.copy()
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################
##################################################################################

##################################################################################
def CALC_TI_old(DATA_FILE = 'DATA_TIME.csv', TI_FILE = 'TI.csv', WIN=512):  # Legacy technical-indicator pipeline retained for feature-generation experiments.
    '''
    A) Momentum / Trend (direction + turning behavior)
    Use these to answer “is price actually trending, and in which direction?”
        MACD / MACD_hist: trend + momentum blend 
        RSI(14): momentum / mean-reversion pressure 
        ADX(14) (+DI/-DI): trend presence/strength (not direction alone)
        AROON(14): trend regime + breakout timing (simple, useful)
        CCI(20): cyclical momentum / deviations; complements RSI well
        SAR: trailing stop / trend-following switch
    B) Volume / Money Flow (participation + accumulation/distribution)
    Use these to answer “is the move supported by flow?”
        MFI(14): price+volume oscillator 
        OBV: cumulative volume pressure
        AD (Chaikin A/D line): accumulation/distribution using HL-C relation and volume
        ADOSC (Chaikin A/D oscillator): short-vs-long pressure on AD (often more actionable than raw AD)
    C) Strength / Volatility / Range (tradeability + risk regime)
    Use these to answer “is the market moving enough / too much?”
        ATR(14): volatility scale (position sizing, filters)
        NATR(14): ATR normalized (comparability across prices)
        TRANGE: raw true range (spikes)
        Bollinger Bands (20,2): volatility envelope 
        BOP: “who controls the bar” (intrabar strength)
    '''
    import E_DATA_AUX
    import sys
    import csv
    import talib
    import pandas as pd
    import numpy  as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom CALC_TI_old function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    msg1    = f'\t Reading {DATA_FILE}...'
    console.print(Text(msg1,style=style2))
    
    eps = 1e-8

    df = pd.read_csv(DATA_FILE, sep='\t')
#   df = df[['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']]
    keep_cols = [
        'T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume',
        'Quote_asset_volume',
        'Number_of_trades',
        'Taker_buy_base_volume',
        'Taker_buy_quote_volume',

        # optional aggTrades columns, if GET_DATA writes them
        'Agg_trade_count',
        'Agg_total_qty',
        'Agg_total_quote_qty',
        'Agg_mean_qty',
        'Agg_max_qty',
        'Agg_buy_qty',
        'Agg_sell_qty',
        'Agg_buy_sell_imbalance',
        'Agg_buyer_maker_ratio',
    ]
    df  = df[[c for c in keep_cols if c in df.columns]]

    o   = df['Open'].to_numpy(dtype=float)
    h   = df['High'].to_numpy(dtype=float)
    l   = df['Low'].to_numpy(dtype=float)
    c   = df['Close'].to_numpy(dtype=float)
    v   = df['Volume'].to_numpy(dtype=float)
    wcl = (h + l + 2.0 * c) / 4.0  # Uses weighted close as the reference price for technical indicators.
    # TREND / MOMENTUM (15m/30m)
    macd, macd_S, macd_H = talib.MACD(wcl, fastperiod=12, slowperiod=26, signalperiod=9)  # Computes MACD using standard 12/26/9 periods.
    df['MACD']          = macd
    df['MACD_S']        = macd_S
    df['MACD_H']        = macd_H
    df['ADX_14']        = talib.ADX     (h, l, c, timeperiod=14)
    df['PLUS_DI_14']    = talib.PLUS_DI (h, l, c, timeperiod=14)
    df['MINUS_DI_14']   = talib.MINUS_DI(h, l, c, timeperiod=14)
    df['PLUS_DM_14']    = talib.PLUS_DM (h, l, timeperiod=14)
    df['MINUS_DM_14']   = talib.MINUS_DM(h, l, timeperiod=14)
    
    aroon_D, aroon_U    = talib.AROON(h, l, timeperiod=14)
    df['AROON_D_14']    = aroon_D
    df['AROON_U_14']    = aroon_U
    df['SAR']           = talib.SAR(h, l, acceleration=0.02, maximum=0.2)

    slowk, slowd        = talib.STOCH(h, l, c, fastk_period=14, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
    df['STOCH_K_14']    = slowk
    df['STOCH_D_14']    = slowd

    df['WILLR_14']      = talib.WILLR(h, l, c, timeperiod=14)
    df['RSI_14']        = talib.RSI (wcl, timeperiod=14)
    # VOLUME / FLOW
    df['MFI_14']        = talib.MFI(h, l, c, v, timeperiod=14)
    
    obv = talib.OBV(wcl, v)
    ad  = talib.AD(h, l, c, v)
    obv = np.asarray(obv, dtype=np.float64)
    ad  = np.asarray(ad , dtype=np.float64)
    obv[WIN:] -= obv[:-WIN]
    ad [WIN:] -= ad[:-WIN]
    obv[:WIN]  = np.nan
    ad [:WIN]  = np.nan
    df['OBV']  = obv
    df['AD' ]  = ad

    df['ADOSC_3_10']    = talib.ADOSC(h, l, c, v, fastperiod=3, slowperiod=10)
    # VOLATILITY / RANGE
    df['BOP']           = talib.BOP(o, h, l, c)
    df['TRANGE']        = talib.TRANGE(h, l, c)
    df['ATR_14']        = talib.ATR(h, l, c, timeperiod=14)  # Computes ATR as the primary volatility scale.
    df['NATR_14']       = talib.NATR(h, l, c, timeperiod=14)  # Computes normalized ATR for scale-independent volatility information.
    bb_U, bb_M, bb_L    = talib.BBANDS(wcl, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
    df['BB_U']          = bb_U
    df['BB_M']          = bb_M
    df['BB_L']          = bb_L
    # HILBERT TRANSFORM (phase/regime)
    df['HT_TRENDLINE']  = talib.HT_TRENDLINE(wcl)
    df['HT_DCPERIOD']   = talib.HT_DCPERIOD(wcl)
    df['HT_DCPHASE']    = talib.HT_DCPHASE(wcl)
    inphase, quadrature = talib.HT_PHASOR(wcl)
    df['HT_inphase']    = inphase
    df['HT_quadrature'] = quadrature
    sine, leadsine      = talib.HT_SINE(wcl)
    df['HT_sine']       = sine
    df['HT_leadsine']   = leadsine
    df['HT_TRENDMODE']  = talib.HT_TRENDMODE(wcl)
    # MOVING AVERAGES (core)
    ma_periods = [10, 20, 50, 100]
    for p in ma_periods:
        df[f'EMA_{p}']  = talib.EMA (wcl, timeperiod=p)
        df[f'SMA_{p}']  = talib.SMA (wcl, timeperiod=p)
        df[f'WMA_{p}']  = talib.WMA (wcl, timeperiod=p)
        df[f'KAMA_{p}'] = talib.KAMA(wcl, timeperiod=p)
        df[f'DEMA_{p}'] = talib.DEMA(wcl, timeperiod=p)
        df[f'TEMA_{p}'] = talib.TEMA(wcl, timeperiod=p)

    df = df.replace(np.nan, 0.0)
#   df = df.ffill() # pushes the last known value forward to later rows:
#   df = df.bfill() # pulls  the next known value backward to earlier rows
    # NORMALIZATION
    close = df['Close']
    # MACD scaled by ATR (more stable than /Close on multi-year data)
    df['MACD']          = df['MACD']   / (df['ATR_14'] + eps)  # Scales MACD by ATR to reduce dependence on absolute price level.
    df['MACD_H']        = df['MACD_H'] / (df['ATR_14'] + eps)
    df['MACD_S']        = df['MACD_S'] / (df['ATR_14'] + eps)
    # --- bounded mappings (deterministic [0,1])
    df['ADX_14']        = 0.01 * (df['ADX_14'])
    df['STOCH_K_14']    = 0.01 * (df['STOCH_K_14'])
    df['STOCH_D_14']    = 0.01 * (df['STOCH_D_14'])
    df['WILLR_14']      = 0.01 * (df['WILLR_14'] + 100.0)
    df['RSI_14']        = 0.01 * (df['RSI_14'])
    df['MFI_14']        = 0.01 * (df['MFI_14'])
    
    df['AROON_D_14']    = 0.01 * (df['AROON_D_14'])
    df['AROON_U_14']    = 0.01 * (df['AROON_U_14'])
    df['PLUS_DI_14']    = 0.01 * (df['PLUS_DI_14'])
    df['MINUS_DI_14']   = 0.01 * (df['MINUS_DI_14'])
    df['NATR_14']       = 0.50 * (df['NATR_14'])
    df['BOP']           = 0.50 * (df['BOP'] + 1.0)
    df['HT_sine']       = 0.50 * (df['HT_sine'] + 1.0)
    df['HT_leadsine']   = 0.50 * (df['HT_leadsine'] + 1.0)
    df['HT_TRENDMODE']  = df['HT_TRENDMODE']  # already 0/1
    df['HT_DCPHASE']    = (df['HT_DCPHASE'] % 360.0) / 360.0
    
    df['PLUS_DM_14']    = df['PLUS_DM_14']  / (df['ATR_14'] + eps)
    df['MINUS_DM_14']   = df['MINUS_DM_14'] / (df['ATR_14'] + eps)

    # --- price-level indicators -> ratios then [0,1]
    df['SAR']           = (close - df['SAR']) / (close + eps)
    bb_u = df['BB_U'].copy()
    bb_m = df['BB_M'].copy()
    bb_l = df['BB_L'].copy()
    band = (bb_u - bb_l) + eps

    df['BB_M'] = (bb_u - bb_l) / (close + eps)
    df['BB_U'] = (close - bb_u) / band  # ~[0,1]
    df['BB_L'] = (close - bb_l) / band  # ~[0,1]
    # TRANGE, ATR as fractions of price
    df['TRANGE']    = df['TRANGE'] / (close + eps)
    # OBV/AD use differences (stationary-ish)
    df['OBV']       = df['OBV'].diff().fillna(0.0)
    df['AD']        = df['AD'].diff().fillna(0.0)
    # --- finally force these to [0,1] using one scheme
    df['MACD']      = E_DATA_AUX.roll_sigmoid_aux(df['MACD']  , WIN=WIN)
    df['MACD_H']    = E_DATA_AUX.roll_sigmoid_aux(df['MACD_H'], WIN=WIN)
    df['MACD_S']    = E_DATA_AUX.roll_sigmoid_aux(df['MACD_S'], WIN=WIN)
                
    df['SAR']       = E_DATA_AUX.roll_minmax_aux(df['SAR'] , WIN=WIN)
    df['BB_U']      = E_DATA_AUX.roll_minmax_aux(df['BB_U'], WIN=WIN)
    df['BB_M']      = E_DATA_AUX.roll_minmax_aux(df['BB_M'], WIN=WIN)
    df['BB_L']      = E_DATA_AUX.roll_minmax_aux(df['BB_L'], WIN=WIN)
    
    df['TRANGE']    = E_DATA_AUX.roll_minmax_aux(df['TRANGE'], WIN=WIN)
   
    df['OBV']       = E_DATA_AUX.roll_sigmoid_aux(df['OBV'], WIN=WIN)
    df['AD']        = E_DATA_AUX.roll_sigmoid_aux(df['AD'], WIN=WIN)
    
    df['PLUS_DM_14']    = E_DATA_AUX.roll_sigmoid_aux(df['PLUS_DM_14'],  WIN=WIN)
    df['MINUS_DM_14']   = E_DATA_AUX.roll_sigmoid_aux(df['MINUS_DM_14'], WIN=WIN)
    df['ADOSC_3_10']    = E_DATA_AUX.roll_sigmoid_aux(df['ADOSC_3_10'], WIN=WIN)
    
    ht = df['HT_TRENDLINE']
    df['HT_TRENDLINE']  = (close - ht) / (close + eps)       # deviation ratio
    df['HT_TRENDLINE']  = E_DATA_AUX.roll_minmax_aux(df['HT_TRENDLINE'], WIN=WIN)
    df['HT_inphase']    = df['HT_inphase']    / (df['ATR_14'] + eps)
    df['HT_quadrature'] = df['HT_quadrature'] / (df['ATR_14'] + eps)

    df['HT_inphase']    = E_DATA_AUX.roll_sigmoid_aux(df['HT_inphase'],    WIN=WIN)
    df['HT_quadrature'] = E_DATA_AUX.roll_sigmoid_aux(df['HT_quadrature'], WIN=WIN)
    cap = 64.0
    df['HT_DCPERIOD'] = (df['HT_DCPERIOD'].clip(0.0, cap)) / cap

    # ===== Trend-following MA features (regime / direction) =====
    df['EMA10_20' ] = df['EMA_10']  / (df['EMA_20' ] + eps)
    df['EMA10_50' ] = df['EMA_10']  / (df['EMA_50' ] + eps)
    df['EMA10_100'] = df['EMA_10']  / (df['EMA_100'] + eps)
    df['EMA20_50' ] = df['EMA_20']  / (df['EMA_50' ] + eps)
    df['EMA20_100'] = df['EMA_20']  / (df['EMA_100'] + eps)
    df['EMA50_100'] = df['EMA_50']  / (df['EMA_100'] + eps)

    # MA separation scaled by volatility (scale-free)
    df['EMA10_20_ATR' ] = (df['EMA_10'] - df['EMA_20' ]) / (df['ATR_14'] + eps)
    df['EMA10_50_ATR' ] = (df['EMA_10'] - df['EMA_50' ]) / (df['ATR_14'] + eps)
    df['EMA10_100_ATR'] = (df['EMA_10'] - df['EMA_100']) / (df['ATR_14'] + eps)
    df['EMA20_50_ATR' ] = (df['EMA_20'] - df['EMA_50' ]) / (df['ATR_14'] + eps)
    df['EMA20_100_ATR'] = (df['EMA_20'] - df['EMA_100']) / (df['ATR_14'] + eps)
    df['EMA50_100_ATR'] = (df['EMA_50'] - df['EMA_100']) / (df['ATR_14'] + eps)
    # Price distance from trend MA (trend continuation / pullback depth)
    df['EMAC_10_ATR' ]  = (df['Close'] - df['EMA_10' ]) / (df['ATR_14'] + eps)
    df['EMAC_20_ATR' ]  = (df['Close'] - df['EMA_20' ]) / (df['ATR_14'] + eps)
    df['EMAC_50_ATR' ]  = (df['Close'] - df['EMA_50' ]) / (df['ATR_14'] + eps)
    df['EMAC_100_ATR']  = (df['Close'] - df['EMA_100']) / (df['ATR_14'] + eps)
    
    # MAs -> ratios then [0,1]
    for p in [10, 20, 50, 100]:
        for kind in ['EMA', 'SMA', 'WMA', 'KAMA', 'DEMA', 'TEMA']:
            col = f'{kind}_{p}'
            df[col] = df[col] / (close + eps)
            df[col] = E_DATA_AUX.roll_minmax_aux(df[col], WIN=WIN)
            
    # Don't normalize this before calculations    
    df['ATR_14']    = df['ATR_14'] / (close + eps)  # Converts ATR to a price-relative volatility measure before final normalization.
    df['ATR_14']    = E_DATA_AUX.roll_minmax_aux(df['ATR_14'], WIN=WIN)
    # ===== Optional: squash selected features to (0,1) deterministically =====
    MA = [  'EMA10_20'    , 'EMA10_50'     , 'EMA10_100'    ,
            'EMA20_50'    , 'EMA20_100'    , 'EMA50_100'    ,
            'EMA10_20_ATR', 'EMA10_50_ATR' , 'EMA10_100_ATR',
            'EMA20_50_ATR', 'EMA20_100_ATR', 'EMA50_100_ATR',
            'EMAC_10_ATR' , 'EMAC_20_ATR'  , 'EMAC_50_ATR'  , 'EMAC_100_ATR']
    for col in MA:
        if col in df.columns: df[col] = E_DATA_AUX.sigmoid_aux(df[col])
#    ma_family   = ('SMA_', 'EMA_', 'WMA_', 'KAMA_', 'DEMA_', 'TEMA_')
#    drop_ma     = [c for c in df.columns if c.startswith(ma_family)]
#    df          = df.drop(columns=drop_ma, errors='ignore')

    base    = ['T_STAMP','Open','High','Low','Close','Volume']
    trend   = ['MACD','MACD_S','MACD_H',
                'ADX_14','PLUS_DI_14','MINUS_DI_14','PLUS_DM_14','MINUS_DM_14',
                'AROON_D_14','AROON_U_14',
                'SAR']
    osc     = ['STOCH_K_14','STOCH_D_14','WILLR_14','RSI_14']
    flow    = ['MFI_14','OBV','AD','ADOSC_3_10']
    vol     = ['BOP','TRANGE','ATR_14','NATR_14','BB_M','BB_U','BB_L']
    hilbert = [ 'HT_TRENDLINE','HT_DCPERIOD','HT_DCPHASE',
        'HT_inphase','HT_quadrature','HT_sine','HT_leadsine','HT_TRENDMODE']
    ma_base = [ 'EMA_10' , 'SMA_10' , 'WMA_10' , 'KAMA_10' , 'DEMA_10' , 'TEMA_10',
                'EMA_20' , 'SMA_20' , 'WMA_20' , 'KAMA_20' , 'DEMA_20' , 'TEMA_20',
                'EMA_50' , 'SMA_50' , 'WMA_50' , 'KAMA_50' , 'DEMA_50' , 'TEMA_50',
                'EMA_100', 'SMA_100', 'WMA_100', 'KAMA_100', 'DEMA_100', 'TEMA_100']

    order = base + trend + osc + flow + vol + hilbert + ma_base + MA
    # keep any unexpected leftover columns at the end
    leftover = [c for c in df.columns if c not in order]
    df = df[order + leftover]
    
    
    drop_ma = ['DEMA_100', 'TEMA_100']
    df  = df.drop(columns=drop_ma, errors='ignore')
    df  = ADD_MARKET_FEATURES(df, WIN=WIN)  # Appends the additional market microstructure and execution-derived features.
    msg = f'\t Writing {len(df)} rows to {TI_FILE}...'
    console.print(Text(msg,style=style2))
    
    
    excluded = {'T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume'}
    cols = [col for col in df.columns if col not in excluded]
    for col in cols: df[col] = E_DATA_AUX.roll_minmax_aux(df[col], WIN=WIN)
    df = df.round(4)
        
    df.to_csv(TI_FILE, sep='\t', index=False, float_format='%.4f')
##################################################################################
def CALC_TI_MOMENTUM(DATA_FILE = 'pytDATA_TIME.csv', TI_FILE = 'pytTI_MOMENT.csv'):  # Creates the momentum and trend-indicator feature table used by the classic trading filter.
    import sys
    import talib
    import pandas as pd
    import numpy  as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom CALC_TI_MOMENTUM function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    msg1    = f'\t Reading {DATA_FILE}...'
    console.print(Text(msg1,style=style2))

    df0 = pd.read_csv(DATA_FILE, sep='\t')
    base_cols = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    for col in base_cols:
        if col not in df0.columns:
            msg = f'\t ValueError: Missing column: {col}'
            console.print(Text(msg,style=style1))
            sys.exit()
    df  = df0[base_cols].copy()
    o   = df['Open']  .to_numpy(dtype=float)
    h   = df['High']  .to_numpy(dtype=float)
    l   = df['Low']   .to_numpy(dtype=float)
    c   = df['Close'] .to_numpy(dtype=float)
    v   = df['Volume'].to_numpy(dtype=float)
    wcl = (h + l + 2.0 * c) / 4.0  # Uses weighted close as the reference price for technical indicators.
 

    aroon_down_25, aroon_up_25 = talib.AROON(h, l, timeperiod=25)
    stoch_k, stoch_d = talib.STOCH( h, l, c,
        fastk_period=14,
        slowk_period=3, slowk_matype=talib.MA_Type.EMA,
        slowd_period=1, slowd_matype=talib.MA_Type.EMA)
    stochf_k, stochf_d = talib.STOCHF( h, l, c,
        fastk_period=14,
        fastd_period=3, fastd_matype=talib.MA_Type.EMA)
    stochrsi_k, stochrsi_d = talib.STOCHRSI( wcl,
        timeperiod  =14,
        fastk_period=14,
        fastd_period=3,
        fastd_matype=talib.MA_Type.EMA)
    macd, macd_signal, macd_hist = talib.MACD(wcl, fastperiod=12, slowperiod=26, signalperiod=9)
    
    out = pd.DataFrame(index=df.index)
    out['BOP']      = talib.BOP     (o, h, l, c)                        # 0
    out['MINUS_DM'] = talib.MINUS_DM(   h, l,       timeperiod=14)      # 1
    out['PLUS_DM']  = talib.PLUS_DM (   h, l,       timeperiod=14)      # 2
    out['MINUS_DI'] = talib.MINUS_DI(   h, l, c,    timeperiod=14)      # 3
    out['PLUS_DI']  = talib.PLUS_DI (   h, l, c,    timeperiod=14)      # 4
    out['DX']       = talib.DX      (   h, l, c,    timeperiod=14)      # 5
    out['ADX']      = talib.ADX     (   h, l, c,    timeperiod=14)      # 6
    out['ADXR']     = talib.ADXR    (   h, l, c,    timeperiod=14)      # 7
    out['MFI']      = talib.MFI     (   h, l, c, v, timeperiod=14)      # 8

    out['RSI0']     = talib.RSI  (wcl,     timeperiod=8 )               # 9
    out['RSI1']     = talib.RSI  (wcl,     timeperiod=16)               # 10
    out['RSI2']     = talib.RSI  (wcl,     timeperiod=24)               # 11
    out['RSI3']     = talib.RSI  (wcl,     timeperiod=32)               # 12
    out['WILLR0']   = talib.WILLR(h, l, c, timeperiod=8)                # 13
    out['WILLR1']   = talib.WILLR(h, l, c, timeperiod=16)               # 14
    out['WILLR2']   = talib.WILLR(h, l, c, timeperiod=24)               # 15
    out['WILLR3']   = talib.WILLR(h, l, c, timeperiod=32)               # 16
    out['CCI0']     = talib.CCI  (h, l, c, timeperiod=8)                # 17
    out['CCI1']     = talib.CCI  (h, l, c, timeperiod=16)               # 18
    out['CCI2']     = talib.CCI  (h, l, c, timeperiod=24)               # 19
    out['CCI3']     = talib.CCI  (h, l, c, timeperiod=32)               # 20

    out['CMO']      = talib.CMO (wcl, timeperiod=12)                    # 21
    out['MOM']      = talib.MOM (wcl, timeperiod=12)                    # 22
    out['TRIX']     = talib.TRIX(wcl, timeperiod=15)                    # 23
    out['ROC']      = talib.ROC (wcl, timeperiod=10)                    # 24

    out['APO']      = talib.APO(  h, fastperiod=12, slowperiod=26, matype=talib.MA_Type.EMA) # 25
    out['PPO']      = talib.PPO(wcl, fastperiod=12, slowperiod=26, matype=talib.MA_Type.EMA) # 26
    out['ULTOSC']   = talib.ULTOSC(h, l, c, timeperiod1=7, timeperiod2=14, timeperiod3=28)   # 27
    out['AROON_OSC']= talib.AROONOSC(h, l, timeperiod=14)               # 28

    out['AROON_DOWN']   = aroon_down_25     # 29
    out['AROON_UP']     = aroon_up_25       # 30
    out['SLOW_K']       = stoch_k           # 31
    out['SLOW_D']       = stoch_d           # 32
    out['FAST_K1']      = stochf_k          # 33
    out['FAST_D1']      = stochf_d          # 34
    out['FAST_K2']      = stochrsi_k        # 35
    out['FAST_D2']      = stochrsi_d        # 36
    out['MACD']         = macd              # 37
    out['MACD_S']       = macd_signal       # 38
    out['MACD_H']       = macd_hist         # 39

    out    = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result = pd.concat([df[['T_STAMP', 'Close', 'Volume']].copy(), out], axis=1)

    msg = f'\t Writing {len(result)} rows to {TI_FILE}...'
    console.print(Text(msg,style=style2))

    result = result.round(4)
    result.to_csv(TI_FILE, sep='\t', index=False, float_format='%.4f')
    console.print(Text('\t Done',style=style2))
##################################################################################
def CALC_TI_OVERLAP(DATA_FILE = 'pytDATA_TIME.csv', TI_FILE = 'pytTI_OVERLAP.csv'):  # Creates overlapping-study features such as moving averages, Bollinger Bands, and price transforms.
    import sys
    import talib
    import pandas as pd
    import numpy  as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom CALC_TI_OVERLAP function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
        
    msg1    = f'\t Reading {DATA_FILE}...'
    console.print(Text(msg1,style=style2))

    df0 = pd.read_csv(DATA_FILE, sep='\t')
    base_cols = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    for col in base_cols:
        if col not in df0.columns:
            msg = f'\t ValueError: Missing column: {col}'
            console.print(Text(msg,style=style1))
            sys.exit()
    df  = df0[base_cols].copy()
    o   = df['Open']  .to_numpy(dtype=float)
    h   = df['High']  .to_numpy(dtype=float)
    l   = df['Low']   .to_numpy(dtype=float)
    c   = df['Close'] .to_numpy(dtype=float)
    v   = df['Volume'].to_numpy(dtype=float)
    wcl = (h + l + 2.0 * c) / 4.0  # Uses weighted close as the reference price for technical indicators.

    bb_up, bb_mid, bb_low = talib.BBANDS(wcl, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=talib.MA_Type.EMA)
    mama, fama = talib.MAMA(wcl, fastlimit=0.50, slowlimit=0.05)

    out = pd.DataFrame(index=df.index)
    out['MIDPRICE'] = talib.MIDPRICE(h, l, timeperiod=14)               # 0
    out['MIDPOINT'] = talib.MIDPOINT(wcl,  timeperiod=14)               # 1
    out['EMA0']     = talib.EMA     (wcl, timeperiod=8)                 # 2
    out['EMA1']     = talib.EMA     (wcl, timeperiod=16)                # 3
    out['EMA2']     = talib.EMA     (wcl, timeperiod=24)                # 4
    out['EMA3']     = talib.EMA     (wcl, timeperiod=32)                # 5
    out['DEMA']     = talib.DEMA    (wcl, timeperiod=30)                # 6
    out['TEMA']     = talib.TEMA    (wcl, timeperiod=30)                # 7
    out['SMA0']     = talib.SMA     (wcl, timeperiod=8)                 # 8
    out['SMA1']     = talib.SMA     (wcl, timeperiod=16)                # 9
    out['SMA2']     = talib.SMA     (wcl, timeperiod=24)                # 10
    out['SMA3']     = talib.SMA     (wcl, timeperiod=32)                # 11
    out['KAMA']     = talib.KAMA    (wcl, timeperiod=10)                # 12
    out['WMA']      = talib.WMA     (wcl, timeperiod=30)                # 13
    out['TRIMA']    = talib.TRIMA   (wcl, timeperiod=30)                # 14
    out['T3']       = talib.T3      (wcl, timeperiod=5, vfactor=0.7)    # 15
    out['BB_UP']    = bb_up                                             # 16
    out['BB_MID']   = bb_mid                                            # 17
    out['BB_LOW']   = bb_low                                            # 18
    out['MAMA']     = mama                                              # 19
    out['FAMA']     = fama                                              # 20
    out['SAR']      = talib.SAR(h, l, acceleration=0.02, maximum=0.2)   # 21
    out['AVGPRICE'] = talib.AVGPRICE(o, h, l, c)                        # 22
    out['MEDPRICE'] = talib.MEDPRICE(   h, l)                           # 23
    out['TYPPRICE'] = talib.TYPPRICE(   h, l, c)                        # 24
    out['WCLPRICE'] = talib.WCLPRICE(   h, l, c)                        # 25

    out    = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result = pd.concat([df[['T_STAMP', 'Close', 'Volume']].copy(), out], axis=1)

    msg = f'\t Writing {len(result)} rows to {TI_FILE}...'
    console.print(Text(msg,style=style2))
    result = result.round(4)
    result.to_csv(TI_FILE, sep='\t', index=False, float_format='%.4f')
    console.print(Text('\t Done',style=style2))
##################################################################################
def CALC_TI_REST(DATA_FILE = 'pytDATA_TIME.csv', TI_FILE = 'pytTI_REST.csv', WIN=512):  # Creates volatility, regression, volume-flow, and Hilbert-transform features.
    import sys
    import talib
    import pandas as pd
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom CALC_TI_REST function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    msg1    = f'\t Reading {DATA_FILE}...'
    console.print(Text(msg1,style=style2))

    df0 = pd.read_csv(DATA_FILE, sep='\t')
    base_cols = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    for col in base_cols:
        if col not in df0.columns:
            msg = f'\t ValueError: Missing column: {col}'
            console.print(Text(msg,style=style1))
            sys.exit()
            
    df  = df0[base_cols].copy()
    o   = df['Open']  .to_numpy(dtype=float)
    h   = df['High']  .to_numpy(dtype=float)
    l   = df['Low']   .to_numpy(dtype=float)
    c   = df['Close'] .to_numpy(dtype=float)
    v   = df['Volume'].to_numpy(dtype=float)
    wcl = (h + l + 2.0 * c) / 4.0  # Uses weighted close as the reference price for technical indicators.

    ht_phase, quad = talib.HT_PHASOR(wcl)
    ht_sine, ht_lsine = talib.HT_SINE(wcl)

    out = pd.DataFrame(index=df.index)
    out['TRANGE']        = talib.TRANGE         (h, l, c)               # 0
    out['NATR']          = talib.NATR           (h, l, c, timeperiod=14)# 1
    out['REG']           = talib.LINEARREG          (wcl, timeperiod=14)# 2
    out['REG_INTERCEPT'] = talib.LINEARREG_INTERCEPT(wcl, timeperiod=14)# 3
    out['REG_ANGLE']     = talib.LINEARREG_ANGLE    (wcl, timeperiod=14)# 4
    out['REG_SLOPE']     = talib.LINEARREG_SLOPE    (wcl, timeperiod=14)# 5
    out['AD_OSC']        = talib.ADOSC       (h, l, c, v, fastperiod=3, slowperiod=10) # 6
    
    ad  = talib.AD(h, l, c, v)
    obv = talib.OBV(wcl, v)
    ad  = np.asarray(ad , dtype=np.float64)
    obv = np.asarray(obv, dtype=np.float64)
    ad [WIN:] -= ad[:-WIN]
    obv[WIN:] -= obv[:-WIN]
    ad [:WIN]  = np.nan
    obv[:WIN]  = np.nan
    out['AD' ] = ad
    out['OBV'] = obv

#   out['AD']            = talib.AD          (h, l, c, v)               # 7
#   out['OBV']           = talib.OBV         (wcl, v)                   # 8
    out['HT_DCPERIOD']   = talib.HT_DCPERIOD (wcl)                      # 9
    out['HT_DCPHASE']    = talib.HT_DCPHASE  (wcl)                      # 10
    out['HT_TRENDMODE']  = talib.HT_TRENDMODE(wcl).astype(float)        # 11
    out['HT_TRENDLINE']  = talib.HT_TRENDLINE(wcl)                      # 12
    out['HT_PHASE']      = ht_phase                                     # 13
    out['QUAD']          = quad                                         # 14
    out['HT_SINE']       = ht_sine                                      # 15
    out['HT_LSINE']      = ht_lsine                                     # 16

    out    = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result = pd.concat([df[['T_STAMP', 'Close', 'Volume']].copy(), out], axis=1)

    msg = f'\t Writing {len(result)} rows to {TI_FILE}...'
    console.print(Text(msg,style=style2))
    result = result.round(4)
    result.to_csv(TI_FILE, sep='\t', index=False, float_format='%.4f')
    console.print(Text('\t Done',style=style2))
##################################################################################
def GET_BEST_ALL(D_file = None, out_file=None, txn_fees=0.0010*(1-0.25), min_gain=0.020, verbose = True):  # Generates multiple hindsight directional-label variants over a fixed look-ahead horizon.
    import E_FILE
    import os
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom GET_BEST_ALL function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
#    COND = E_FILE.should_Write(file1=D_file, file2=out_file, recent_sec=60)
#    if out_file is not None and os.path.exists(out_file) and not COND:
#        return E_FILE.readY_csv(out_file, verbose=verbose)

    base     = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    ASSET    = LOAD_ASSET(D_file)
    raw_data = ASSET[base[1:]]
    o        = raw_data['Open'].to_numpy(dtype=float)
    h        = raw_data['High'].to_numpy(dtype=float)
    l        = raw_data['Low'].to_numpy(dtype=float)
    c        = raw_data['Close'].to_numpy(dtype=float)
    wcl      = (h + l + 2.0 * c) / 4.0
    ti_close = wcl

    n_data    = int(ti_close.shape[0])
    best_C    = np.zeros(n_data, dtype=np.int8)
    best_S    = np.zeros(n_data, dtype=np.int8)
    best_L    = np.zeros(n_data, dtype=np.int8)
    horizon   = 100  # Maximum number of future bars searched when assigning hindsight directional labels.
    

    for i in range(0, n_data - 1):
        P0    = ti_close[i]
        POS_L = 1
        for j in range(1, horizon):
            lookahead_idx = i + j
            if lookahead_idx >= n_data: break
            P1 = ti_close[lookahead_idx]
            R1 = (P1 - P0) / P0
#           if P1 > ti_close[lookahead_idx-1]: POS_L =  1; break
            if R1 >  min_gain      : POS_L =  1; break
            if R1 < -min_gain      : POS_L = -1; break
        best_L[i] = POS_L

    for i in range(1, n_data - 1):
        P0    = ti_close[i]
        POS_S =  -1
        for j in range(1, horizon):
            lookahead_idx = i + j
            if lookahead_idx >= n_data: break
            P1 = ti_close[lookahead_idx]
            R1 = (P1 - P0) / P0
#           if P1 < ti_close[lookahead_idx-1]: POS_S = -1; break
            if R1 < -min_gain      : POS_S = -1; break
            if R1 >  min_gain      : POS_S =  1; break
        best_S[i] = POS_S

    for i in range(0, n_data-1):
        P0    = ti_close[i]
        POS_C = 0
        for j in range(1, horizon):
            lookahead_idx = i + j
            if lookahead_idx >= n_data: break
            P1 = ti_close[lookahead_idx]
            R1 = (P1 - P0) / P0
#           print(f'{R1:.4f}')
            if   (R1 >  min_gain): POS_C =  1; break
            elif (R1 < -min_gain): POS_C = -1; break
        best_C[i] = POS_C
#       print(f'{i} \t {POS_C} \t {ti_close[i]:.2f} *****************')
        
    BEST = np.column_stack([best_C, best_S, best_L]).astype(np.int8)
    if out_file is not None:
        np.savetxt(out_file, BEST, delimiter=',', fmt='%d', header='FC,FS,FL', comments='')

    return BEST
##################################################################################
def GET_BEST(D_file = None, out_file=None, txn_fees=0.0010*(1-0.25), min_gain=0.020, verbose = True):  # Builds the main hindsight binary position labels while accounting for transaction costs and minimum gain.
    import E_FILE
    import os
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg     = f'\nfrom GET_BEST function in E_DATA.py:'
    console.print(Text(msg,style=style3))
        
    COND = E_FILE.should_Write(file1=D_file, file2=out_file, recent_sec=60)
    if os.path.exists(out_file) and not COND: return E_FILE.readY_csv(out_file, verbose=verbose)

    base     = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    ASSET    = LOAD_ASSET(D_file)
    raw_data = ASSET[base[1:]]
    o        = raw_data['Open'].to_numpy(dtype=float)
    h        = raw_data['High'].to_numpy(dtype=float)
    l        = raw_data['Low'].to_numpy(dtype=float)
    c        = raw_data['Close'].to_numpy(dtype=float)
    wcl      = (h + l + 2.0 * c) / 4.0
    ti_close = wcl
    
    n_data = int(ti_close.shape[0])
    if n_data < 2:
        msg = f'\t n_data = {n_data} Not enough data'
        console.print(Text(msg,style=style1))
        sys.exit()
        
    enable   = np.zeros(n_data, dtype=np.int8)
    order    = np.zeros(n_data, dtype=np.int8)
    eps      = 1e-8
    sign_eps = 1e-12
    def sign_eps(x, eps_=sign_eps):
        if x >  eps_: return  1
        if x < -eps_: return -1
        return 0

    GAIN = 1 - (1.0 - min_gain) * (1.0 - txn_fees) / (1.0 + txn_fees)  # Converts the minimum-gain requirement into a transaction-cost-adjusted switching threshold.
    DIR  = 0
    LAST = 0
    ind  = 0
    
    # detect local turning points
    for i in range(1, n_data - 1):
        up_trend   = (wcl[i] >= wcl[i - 1]) and (wcl[i + 1] >= wcl[i])
        down_trend = (wcl[i] <= wcl[i - 1]) and (wcl[i + 1] <= wcl[i])
        if (not up_trend) and (not down_trend): enable[i] = 1.0
      
    # precaution against division by zero
    for i in range(n_data):
        if abs(wcl[i]) < eps:
            wcl[i] = eps if wcl[i] >= 0.0 else -eps

    # find the initial direction
    for i in range(1, n_data - 1):
        Rt      = (wcl[i] - wcl[0]) / wcl[0]
        Rt_next = (wcl[i + 1] - wcl[i]) / wcl[i]

        s1 = sign_eps(Rt)
        s2 = sign_eps(Rt_next)

        changed = (s1 != 0) and (s2 != 0) and (s1 != s2)  # Marks a local reversal only when adjacent returns have non-zero opposite signs.

        if abs(Rt) > GAIN and changed:
            if Rt > 0.0: DIR =  1
            else:        DIR = -1

            for j in range(0, i): order[j] = float(DIR)
            ind  = i
            LAST = DIR
            break

    if LAST == 0:
        msg = f'\t no transition found'
        console.print(Text(msg,style=style1))
        sys.exit()

    while ind < n_data - 2:
        found = False

        for i in range(ind + 1, n_data - 1):
            Rt = (wcl[i] - wcl[ind]) / wcl[ind]
            Rt_next = (wcl[i + 1] - wcl[i]) / wcl[i]

            s1 = sign_eps(Rt)
            s2 = sign_eps(Rt_next)

            changed = (s1 != 0) and (s2 != 0) and (s1 != s2)

            DIR = 0

            if LAST == 1 and changed:
                if Rt > 0.0  : DIR =  1
                if Rt < -GAIN: DIR = -1

            if LAST == -1 and changed:
                if Rt < 0.0 : DIR = -1
                if Rt > GAIN: DIR =  1

            if DIR != 0:
                for j in range(ind, i): order[j] = float(DIR)
                ind   = i
                LAST  = DIR
                found = True
                break

        if not found: break

    for j in range(ind, n_data): order[j] = float(LAST)

#   order = ((order + 1) // 2).astype(int)  # -1 -> 0, 1 -> 1
    order[order == -1] = 0  # Maps short labels from -1 to class 0 for binary classification.
    if out_file:
        idx = np.arange(n_data, dtype=np.float64)
        out = np.column_stack([idx, order.astype(np.float64)])
        np.savetxt(out_file, out, fmt='%.3f\t%.3f')
   
    msg = f'\t out file: {out_file} is ready'
    console.print(Text(msg,style=style1))

    return order.astype(float)   # or int8
##################################################################################
def GET_XY(X_file='TI.csv', Fname='NoName.h5', nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, TIP=3, LIVE=False, drop_cols=None):  # Constructs rolling 2D feature windows and caches them in HDF5 format.
    import E_FILE
    import E_DATA_AUX
    import E_NUMBA_NORM
    import sys
    import os
    import time
    import gc
    import numpy as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg     = f'\nfrom GET_XY function in E_DATA.py:'
    console.print(Text(msg,style=style3))
    
    base_path = str(Path(Fname).parent)
    name      = Path(Fname).stem
    F_path    = os.path.join(base_path, 'DATA')
    COND      = E_FILE.should_Write(file1=X_file, file2=Fname, recent_sec=60)
    os.makedirs(F_path, exist_ok=True)
    
    if os.path.exists(Fname) and not COND and not LIVE:
        X_ARR = E_FILE.read1_h5(Fname)
        X_ARR = X_ARR.astype(np.float32, copy=False)
        nDATA, nROW, nCOL = X_ARR.shape

        for i in range(nDATA-4,nDATA):
            out_path = os.path.join(F_path, f'DATA_{i}.csv')
            np.savetxt(out_path, X_ARR[i], delimiter=',', fmt='%.6f')
        '''
        nR=48
        N1,N2,N3 = X_ARR.shape
        for i in range(N1-1):
            X_ARR[i,:   , :] = X_ARR[i+1,:   , :]
            X_ARR[i,nR-1, :] = X_ARR[i  ,nR-2, :] #.  ESKIYE DONDURMELISIN !!!!!!!!!!!!!!!!!
            X_ARR[i,nR  , :] = X_ARR[i  ,nR-2, :] #.  ESKIYE DONDURMELISIN !!!!!!!!!!!!!!!!!
        '''
        gc.collect()
        return X_ARR
    ###########################################
    X = E_FILE.readX_csv(X_file)
    if X.shape[0] < nR:
        msg = f'\t ValueError: {X.shape[0]} < {nR}'
        console.print(Text(msg,style=style1))
        sys.exit()

    if drop_cols is not None:
        ncol     = X.shape[1]
        drop_set = set()
        for i in drop_cols:
            if i >= 0: j = i
            else     : j = ncol + i
            if 0 <= j < ncol: drop_set.add(j)
        keep_cols = []
        for i in range(ncol):
            if i not in drop_set: keep_cols.append(i)
        X = X[:, keep_cols]
#    if drop_cols is not None:
#        drop_set  = {i for i in drop_cols if 0 <= i < X.shape[1]}
#        keep_cols = [i for i in range(X.shape[1]) if i not in drop_set]
#        X         = X[:, keep_cols]

    '''
    X   = X.astype(np.float32, copy=False)
    Xtr = X[:-15000].astype(np.float64, copy=True)
    mu  = np.mean(Xtr, axis = 0, keepdims=True).astype(np.float32)
    sg  = np.std (Xtr, axis = 0, keepdims=True).astype(np.float32)
    sg  = np.where(sg == 0.0, 1.0, sg)  # avoid division by zero
    X   = (X - mu) / sg
    '''
    # -----------------------------------------------------
    nROW   = X.shape[0]
    nCOL   = X.shape[1]
    nC     = nCOL
    newR   = nR + Rup + Rdown
    newC   = nC + Cleft + Cright
    X_ARR  = np.zeros((nROW, newR, newC), dtype=np.float32)  # Preallocates the complete time-feature tensor for all samples.
    TMP    = np.empty((nR, nC), dtype=np.float32)
    window = np.arange(nR)-(nR-1) #   [... -4 -3 -2 -1 0]
    ###########################################
    if LIVE == True:
        inds = window + (nROW-1)
        TMP  = X[inds]
        if   TIP == 1: TMP = E_DATA_AUX.minmax_rowwise(TMP)
        elif TIP == 2: TMP = E_DATA_AUX.minmax_colwise(TMP)
        elif TIP == 3: TMP = E_DATA_AUX.normalize_rowwise(TMP)
        elif TIP == 4: TMP = E_DATA_AUX.normalize_colwise(TMP)
        elif TIP == 5: TMP = E_DATA_AUX.normalize_rowwise_centered(TMP)
        elif TIP == 6: TMP = E_DATA_AUX.normalize_colwise_centered(TMP)
        X_ARR = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)
        X_ARR = np.round(X_ARR,5)
        X_ARR = X_ARR.astype(np.float32)

        out_path = os.path.join(F_path, 'LIVE_' + name + '.csv')
        np.savetxt(out_path, X_ARR, delimiter=',', fmt='%.6f')
        return X_ARR
        
    for i in range(nR,nROW):
        inds = window + i
        TMP  = X[inds]
        '''
        # ROWWISE
        row = TMP[0]
        mn  = row.min()
        mx  = row.max()
        rng = mx - mn
        if rng == 0: TMP[0] = 0.0
        else: TMP[0] = (row - mn) / rng
        #COLWISE
        col = TMP[:, 0]
        mn = col.min()
        mx = col.max()
        rng = mx - mn
        if rng == 0: TMP[:, 0] = 0.0
        else: TMP[:, 0] = (col - mn) / rng
        '''
        if   TIP == 1: TMP = E_NUMBA_NORM.minmax_rowwise(TMP)
        elif TIP == 2: TMP = E_NUMBA_NORM.minmax_colwise(TMP)
        elif TIP == 3: TMP = E_NUMBA_NORM.normalize_rowwise(TMP)
        elif TIP == 4: TMP = E_NUMBA_NORM.normalize_colwise(TMP)
        elif TIP == 5: TMP = E_NUMBA_NORM.normalize_rowwise_centered(TMP)
        elif TIP == 6: TMP = E_NUMBA_NORM.normalize_colwise_centered(TMP)
        X_ARR[i] = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)  # Stores the normalized and reflection-padded rolling feature window.
    del X
    gc.collect()
    E_FILE.write1_h5(Fname, X_ARR)  # Caches the generated tensor to avoid rebuilding it on subsequent runs.
    return X_ARR
##################################################################################
def LOAD_INTER(X_file='TI.csv', Fname='InterNoName.h5', MODEL_BASE = None ,nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, TIP=3, LIVE=False):  # Loads or creates intermediate neural-network feature representations.
    import E_FILE
    import E_MODEL_AUX
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom LOAD_INTER function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    if MODEL_BASE == None :
        msg = f'\t from LOAD_INTER function:'
        console.print(Text(msg,style=style1))
        sys.exit('')
    if Path(Fname).exists():
        msg = f'\t {Fname} exists'
        console.print(Text(msg,style=style2))
    else:
        DATA_args = {'nR': nR, 'Rup': Rup, 'Rdown': Rdown, 'Cleft': Cleft, 'Cright': Cright,}
        X = GET_XY(X_file, Fname, **DATA_args, TIP=TIP, LIVE=False)
        nDATA, nROW, nCOL = X.shape
        X = X.reshape(nDATA,nROW,nCOL,1)
        layer_name = 'Flat' #Dense_6a
        E_MODEL_AUX.EXTRACT_INTERMEDIATE(MODEL_BASE,Fname,X,layer_name)  # Extracts and stores the selected internal neural-network layer output.
        del X
        gc.collect()
    X = E_FILE.read1_h5(Fname)
    return X
##################################################################################
def LOAD_ASSET(fname):  # Loads OHLCV market data and converts Unix timestamps to a UTC DatetimeIndex.
    import pandas as pd
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom LOAD_ASSET function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    base = ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']
    
    def auto_unix_to_datetime(x):
        x = pd.to_numeric(x, errors='coerce')
        is_ms = x.abs() > 1e11

        out = pd.Series(pd.NaT, index=x.index, dtype='datetime64[ns, UTC]')
        out.loc[is_ms] = pd.to_datetime(x.loc[is_ms], unit='ms', utc=True)
        out.loc[~is_ms] = pd.to_datetime(x.loc[~is_ms], unit='s', utc=True)
        return out

    if Path(fname).exists():
        ASSET = pd.read_csv(fname, sep='\t')
        ASSET = ASSET[base]
#        ASSET['T_STAMP'] = pd.to_datetime(ASSET['T_STAMP'], unit='ms', utc=True)
#        ASSET['T_STAMP'] = pd.to_datetime(ASSET['T_STAMP'], unit='s', utc=True)
        ASSET['T_STAMP'] = auto_unix_to_datetime(ASSET['T_STAMP'])  # Automatically handles timestamps expressed in either seconds or milliseconds.
        ASSET = ASSET.set_index('T_STAMP')
#       ASSET = ASSET[['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume']]
#       ASSET['T_STAMP'] = pd.to_datetime(ASSET['T_STAMP'], unit='ms', utc=True)
#       ASSET = ASSET.set_index('T_STAMP')
        msg = f'\t {fname} is loaded'
        console.print(Text(msg,style=style2))
    else:
        msg = f'\t {fname} not found'
        console.print(Text(msg,style=style1))
        sys.exit()
    return ASSET
##################################################################################
def LOAD_TI_DATA(base_path = None, verbose = True):  # Loads and concatenates the legacy momentum, overlap, and residual technical-indicator groups.
    import os
    import pandas as pd
    import numpy  as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom LOAD_TI_DATA function in E_DATA.py:'
    console.print(Text(msg0,style=style3))
    
    df_mom  = pd.read_csv(os.path.join(base_path, 'TI_MOMENT.csv' ), sep='\t')
    df_ovl  = pd.read_csv(os.path.join(base_path, 'TI_OVERLAP.csv'), sep='\t')
    df_rest = pd.read_csv(os.path.join(base_path, 'TI_REST.csv'   ), sep='\t')
    if verbose == True:
        msg0    = f'\nfrom LOAD_TI_DATA function:'
        console.print(Text(msg0,style=style3))
#       print(df_mom.head())
        console.print(Text('{df_mom.head()}',style=style2))
        msg1 = f'\t df_mom shape : {df_mom.shape}'
        msg2 = f'\t df_ovl shape : {df_ovl.shape}'
        msg3 = f'\t df_rest shape: {df_rest.shape}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
    # --- sanity check ---
    assert len(df_mom) == len(df_ovl) == len(df_rest)
    # --- drop duplicated columns (keep once) ---
    drop_cols = ['T_STAMP', 'Close', 'Volume']
    df_mom_f  = df_mom.drop(columns=drop_cols)
    df_ovl_f  = df_ovl.drop(columns=drop_cols)
    df_rest_f = df_rest.drop(columns=drop_cols)
    # --- concatenate all features ---
    X_df   = pd.concat([df_mom_f, df_ovl_f, df_rest_f], axis=1)
    X_DATA = X_df.to_numpy(dtype=np.float32, copy=False)  # Converts the combined feature table to the float32 matrix consumed by models.
    return X_DATA
##################################################################################
