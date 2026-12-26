# Bot H1 de 3 EMAs (30 / 50 / 100) para Alpaca

Implementación en Python de la estrategia de **3 EMAs (30/50/100) + ATR(14) + ADX(14)** en temporalidad **H1** para los pares `EUR/USD`, `USD/CHF`, `EUR/GBP` y `AUD/JPY`, estructurada con configuración externa (`config.json`), credenciales en `.env`, ejecución en **Alpaca Paper Trading**, registro en `logs/bot.log` y diario en `logs/trade_journal.csv`.

## Limitación importante de Alpaca con Forex

Alpaca Markets **no ofrece pares Forex spot** (solo acciones/ETFs de EE. UU., opciones y criptomonedas). Por eso el bot separa la **señal H1** (calculada sobre los pares reales vía Yahoo Finance) de la **ejecución en Alpaca**:

| Par de señal (H1) | Modo por defecto en `config.json` | Activo en Alpaca | Detalle |
| :--- | :--- | :--- | :--- |
| `EUR/USD` (`EURUSD=X`) | `alpaca_etf` | **`FXE`** | Réplica directa del euro frente al dólar (misma dirección). |
| `USD/CHF` (`USDCHF=X`) | `alpaca_etf` | **`FXF`** *(invertido)* | `FXF` replica `CHF/USD`; el bot invierte automáticamente `buy`/`sell` y el Stop Loss. |
| `EUR/GBP` (`EURGBP=X`) | `signal_only` | — | Sin ETF único 1:1 en Alpaca; se registra señal, SL y gestión en log/CSV. |
| `AUD/JPY` (`AUDJPY=X`) | `signal_only` | — | Sin ETF único 1:1 en Alpaca; opcionalmente puede mapearse a `FXA` (solo AUD) editando `config.json`. |

> Si necesitas ejecutar los 4 pares en **Forex spot 24/5**, deberás usar un bróker de Forex (p. ej., OANDA, Interactive Brokers o MetaTrader 5); el módulo `broker_alpaca.py` está aislado para que puedas reemplazar solo esa capa sin tocar la estrategia.

## Instalación rápida

```bash
cd alpaca_ema_bot
python3 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edita `.env` con tus claves de **Paper Trading** de Alpaca (`ALPACA_PAPER=true`).

## Comandos de uso

```bash
# 1. Ejecutar pruebas automatizadas (no requiere claves)
python3 -m unittest discover -v

# 2. Verificar conexión y saldo en Alpaca Paper
python3 bot.py --check-connection

# 3. Simulación segura (dry-run): analiza velas H1 reales sin enviar órdenes
python3 bot.py --dry-run

# 4. Ejecutar backtest histórico H1 (hasta 730 días vía Yahoo Finance)
python3 backtest.py --period 730d --initial-capital 50000

# 4b. Backtest con CSV propios (EURUSD.csv, USDCHF.csv, EURGBP.csv, AUDJPY.csv)
python3 backtest.py --csv-dir ./historicos_csv

# 4c. Probar el motor de backtest offline con datos sintéticos
python3 backtest.py --synthetic-demo

# 5. Ejecutar un solo ciclo H1 en Alpaca Paper Trading
python3 bot.py

# 6. Ejecutar de forma continua esperando cada cierre de vela H1
python3 bot.py --loop
```

El backtest genera automáticamente:
- `logs/backtest_trades.csv` (detalle trade por trade con R múltiple, parciales y motivo de salida).
- `logs/backtest_equity.csv` (curva de capital y *drawdown* porcentual).

## Automatización por horario (opcional)

En lugar de `--loop`, puedes programarlo en **cron (Linux/macOS)** para correr 1 minuto después de cada cierre horario de lunes a viernes:

```cron
1 * * * 1-5 cd /ruta/a/alpaca_ema_bot && /ruta/a/alpaca_ema_bot/.venv/bin/python bot.py >> logs/cron.log 2>&1
```

En **Windows**, usa el Programador de tareas (*Task Scheduler*) apuntando a `.venv\Scripts\python.exe` con argumento `bot.py` cada hora.

## Bloqueo por noticias de alto impacto

Para bloquear entradas ±30 min alrededor de noticias rojas (FOMC, NFP, CPI, BCE, BoE, SNB, RBA, BoJ), agrega entradas en `news_blackout_utc` dentro de `config.json`:

```json
"news_blackout_utc": [
  {
    "title": "US CPI",
    "currencies": ["USD"],
    "start_utc": "2026-05-13T12:00:00Z",
    "end_utc": "2026-05-13T13:00:00Z"
  }
]
```
