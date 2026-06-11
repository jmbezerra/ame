# src/hardware/main.py
# ────────────────────────────────────────────────────────────
# Sistema RFID + Deep Learning — Raspberry Pi Pico 2W
# Freenove Ultimate Starter Kit
#
# Hardware:
#   RC522  → SPI0  (GP16/17/18/19 + RST GP20)
#   LCD    → I2C1  (GP6 SDA, GP7 SCL)
#   LED_G  → GP2   (verde  = NORMAL)
#   LED_Y  → GP3   (amarelo = SUSPEITO)
#   LED_R  → GP4   (vermelho = BLOQUEADO/desconhecido)
#   Buzzer → GP5   (alerta sonoro)
#   Botão  → GP15  (modo cadastro — segurar 3s)
#
# Upload:
#   mpremote cp src/hardware/main.py       :main.py
#   mpremote cp src/hardware/lcd_i2c.py    :lcd_i2c.py
#   mpremote cp src/hardware/rfid_rc522.py :rfid_rc522.py
#   mpremote cp src/model/model.py         :model.py
# ────────────────────────────────────────────────────────────

from machine import Pin, SPI, I2C, PWM
import time, json

from rfid_rc522 import MFRC522
from lcd_i2c    import LCD
from model      import classify, LABELS

# ── Pinos ────────────────────────────────────────────────────
spi = SPI(0, baudrate=1_000_000, polarity=0, phase=0,
          sck=Pin(18), mosi=Pin(19), miso=Pin(16))
rfid = MFRC522(spi=spi, gpioRst=Pin(20), gpioCs=Pin(17))

i2c = I2C(1, sda=Pin(6), scl=Pin(7), freq=400_000)
lcd = LCD(i2c, addr=0x27, cols=16, rows=2)

led_g  = Pin(2, Pin.OUT)
led_y  = Pin(3, Pin.OUT)
led_r  = Pin(4, Pin.OUT)
LEDS   = [led_g, led_y, led_r]

buzzer = PWM(Pin(5))
btn    = Pin(15, Pin.IN, Pin.PULL_UP)

# ── Banco de UIDs cadastrados ─────────────────────────────────
# Formato: { "UID_HEX": {"nome": "...", "historico": [...]} }
DB_FILE = "rfid_db.json"

def db_load():
    try:
        with open(DB_FILE) as f:
            return json.load(f)
    except:
        return {}

def db_save(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f)

db = db_load()

# ── Histórico temporal por cartão ─────────────────────────────
# Mantém janela deslizante dos últimos 8 acessos em memória
history = {}   # uid_hex -> lista de [hora, dia, delta_t, uid_hash]

WINDOW = 8

def update_history(uid_hex, uid_hash):
    import time as _t
    now   = _t.localtime()
    hora  = (now[3] * 3600 + now[4] * 60 + now[5])
    dia   = now[6]  # 0=seg, 6=dom

    if uid_hex not in history:
        history[uid_hex] = []

    hist = history[uid_hex]
    if hist:
        last_t = hist[-1][2] * 86400
        delta  = max(0, hora - last_t) / 86400
    else:
        delta  = 0.5  # padrão para primeiro acesso

    feat = [hora / 86400, dia / 7, delta, uid_hash / 255]
    hist.append(feat)
    if len(hist) > WINDOW:
        hist.pop(0)

    # Preenche com padding se janela incompleta
    while len(hist) < WINDOW:
        hist.insert(0, feat)

    return hist[-WINDOW:]

# ── Helpers de hardware ───────────────────────────────────────
def set_leds(idx):
    for i, led in enumerate(LEDS):
        led.value(1 if i == idx else 0)

def beep(freq=1500, ms=150):
    buzzer.freq(freq)
    buzzer.duty_u16(32768)
    time.sleep_ms(ms)
    buzzer.duty_u16(0)

def beep_alert():
    for f in [2000, 1500, 2000]:
        beep(freq=f, ms=120)
        time.sleep_ms(60)

def uid_to_hex(uid_bytes):
    return "".join(f"{b:02X}" for b in uid_bytes)

# ── Modo cadastro ─────────────────────────────────────────────
def cadastro_mode():
    lcd.clear()
    lcd.write(0, 0, "MODO CADASTRO")
    lcd.write(0, 1, "Aprox. o cartao")
    set_leds(0)
    beep(freq=1000, ms=100)

    deadline = time.ticks_add(time.ticks_ms(), 10_000)
    while time.ticks_diff(deadline, time.ticks_ms()) > 0:
        stat, tag_type = rfid.request(rfid.REQIDL)
        if stat == rfid.OK:
            stat, raw_uid = rfid.anticoll()
            if stat == rfid.OK:
                uid_hex  = uid_to_hex(raw_uid)
                uid_hash = sum(raw_uid) % 256
                if uid_hex not in db:
                    db[uid_hex] = {"nome": f"User_{uid_hex[:4]}", "hash": uid_hash}
                    db_save(db)
                    lcd.clear()
                    lcd.write(0, 0, "CADASTRADO!")
                    lcd.write(0, 1, uid_hex)
                    beep(freq=1200, ms=300)
                else:
                    lcd.clear()
                    lcd.write(0, 0, "JA CADASTRADO")
                    lcd.write(0, 1, db[uid_hex]["nome"][:16])
                    beep(freq=800, ms=200)
                time.sleep(2)
                return
        time.sleep_ms(100)

    lcd.clear()
    lcd.write(0, 0, "Timeout")
    time.sleep(1)

# ── Loop principal ─────────────────────────────────────────────
lcd.clear()
lcd.write(0, 0, "RFID+DeepLearn")
lcd.write(0, 1, "Pico 2W Pronto")
set_leds(0)
time.sleep(2)

print("Sistema RFID + Deep Learning — Pico 2W")
print("Aguardando cartao...")

BTN_HOLD_MS = 3000
btn_press_start = None

while True:
    # Verifica botão de cadastro
    if not btn.value():
        if btn_press_start is None:
            btn_press_start = time.ticks_ms()
        elif time.ticks_diff(time.ticks_ms(), btn_press_start) >= BTN_HOLD_MS:
            cadastro_mode()
            btn_press_start = None
            lcd.clear()
            lcd.write(0, 0, "Aguardando...")
            continue
    else:
        btn_press_start = None

    # Detecta cartão RFID
    stat, tag_type = rfid.request(rfid.REQIDL)
    if stat != rfid.OK:
        time.sleep_ms(100)
        continue

    stat, raw_uid = rfid.anticoll()
    if stat != rfid.OK:
        continue

    uid_hex  = uid_to_hex(raw_uid)
    uid_hash = sum(raw_uid) % 256
    t_start  = time.ticks_ms()

    # ── Verifica se está cadastrado ──────────────────────────
    if uid_hex not in db:
        set_leds(2)          # LED vermelho
        lcd.clear()
        lcd.write(0, 0, "ACESSO NEGADO")
        lcd.write(0, 1, f"UID: {uid_hex[:8]}")
        beep_alert()
        print(f"[--:--:--] UID={uid_hex}  DESCONHECIDO")
        time.sleep(2)
        lcd.clear()
        lcd.write(0, 0, "Aguardando...")
        continue

    # ── Inferência LSTM ──────────────────────────────────────
    features = update_history(uid_hex, uid_hash)
    label, conf = classify(features)
    cls_idx = LABELS.index(label)
    t_ms = time.ticks_diff(time.ticks_ms(), t_start)

    # ── Saídas de hardware ───────────────────────────────────
    set_leds(cls_idx)
    nome = db[uid_hex]["nome"][:7]

    if cls_idx == 0:
        lcd.clear()
        lcd.write(0, 0, f"LIBERADO {conf}%")
        lcd.write(0, 1, f"{nome} OK")
        beep(freq=1200, ms=100)

    elif cls_idx == 1:
        lcd.clear()
        lcd.write(0, 0, f"ATIPICO {conf}%")
        lcd.write(0, 1, f"UID:{uid_hex[:8]}")
        beep(freq=800, ms=300)

    else:
        lcd.clear()
        lcd.write(0, 0, f"BLOQUEADO {conf}%")
        lcd.write(0, 1, f"UID:{uid_hex[:8]}")
        beep_alert()

    # Log serial
    import time as t
    lt = t.localtime()
    ts = f"{lt[3]:02d}:{lt[4]:02d}:{lt[5]:02d}"
    print(f"[{ts}] UID={uid_hex}  {label:10s} conf={conf}%  T={t_ms}ms")

    time.sleep(2)
    lcd.clear()
    lcd.write(0, 0, "Aguardando...")
    set_leds(0)
