# TinyML na Raspberry Pi Pico H
## Trabalho Prático


**Plataforma:** Raspberry Pi Pico H (RP2040)  
**Entrega:** repositório público no GitHub  
**Base:** projeto `rfid-deeplearning-pico2w` (referência conceitual — sem RFID)

---

## Contexto

O projeto base implementou um classificador embarcado para RFID usando redes neurais
quantizadas em int8. Esta proposta retira o RFID e propõe uma nova aplicação de
**TinyML** com sensores simples e baratos, mantendo o mesmo pipeline de deep learning:
treino no PC → poda → quantização → inferência bare-metal na Pico H.

A Pico H tem 264 KB de RAM, sem Wi-Fi e sem sistema operacional.
Essas restrições não são obstáculos — são o exercício.

---

## Aplicação proposta: classificador de gestos por acelerômetro

O aluno treina uma rede neural para reconhecer **3 gestos físicos** captados
pelo sensor MPU-6050 (acelerômetro + giroscópio):

| Gesto | Descrição |
|---|---|
| Repouso | Pico H parada sobre a mesa |
| Agitar | Movimento rápido de lado a lado |
| Inclinar | Rotação lenta em torno do eixo X |

A classificação é exibida em tempo real por **3 LEDs coloridos** e impressa
no terminal serial. O modelo roda direto no RP2040 em menos de 5 ms,
sem conexão de rede, sem biblioteca de ML.

---

## Componentes necessários


| Componente | Qtd | Preço aprox. | Finalidade |
|---|---|---|---|
| Raspberry Pi Pico H | 1 | ~R$ 35 | Microcontrolador principal |
| Sensor MPU-6050 | 1 | ~R$ 10 | Acelerômetro + giroscópio (I2C) |
| LED verde | 1 | ~R$ 0,50 | Gesto: repouso |
| LED amarelo | 1 | ~R$ 0,50 | Gesto: agitar |
| LED vermelho | 1 | ~R$ 0,50 | Gesto: inclinar |
| Resistores 220 Ω | 3 | ~R$ 0,20 | Proteção dos LEDs |
| Breadboard 400 pontos | 1 | ~R$ 8 | Montagem sem solda |
| Jumpers macho-macho | ~10 | ~R$ 3 | Conexões |
| Cabo micro-USB | 1 | ~R$ 5 | Alimentação e programação |

> O MPU-6050 se comunica via I2C — apenas 4 fios (VCC, GND, SDA, SCL).
> Nenhuma solda necessária.

---

## Fiação

```
MPU-6050        Pico H
────────────────────────────
VCC     →  3.3V  (pino 36)
GND     →  GND   (pino 38)
SDA     →  GP4   (pino 6)
SCL     →  GP5   (pino 7)

LED verde   →  GP2 + R 220 Ω → GND
LED amarelo →  GP3 + R 220 Ω → GND
LED vermelho→  GP4... (usar GP14 se GP4 já está no I2C)
```

> Sugestão final de pinos para os LEDs: GP10 (verde), GP11 (amarelo), GP12 (vermelho).
> O MPU-6050 fica em GP4 (SDA) e GP5 (SCL) usando I2C0.

---

## Pipeline TinyML

```
1. Coleta       Gravar janelas de 50 amostras (ax, ay, az) via serial
      ↓
2. Treino       MLP simples no PC: Dense(32,ReLU) → Dense(16,ReLU) → Dense(3,Softmax)
      ↓
3. Poda         Zerar pesos com |w| < 0.05
      ↓
4. Quantização  float32 → int8 (escala simétrica por camada)
      ↓
5. Export       model.py autocontido com literais int8 + predict()
      ↓
6. Inferência   Pico H: < 5 ms, 0 dependências externas
```

### Por que MLP e não LSTM?

A LSTM do projeto base é ideal para sequências temporais longas (histórico de acessos).
Para gestos curtos (50 amostras = ~250 ms a 200 Hz), uma **MLP com janela achatada**
é suficiente, mais simples de implementar e cabe com mais folga nos 264 KB da Pico H.

O aluno pode, como extensão, comparar MLP vs LSTM e documentar a diferença.

---



### Ambiente e sensor

- Flash do firmware MicroPython para RP2040:
  `https://micropython.org/download/RPI_PICO/`
- Montar circuito na breadboard
- Testar leitura do MPU-6050 no REPL:

```python
from machine import I2C, Pin
i2c = I2C(0, sda=Pin(4), scl=Pin(5), freq=400_000)
print(i2c.scan())          # deve retornar [104] (0x68)
```

- Entender as 6 saídas do sensor: `ax, ay, az, gx, gy, gz`

### Coleta de dados

- Escrever `collect.py` na Pico H: captura janelas de 50 amostras e imprime CSV
- No PC, gravar pelo menos **100 janelas por classe** via terminal serial:

```bash
python -m serial.tools.miniterm /dev/ttyUSB0 115200 | tee dataset.csv
```

- Estrutura do CSV:

```
label,ax0,ay0,az0,ax1,ay1,az1,...,ax49,ay49,az49
0,0.12,-0.03,1.01,...
1,0.88,0.92,-0.11,...
2,0.05,0.71,0.43,...
```

###  Treino, poda e quantização

Executar `train_and_export.py` no PC:

```python
# Arquitetura
# Entrada: 150 features (50 amostras × 3 eixos)
# Dense(32, ReLU) → Dense(16, ReLU) → Dense(3, Softmax)

import numpy as np

N_IN, N_H1, N_H2, N_OUT = 150, 32, 16, 3

W1 = np.random.randn(N_IN, N_H1) * np.sqrt(2/N_IN)
# ... treino com SGD ...
# ... poda: W *= (np.abs(W) >= 0.05) ...
# ... quantização: Wq = np.clip(np.round(W/scale), -128, 127).astype(np.int8) ...
# ... export: salva model.py com literais int8 ...
```

Métricas a registrar:

| Etapa | Parâmetros | Flash (B) | Acurácia val. |
|---|---|---|---|
| float32 baseline | — | — | — |
| Pós-poda | — | — | — |
| Pós-quantização int8 | — | — | — |

### Integração na Pico H

- Subir `model.py` e `main.py` via `mpremote`
- Loop principal:

```python
# main.py (esboço)
from mpu6050 import MPU6050
from machine import Pin
from model import classify
import time

sensor = MPU6050()
leds   = [Pin(10, Pin.OUT), Pin(11, Pin.OUT), Pin(12, Pin.OUT)]
LABELS = ["REPOUSO", "AGITAR", "INCLINAR"]

while True:
    window = []
    for _ in range(50):
        ax, ay, az, *_ = sensor.read()
        window += [ax/16384, ay/16384, az/16384]
        time.sleep_ms(5)          # ~200 Hz

    label, conf = classify(window)
    idx = LABELS.index(label)
    for i, led in enumerate(leds):
        led.value(i == idx)
    print(f"{label} {conf}%")
```

- Medir latência de inferência:

```python
import time
t0 = time.ticks_us()
classify(window)
print(time.ticks_diff(time.ticks_us(), t0), "us")
```

###  Entrega

- Demo ao vivo: executar os 3 gestos, LED acende corretamente
- Push no GitHub com README preenchido
- Gravar vídeo de 2 minutos e linkar no README

---

## Metas de TinyML

| Meta | Valor-alvo |
|---|---|
| Pesos int8 em flash | < 4 KB |
| Acurácia pós-quantização | ≥ 80% |
| Latência de inferência | < 5 ms |
| RAM em uso durante inferência | < 20 KB |
| Compressão vs. float32 | 4× |

---

## Entregas obrigatórias

### 1. `dataset.csv`
Mínimo de 100 janelas por classe (300 linhas), coletadas no hardware real.
Incluir no repositório — é a única prova de que o sensor foi usado.

### 2. `train_and_export.py`
Script executável no PC que lê `dataset.csv`, treina a MLP, aplica poda,
quantiza em int8 e gera `model.py`. Deve imprimir a tabela de métricas ao final.

### 3. `model.py`
Arquivo gerado automaticamente pelo script. Contém pesos int8 como literais Python
e a função `classify(window)` — sem imports externos.
**Incluir no `.gitignore`** e documentar no README como gerá-lo.

### 4. `main.py`
Código principal da Pico H. Lê o MPU-6050, chama `classify()` e aciona os LEDs.
Deve imprimir classificação e confiança no serial a cada inferência.

### 5. `README.md`
Deve conter:
- Descrição do projeto em 3–5 linhas
- Tabela de componentes com preços
- Diagrama de fiação (texto ou imagem)
- Tabela de métricas preenchida com valores reais
- Instruções de instalação (flash do firmware + upload dos arquivos)
- Link para o vídeo de demonstração

---

## Estrutura do repositório

```
tinyml-gestos-picoh/
├── README.md
├── .gitignore            ← inclui model.py e __pycache__/
├── requirements.txt      ← numpy (único requisito)
├── dataset.csv           ← dados coletados no hardware
├── train_and_export.py   ← pipeline PC: treino → poda → quant → export
└── pico/
    ├── main.py           ← loop principal (Pico H)
    ├── mpu6050.py        ← driver I2C do sensor
    └── model.py          ← gerado pelo script (no .gitignore)
```

---

## Checklist de entrega

```
[ ] README.md com tabela de métricas preenchida (valores reais)
[ ] dataset.csv com >= 300 linhas (100 por classe)
[ ] train_and_export.py executa sem erros: python train_and_export.py
[ ] model.py gerado ocupa < 4 KB
[ ] main.py sem imports de network, socket ou bibliotecas de ML
[ ] Demo ao vivo: 3 gestos, 3 LEDs, classificação correta
[ ] Pelo menos 5 commits com mensagens descritivas
[ ] .gitignore presente e correto
```

---

## Recurso único obrigatório

O firmware MicroPython para RP2040 é diferente do usado na Pico 2W:

```
https://micropython.org/download/RPI_PICO/
```

Verificar no REPL após o flash:

```python
import sys
print(sys.implementation._machine)
# saída esperada: 'Raspberry Pi Pico with RP2040'
```

---

*Proposta baseada no projeto open-source `rfid-deeplearning-pico2w` — MIT License.*
