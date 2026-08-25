# CSI Analyser — ESP32 (DevKit V1)

This project collects, processes, and visualizes **WiFi Channel State Information (CSI)**
captured by an **ESP32 DevKit V1** (using Espressif's `esp-csi` examples), and
provides several Python tools to view it live, log it to CSV, and (optionally)
sync it with a camera/pose stream for dataset building.

The ESP32 does the actual WiFi sniffing/CSI extraction (via ESP-IDF firmware),
and streams `CSI_DATA` lines over serial (USB-UART). The scripts in this repo
read that serial stream on a PC and turn it into plots / CSV files / a
Streamlit dashboard.

---

## 1. Repository structure

```
csi_analyser/
├── allplot.py            # Live matplotlib "god view": shows every stage of the
│                          # CSI processing pipeline (raw → averaged → calibrated
│                          # → outlier-rejected → smoothed) at once, for amplitude,
│                          # phase, I/Q plane, and per-subcarrier time series.
│
├── csi_avg_rt.py          # Simpler live matplotlib plotter: averages amplitude/phase
│                          # over a time window and re-plots every --window seconds.
│
├── csi_rt_cld.py          # Improved live plotter: per-packet phase unwrap + detrend
│                          # BEFORE averaging (fixes "random jump" bug in csi_avg_rt.py),
│                          # plus MAD outlier rejection and circular EMA smoothing.
│
├── rssi_viss.py           # Minimal terminal tool: just prints raw, unmodified RSSI
│                          # values as they arrive (rate-limited for readability).
│
├── collect_csi.py         # Standalone CSV logger: connects to the ESP32, parses
│                          # CSI_DATA lines, computes amplitude/phase, and saves a
│                          # dataset CSV named after a fixed object distance
│                          # (e.g. dataset/10cm.csv). Useful for distance/gesture
│                          # datasets.
│
├── open_cv.py             # Small helper: opens a phone/IP-camera MJPEG stream
│                          # (e.g. via "IP Webcam" app) with OpenCV, as a stepping
│                          # stone toward pose-tracking (OpenPose/MediaPipe).
│
├── data_collect/
│   └── collect.py         # Synchronized dual-stream collector: runs the CSI serial
│                          # reader AND a MediaPipe pose-landmarker camera reader on
│                          # a shared clock (t0), writing "<session>_csi.csv" and
│                          # "<session>_pose.csv" so they can be time-aligned later
│                          # (e.g. with pandas.merge_asof).
│
├── data/
│   ├── csi_viewer5.py      # Streamlit dashboard. Two modes: (1) load & overlay
│   │                       # multiple *_csi.csv files, or (2) live view straight
│   │                       # off the serial port (or replaying a CSV). Includes the
│   │                       # full preprocessing pipeline (trim edges, unwrap,
│   │                       # detrend, outlier rejection, EMA smoothing, baseline/
│   │                       # delta mode) plus an optional Butterworth band-pass
│   │                       # filter for isolating periodic motion (breathing,
│   │                       # heartbeat, walking).
│   └── data/               # Empty folder — default place to drop/collect CSV
│                          # datasets used by the viewer.
│
├── csi_scaler.pkl          # A pickled scaler (e.g. scikit-learn StandardScaler/
│                          # MinMaxScaler) for normalizing CSI features before
│                          # feeding them into a ML model. Load with `joblib.load()`
│                          # or `pickle.load()` — keep it in sync with whatever
│                          # feature order was used when it was fit.
│
└── requirements.txt        # Python dependencies (see §7).
```

**Note:** this repo only contains the **PC-side Python tools**. The ESP32
**firmware** lives separately, in Espressif's `esp-csi` repository
(`~/esp-csi/examples/get-started/csi_recv` and `csi_recv_router` in the
commands below) — you flash that onto the board with ESP-IDF, and then point
these Python scripts at whatever serial port the board enumerates as.

---

## 2. Prerequisites — ESP-IDF

You need **ESP-IDF** (Espressif's official SDK/toolchain) installed to build
and flash the ESP32 firmware. Install it once following Espressif's official
guide, which sets it up under `~/esp/esp-idf`.

**Every time you open a new terminal** and want to use `idf.py`, you must
re-export the IDF environment (it does not persist across terminal sessions):

```bash
. ~/esp/esp-idf/export.sh
```

(`source ~/esp/esp-idf/export.sh` works identically.) You'll know it worked
because `idf.py --version` will return a version instead of "command not
found". If you forget this step, every `idf.py` command below will fail.

You'll also need the `esp-csi` example repository (Espressif's CSI examples),
cloned separately, e.g. into `~/esp-csi`.

---

## 3. Flashing the ESP32 — basic guide

Always run these from inside the specific example's folder, and always
`export.sh` first (§2).

### 3.1 Erase flash (clean slate)

Useful when the board is misbehaving, has old/incompatible firmware, or
you're switching examples and want to be sure nothing stale is left over:

```bash
idf.py -p /dev/ttyUSB0 erase-flash
```

### 3.2 Set the target chip

Only needed once per project folder (or after `fullclean`):

```bash
idf.py set-target esp32
```

### 3.3 Build + flash

```bash
idf.py -p /dev/ttyUSB0 -b 921600 flash
```

- `-p /dev/ttyUSB0` → the serial port the board is connected to (§4).
- `-b 921600` → the **flashing** baud rate (fast, for uploading firmware).
  This is separate from the **monitor/runtime** baud rate used once the
  firmware is running (§5) — don't confuse the two (see §6).

### 3.4 Monitor the running firmware

```bash
idf.py -p /dev/ttyUSB0 monitor -b 921600
```

This opens a live serial console showing whatever the firmware prints
(including `CSI_DATA` lines). Exit with `Ctrl+]`.

You can combine build+flash+monitor in one command: `idf.py -p /dev/ttyUSB0 -b 921600 flash monitor`.

---

## 4. Choosing what your ESP32 does — receiver roles

`esp-csi`'s `get-started` examples let you flash the **same ESP32 hardware**
for different roles depending on what it should extract CSI from:

- **`csi_recv`** — the ESP32 creates its own WiFi and a *second* ESP32
  (running the matching sender/`csi_send` example) connects to it; CSI is
  extracted from packets exchanged directly between the two ESP32s.

  ```bash
  cd ~/esp-csi/examples/get-started/csi_recv
  idf.py set-target esp32
  idf.py -p /dev/ttyUSB0 -b 921600 flash
  ```

- **`csi_recv_router`** — the ESP32 instead connects to your **existing WiFi
  router** as a station, and extracts CSI from the traffic between itself and
  the router. Before flashing, configure your router's SSID/password for this
  example (via `idf.py menuconfig`, under the example's WiFi configuration
  menu, or by editing the example's `main` source/`sdkconfig` — check the
  example's `README` for the exact option names, they vary slightly by
  `esp-csi` version).

  ```bash
  cd ~/esp-csi/examples/get-started/csi_recv_router
  idf.py set-target esp32
  idf.py -p /dev/ttyUSB0 -b 921600 flash
  idf.py -p /dev/ttyUSB0 monitor -b 921600
  ```

Pick whichever role matches your setup: ESP32-to-ESP32 (`csi_recv`, more
controlled, good for lab/experiments) or ESP32-to-router (`csi_recv_router`,
uses infrastructure you already have, good for "ambient sensing" style
setups where you don't want a dedicated transmitter board).

---

## 5. Serial ports — Linux vs Windows, and how to find yours

The board shows up as a **serial (UART) device** over USB, but the device
name/format differs by OS.

### Linux

- Typically appears as `/dev/ttyUSB0`, `/dev/ttyUSB1`, ... (CP2102/CH340
  USB-UART chips — most common on ESP32 DevKit V1 boards) or `/dev/ttyACM0`
  for native-USB boards.
- List candidates:
  ```bash
  ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
  ```
- See it appear/disappear live when you plug/unplug the board:
  ```bash
  dmesg | tail -20
  # or, live:
  dmesg -w
  ```
- If you get a **permission denied** error opening the port, add your user
  to the `dialout` group (then log out/in, or reboot):
  ```bash
  sudo usermod -aG dialout $USER
  ```

### Windows

- Appears as `COM3`, `COM4`, `COM5`, etc. (the number is whatever Windows
  assigns, not fixed).
- Check **Device Manager → Ports (COM & LPT)** — the board shows up as
  something like "Silicon Labs CP210x USB to UART Bridge (COMx)" or
  "USB-SERIAL CH340 (COMx)". If it's missing entirely or shows a warning
  icon, install the CP210x or CH340 USB-UART driver first.
- Use that `COMx` name wherever this guide says `/dev/ttyUSB0`, e.g.
  `idf.py -p COM5 -b 921600 flash` and `python3 csi_avg_rt.py --port COM5 ...`.

### macOS (bonus)

- Appears as `/dev/cu.usbserial-XXXX` or `/dev/cu.SLAB_USBtoUART`. List with
  `ls /dev/cu.*`.

---

## 6. Common mistakes (read this before opening an issue)

The two things that break almost every "it doesn't connect" / "garbage
characters" / "nothing prints" problem:

1. **Wrong baud rate.** Flashing baud (`-b 921600` in the flash command) and
   the firmware's *runtime* baud rate must match what you use in `monitor`
   and in the Python scripts' `--baud`. If you see mojibake/garbled text in
   the terminal, the baud rate is almost certainly wrong — try `115200`
   (very common default) and `921600` (used in several commands above). Every
   Python script here defaults to one or the other, but you can always
   override with `--baud <value>`.
2. **Wrong / stale port address.** `/dev/ttyUSB0` (or `COM3`, etc.) is **not
   guaranteed to stay the same** — unplugging/replugging the board, plugging
   in a second USB-serial device, or rebooting can shift it to `ttyUSB1`,
   `COM4`, etc. Always re-check with the commands in §5 if a command that
   used to work suddenly can't find the port. Also make sure no *other*
   program (another `idf.py monitor`, another Python script, Arduino Serial
   Monitor, etc.) already has the port open — a serial port can normally
   only be used by one process at a time.

Other easy mistakes: forgetting to `. ~/esp/esp-idf/export.sh` in a fresh
terminal (§2); running `idf.py` commands from the wrong directory (must be
inside the example's folder, e.g. `csi_recv` or `csi_recv_router`); and
mixing up the **flash** baud rate with the **monitor/Python** baud rate.

---

## 7. What you get from a single CSI packet

Each line the firmware prints starts with `CSI_DATA` and is a CSV row. Based
on the `esp-csi` `csi_recv` packet layout used by this repo's parsers, a
single packet gives you:

**Per-packet metadata:**

| Field | Meaning |
|---|---|
| `seq` | Packet sequence number |
| `mac` | Source MAC address of the transmitting device |
| `rssi` | Received Signal Strength Indicator (dBm) — overall signal strength |
| `rate` | PHY data rate index of the received frame |
| `sig_mode` | Signal mode (e.g. legacy / HT / VHT) |
| `mcs` | Modulation and Coding Scheme index |
| `bandwidth` | Channel bandwidth (e.g. 20 MHz / 40 MHz) |
| `smoothing` | Whether channel smoothing was applied by the radio |
| `not_sounding` | Sounding vs. non-sounding frame flag |
| `aggregation` | Whether the frame is an aggregated MPDU |
| `stbc` | Space-Time Block Coding flag |
| `fec_coding` | Forward Error Correction coding flag (BCC vs LDPC) |
| `sgi` | Short Guard Interval flag |
| `noise_floor` | Estimated noise floor (dBm) |
| `ampdu_cnt` | A-MPDU count |
| `channel` / `secondary_channel` | Primary and secondary WiFi channel |
| `local_timestamp` | ESP32's own microsecond timestamp for the packet |
| `ant` | Antenna index used |
| `sig_len` | Length of the signal field |
| `rx_state` | Receiver state code |
| `len` | Length of the CSI data payload |
| `first_word_invalid` | Whether the first word of CSI data is flagged invalid (should usually be discarded/handled) |

**Per-packet CSI payload:**

- A raw array of signed 8-bit integers, ordered as **(imaginary, real)
  pairs — one pair per OFDM subcarrier**. Depending on bandwidth/mode this
  is typically on the order of dozens of subcarriers per packet.
- From each `(imag, real)` pair, the scripts in this repo derive, **per
  subcarrier**:
  - **Amplitude** — `sqrt(imag² + real²)`: how strongly that subcarrier's
    signal was received (affected by multipath, obstacles, motion).
  - **Phase** — `atan2(imag, real)`: the phase shift of that subcarrier
    (very sensitive to small movements/distance changes, but also to
    per-packet sampling-time offset noise — see `csi_rt_cld.py` /
    `csi_viewer5.py` for the unwrap+detrend+outlier-rejection pipeline that
    cleans this up).

So a single packet effectively gives you a **snapshot of the wireless
channel's frequency response** (amplitude + phase across many subcarriers)
plus RSSI/timing/PHY metadata — and a *sequence* of these packets over time
is what lets you detect motion, presence, breathing, distance changes, etc.

---

## 8. Running the Python tools

First, get the Python side ready — see §9 (requirements.txt) if you haven't
already. Then, with the ESP32 already flashed and plugged in (§3–§5):

**Live matplotlib "god view" (all pipeline stages at once):**
```bash
python3 allplot.py --port /dev/ttyUSB0 --baud 115200 --window 0.5
```

**Simple real-time averaging plot:**
```bash
python3 csi_avg_rt.py --port /dev/ttyUSB0 --baud 921600 --debug
```
`--debug` prints every raw serial line plus parse status — useful the first
time you connect, to confirm you're actually receiving valid `CSI_DATA`
lines (and to catch baud-rate/port mistakes from §6 immediately).

**Calibrated real-time plot (fixes the "random phase jump" issue):**
```bash
python3 csi_rt_cld.py --port /dev/ttyUSB0 --baud 921600 --window 0.5
```

**Plain RSSI terminal printer:**
```bash
python3 rssi_viss.py --port /dev/ttyUSB0 --baud 115200 --rate 5
```

**Log a CSV dataset at a fixed object distance:**
```bash
python3 collect_csi.py --distance 10 --samples 500 --port /dev/ttyUSB0 --baud 921600 --output dataset
```

**Synchronized CSI + camera pose collection:**
```bash
python3 data_collect/collect.py \
    --port /dev/ttyUSB0 --baud 921600 \
    --camera-url https://192.168.1.68:8080/video \
    --model pose_landmarker.task \
    --out-dir ./data --session run1
```
(needs `opencv-python` and `mediapipe` — see §9; `--camera-url` points at a
phone IP-camera app's MJPEG stream, e.g. "IP Webcam" on Android.)

**Streamlit dashboard (static CSV overlay or live serial view):**
```bash
cd data
streamlit run csi_viewer5.py
```
This needs `streamlit` (and `plotly`) installed — it will open in your
browser automatically (default `http://localhost:8501`). From the sidebar
you can either load/overlay multiple `*_csi.csv` files, or switch to "Live
(serial / replay)" mode and point it at `/dev/ttyUSB0` (or `COMx` on
Windows) to stream directly.

> Tip: for every script above, if `--port`/`--baud` are wrong you'll either
> get a "could not open port" error or a stream of unparsed/garbled lines —
> re-check §5 and §6 first.

---

## 9. Setting up Python dependencies (requirements.txt)

A `requirements.txt` is included with everything these scripts need.

**1. (Recommended) create a virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

**2. Install everything:**
```bash
pip install -r requirements.txt
```

**3. Run any script** as shown in §8. If you don't need the camera/pose
sync tool (`data_collect/collect.py`, `open_cv.py`), you can skip/remove the
`opencv-python` and `mediapipe` lines from `requirements.txt` — everything
else (serial reading, plotting, the Streamlit viewer) doesn't need them.

`csi_scaler.pkl` (a pre-fit scaler for ML preprocessing) needs `scikit-learn`
only if/when you actually load and apply it in your own analysis code.

---

## Quick-start checklist

1. `. ~/esp/esp-idf/export.sh` (every new terminal)
2. Find your port: `ls /dev/ttyUSB*` (Linux) or check Device Manager (Windows)
3. `cd ~/esp-csi/examples/get-started/csi_recv` (or `csi_recv_router`)
4. `idf.py -p /dev/ttyUSB0 erase-flash` (optional, if board acting up)
5. `idf.py set-target esp32`
6. `idf.py -p /dev/ttyUSB0 -b 921600 flash`
7. `idf.py -p /dev/ttyUSB0 monitor -b 921600` (confirm `CSI_DATA` lines are printing)
8. `pip install -r requirements.txt`
9. Run any Python tool from §8, pointed at the same port/baud.
