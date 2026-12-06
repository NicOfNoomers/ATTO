// Coil-current probe on a Seeed XIAO SAMD21 ("COIL_SENSE_XIAO"), v1.2 (6 Dec 2026).
// History: v1 (27 Nov, ATTO g-test feba210); v1.1 chunked USB writes (v1 sent 0 data bytes for N > ~8000);
// v1.2 announces itself (the lab PC has several 2886:802F XIAOs, e.g. the pump driver on COM3), default SAMPLEN 32
// (bench test 6 Dec: SAMPLEN 1 over-reads once the gain stage is used), reports its chip ID and the scale.
//
// Wiring (a SPARE XIAO, never the pump driver):
//   shunt (~1 ohm) in ONE coil lead, short wires; sense wires on the resistor legs.
//   shunt end A -- 1 kohm -- A1 (PA04, AIN4, positive input);  shunt end B -- 1 kohm -- A0 (PA02, AIN0, negative).
//   XIAO GND -- driver GND. Power the XIAO (USB) BEFORE the drive starts. Inputs must stay within 0..3.3 V.
//
// ADC: differential, 12-bit signed, internal 1.0 V reference, gain 1/2/4/8/16.
//   Scale (measured 6 Dec against a PPK2): 1 count = 1.0 V / (4096 x gain)  -> gain 8: 30.5 uV per count.
//   Offset about -2 mV (constant): subtract it using a zero capture or the off phase.
//
// Announcement: the probe prints, every 1 s,
//   "COIL_SENSE_XIAO v1.2 id=<chip id> n=<N> gain=<G> samplen=<S> uV_per_count=<x> fs_hint=<Hz>"
//   (a) after power-up, while the port is open and no byte has been received yet, and
//   (b) ALWAYS while the host has the port open at ANNOUNCE_BAUD (31250) - the "knock". Windows does not drop DTR
//       when a port closes, so (a) alone cannot see a re-open; opening at 31250 needs no bytes written.
// A detector therefore opens 2886:802F ports at 31250 baud and READS ONLY. Never use 1200 baud: that is the SAMD
// "1200 bps touch" and resets a XIAO (also the pump driver) into its bootloader. Normal clients use 115200.
//
// Serial commands (USB CDC, any baud):
//   c        capture N samples -> "CAP n=<N> us=<elapsed_us> gain=<g> ref_mv=1000 t_ms=<millis>\n", 2N bytes int16 LE,
//            then "\nEND\n"
//   n<N>     set N (100..12000)          -> "OK n=<N>"
//   g<G>     set gain (1,2,4,8,16)       -> "OK gain=<G>"
//   s<S>     set SAMPLEN (0..63)         -> "OK samplen=<S>"
//   ?        identity line (same text as the announcement)
#include <Arduino.h>
#include "wiring_private.h"

static const char *VERSION = "v1.2";
static const uint16_t NMAX = 12000;
static int16_t buf[NMAX];
static uint16_t nsamp = 10000;
static uint8_t gain = 8;
static uint8_t samplen = 32;
static bool wasOpen = false, talked = false;
static uint32_t lastAnnounce = 0;
static float fsHint = 0;                                 // last measured sample rate

static void adcSync() { while (ADC->STATUS.bit.SYNCBUSY) {} }

static uint32_t gainBits(uint8_t g) {
  switch (g) {
    case 1: return ADC_INPUTCTRL_GAIN_1X;
    case 2: return ADC_INPUTCTRL_GAIN_2X;
    case 4: return ADC_INPUTCTRL_GAIN_4X;
    case 16: return ADC_INPUTCTRL_GAIN_16X;
    default: return ADC_INPUTCTRL_GAIN_8X;
  }
}

static void adcSetup() {
  pinPeripheral(A0, PIO_ANALOG);
  pinPeripheral(A1, PIO_ANALOG);
  SYSCTRL->VREF.reg |= SYSCTRL_VREF_BGOUTEN;
  ADC->CTRLA.bit.ENABLE = 0;
  adcSync();
  ADC->REFCTRL.reg = ADC_REFCTRL_REFSEL_INT1V;
  ADC->INPUTCTRL.reg = ADC_INPUTCTRL_MUXPOS_PIN4 | ADC_INPUTCTRL_MUXNEG_PIN0 | gainBits(gain);
  adcSync();
  ADC->CTRLB.reg = ADC_CTRLB_PRESCALER_DIV32 | ADC_CTRLB_RESSEL_12BIT | ADC_CTRLB_DIFFMODE | ADC_CTRLB_FREERUN;
  adcSync();
  ADC->SAMPCTRL.reg = ADC_SAMPCTRL_SAMPLEN(samplen);
  ADC->AVGCTRL.reg = 0;
  adcSync();
  ADC->CTRLA.bit.ENABLE = 1;
  adcSync();
  ADC->SWTRIG.bit.START = 1;
  adcSync();
}

static inline int16_t readSigned12() {
  while (!ADC->INTFLAG.bit.RESRDY) {}
  uint16_t r = ADC->RESULT.reg;
  int16_t v = (int16_t)(r & 0x0FFF);
  if (v & 0x0800) v |= (int16_t)0xF000;
  return v;
}

static void printChipId() {                               // SAMD21 128-bit serial number
  const uint32_t *w[4] = {(uint32_t *)0x0080A00C, (uint32_t *)0x0080A040, (uint32_t *)0x0080A044, (uint32_t *)0x0080A048};
  char hex[9];
  for (uint8_t k = 0; k < 4; k++) { snprintf(hex, sizeof hex, "%08lX", (unsigned long)*w[k]); Serial.print(hex); }
}

static void identity() {
  Serial.print("COIL_SENSE_XIAO "); Serial.print(VERSION);
  Serial.print(" id="); printChipId();
  Serial.print(" n="); Serial.print(nsamp);
  Serial.print(" gain="); Serial.print(gain);
  Serial.print(" samplen="); Serial.print(samplen);
  Serial.print(" uV_per_count="); Serial.print(1.0e6f / (4096.0f * gain), 2);
  Serial.print(" fs_hint="); Serial.println((long)fsHint);
}

static void capture() {
  for (uint8_t k = 0; k < 4; k++) (void)readSigned12();
  uint32_t t_ms = millis();
  uint32_t t0 = micros();
  for (uint16_t i = 0; i < nsamp; i++) buf[i] = readSigned12();
  uint32_t us = micros() - t0;
  fsHint = us ? nsamp * 1.0e6f / us : 0;
  Serial.print("CAP n="); Serial.print(nsamp);
  Serial.print(" us="); Serial.print(us);
  Serial.print(" gain="); Serial.print(gain);
  Serial.print(" ref_mv=1000 t_ms="); Serial.print(t_ms);
  Serial.print("\n");
  const uint8_t *p = (const uint8_t *)buf;               // 256-byte chunks (v1.1 fix)
  size_t left = (size_t)nsamp * 2;
  uint32_t t_stall = millis();
  while (left > 0) {
    size_t k = left > 256 ? 256 : left;
    size_t w = Serial.write(p, k);
    if (w == 0) { if (millis() - t_stall > 2000) break; delay(1); continue; }
    t_stall = millis();
    p += w; left -= w;
  }
  Serial.print("\nEND\n");
}

void setup() {
  Serial.begin(115200);
  adcSetup();
}

static const uint32_t ANNOUNCE_BAUD = 31250;

void loop() {
  bool open = (bool)Serial;                              // DTR set by the host
  bool knock = open && Serial.baud() == ANNOUNCE_BAUD;   // detector opened the port at the knock baud
  if (open && !wasOpen) { talked = false; lastAnnounce = millis() - 1000; }
  wasOpen = open;
  if (open && (!talked || knock) && millis() - lastAnnounce >= 1000) { identity(); lastAnnounce = millis(); }

  if (!Serial.available()) return;
  talked = true;                                         // any byte from the host stops the announcements
  char c = Serial.read();
  if (c == 'c') {
    capture();
  } else if (c == 'n' || c == 'g' || c == 's') {
    long v = Serial.parseInt();
    if (c == 'n' && v >= 100 && v <= NMAX) { nsamp = (uint16_t)v; Serial.print("OK n="); Serial.println(nsamp); }
    else if (c == 'g' && (v == 1 || v == 2 || v == 4 || v == 8 || v == 16)) {
      gain = (uint8_t)v; adcSetup(); Serial.print("OK gain="); Serial.println(gain);
    } else if (c == 's' && v >= 0 && v <= 63) {
      samplen = (uint8_t)v; adcSetup(); Serial.print("OK samplen="); Serial.println(samplen);
    } else { Serial.println("ERR value"); }
  } else if (c == '?') {
    identity();
  }
}
