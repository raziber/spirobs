#include "QuadratureEncoder.h"

#include <driver/gpio.h>

namespace spirobs {
namespace {

// X4 quadrature transition table indexed by previousAB:newAB.
DRAM_ATTR const int8_t kTransitionDelta[16] = {
    0, -1, 1, 0,
    1, 0, 0, -1,
    -1, 0, 0, 1,
    0, 1, -1, 0,
};

}  // namespace

QuadratureEncoder::QuadratureEncoder(uint8_t channelAPin, uint8_t channelBPin)
    : channelAPin_(channelAPin), channelBPin_(channelBPin) {}

void QuadratureEncoder::begin() {
  // ESP32 GPIO34-39 are input-only and do not provide internal pull resistors.
  pinMode(channelAPin_, channelAPin_ >= 34 ? INPUT : INPUT_PULLUP);
  pinMode(channelBPin_, channelBPin_ >= 34 ? INPUT : INPUT_PULLUP);
  previousState_ = readState();
  attachInterruptArg(digitalPinToInterrupt(channelAPin_), interruptThunk, this, CHANGE);
  attachInterruptArg(digitalPinToInterrupt(channelBPin_), interruptThunk, this, CHANGE);
}

int32_t QuadratureEncoder::count() const {
  noInterrupts();
  const int32_t value = count_;
  interrupts();
  return value;
}

uint32_t QuadratureEncoder::invalidTransitions() const {
  noInterrupts();
  const uint32_t value = invalidTransitions_;
  interrupts();
  return value;
}

void IRAM_ATTR QuadratureEncoder::interruptThunk(void* argument) {
  static_cast<QuadratureEncoder*>(argument)->update();
}

void IRAM_ATTR QuadratureEncoder::update() {
  const uint8_t nextState = readState();
  const uint8_t transition = (previousState_ << 2) | nextState;
  const int8_t delta = kTransitionDelta[transition];
  if (delta != 0) {
    count_ += delta;
  } else if (nextState != previousState_) {
    ++invalidTransitions_;
  }
  previousState_ = nextState;
}

uint8_t IRAM_ATTR QuadratureEncoder::readState() const {
  return static_cast<uint8_t>(gpio_get_level(static_cast<gpio_num_t>(channelAPin_)) << 1) |
         static_cast<uint8_t>(gpio_get_level(static_cast<gpio_num_t>(channelBPin_)));
}

}  // namespace spirobs
