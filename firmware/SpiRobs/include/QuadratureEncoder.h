#pragma once

#include <Arduino.h>

namespace spirobs {

class QuadratureEncoder {
 public:
  QuadratureEncoder(uint8_t channelAPin, uint8_t channelBPin);

  void begin();
  int32_t count() const;
  uint32_t invalidTransitions() const;

 private:
  static void IRAM_ATTR interruptThunk(void* argument);
  void IRAM_ATTR update();
  uint8_t IRAM_ATTR readState() const;

  uint8_t channelAPin_;
  uint8_t channelBPin_;
  volatile int32_t count_ = 0;
  volatile uint32_t invalidTransitions_ = 0;
  volatile uint8_t previousState_ = 0;
};

}  // namespace spirobs
