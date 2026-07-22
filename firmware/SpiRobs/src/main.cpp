#include <Arduino.h>
#include "NetworkConsole.h"

#if defined(SPIROBS_MODE_CONSTANT_FORCE)
#include "modes/ConstantForceMode.h"
#define SPIROBS_ACTIVE_MODE spirobs::constant_force_mode
#elif defined(SPIROBS_MODE_CURRENT_PLOTTER_TEST)
#include "modes/CurrentPlotterTestMode.h"
#define SPIROBS_ACTIVE_MODE spirobs::current_plotter_test_mode
#elif defined(SPIROBS_MODE_LOAD_CELL_PLOTTER)
#include "modes/LoadCellPlotterMode.h"
#define SPIROBS_ACTIVE_MODE spirobs::load_cell_plotter_mode
#elif defined(SPIROBS_MODE_ENCODER_PLOTTER)
#include "modes/EncoderPlotterMode.h"
#define SPIROBS_ACTIVE_MODE spirobs::encoder_plotter_mode
#else
#error "Select a firmware mode in platformio.ini build_flags"
#endif

void setup() {
  SPIROBS_ACTIVE_MODE::setup();
  spirobs::networkConsole().begin("spirobs");
}

void loop() {
  spirobs::networkConsole().loop();
  SPIROBS_ACTIVE_MODE::loop();
  spirobs::networkConsole().loop();
}
