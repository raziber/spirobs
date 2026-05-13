# Motor Picker local bundle

Open motor_picker.html directly in your browser.

## Files:

- motor_picker.html: the webpage/app.
- default_motors_data.js: bundled default CSV data loaded automatically at boot.
- 4project_dc_motors_with_specs_and_torque.csv: the original CSV, kept separately for editing/replacing.

Why the default data is JS instead of loading the CSV directly:
Most browsers block automatic fetch/read of a neighboring CSV when an HTML file is opened from file:// without a server. A normal script tag is allowed, so default_motors_data.js stores the CSV text outside the main HTML and lets the page boot without a server.

To update the default data later:
Replace the contents of window.DEFAULT_CSV_TEXT in default_motors_data.js, or ask ChatGPT to regenerate this file from a new CSV. Manual upload still works from the LOAD CSV button or the opening drop zone if the data file is missing.
