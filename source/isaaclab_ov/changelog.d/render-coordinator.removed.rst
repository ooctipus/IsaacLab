* **Breaking:** Removed ``OVRTXRenderer.render_lidar``. Capture lidars through their sensor, which
  submits the shared engine and publishes only the environments whose sampling period is due.
