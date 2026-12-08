* Added :meth:`~isaaclab.renderers.RenderContext.capture` and
  :meth:`~isaaclab.renderers.RenderContext.capture_sensors`, and the
  :class:`~isaaclab.renderers.RenderedSensor` interface. Rendered sensors of any type, such as cameras and the
  OVRTX lidar, capture through the render context. Every sensor writes its pose before the context steps a
  shared engine, so one submission serves its requested sensors.
