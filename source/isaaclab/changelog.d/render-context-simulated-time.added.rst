* Added shared renderer batch dispatch at absolute simulation time. Temporal backends own their
  engine clocks and group capture requests by engine; existing stateless renderer overrides retain
  their ``render`` and ``render_batch`` signatures.
