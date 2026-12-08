* Changed eager rendered-sensor updates to prepare all due poses, submit shared captures, and then
  publish each sensor's observations. Camera tensor processors run after image readback.
