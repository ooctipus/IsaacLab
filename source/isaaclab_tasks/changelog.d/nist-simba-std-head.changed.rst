* Mirrored the NIST mean head's SimBa architecture in the separate standard-deviation head, with independent
  weights and the same width, residual blocks, activation, and normalization. Enable it with
  ``separate_std_head=True`` in place of the experimental ``std_hidden_dims`` setting.
