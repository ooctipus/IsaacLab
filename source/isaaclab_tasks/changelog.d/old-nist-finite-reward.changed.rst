* Changed the historical NIST variant experiment to finite 25-second episodes with gamma 1,
  success weight 100, and a compensated failure weight of -20. The return critic observes
  remaining time and control budget; actor inputs, assets, reset sampling, and global noise
  remain those of the historical baseline.
