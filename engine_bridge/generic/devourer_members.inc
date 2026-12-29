  // 仅保留四个由专精实现的当前可见读数和公共冷却上界。不能传入自定义表达式。
  struct devourer_reads_t
  {
    std::unique_ptr<expr_t> souls, consumed, base_drain, ray_time, gcd_max;
    std::vector<const action_t*> pickups, rays;
    buff_t *maximum = nullptr, *spending = nullptr, *meta = nullptr;
  };
  std::unique_ptr<devourer_reads_t> devourer;
