import runtime.test_vllm_glm_dynamic_smoke as t
t.test_construction_binds_every_layer()
t.test_barrier_without_pending_is_noop()
t.test_policy_growth_and_restore()
t.test_allocator_reclaim_path_is_exercised()
t.test_pressure_growth_releases_one_tranche()
t.test_pressure_restore_adopts_host_pages()
t.test_forced_smoke_switch()
print("COORD_SMOKE_OK")
