"""Only tests relevant to this article; historical search/protocol lifecycle tests are excluded."""


def test_names():
    names = ['tests.unit.test_mamdani', 'tests.test_temporal_banks']
    selected = {
        'tests.unit.test_tank_play_reset.TankPlayResetTests': [
            'test_reset_guard_uses_strict_documented_sign_conditions',
            'test_reset_is_only_before_one_existing_play_step',
            'test_feedforward_correction_clip_preserves_original_operation_order',
            'test_legacy_metric_builder_smoke_has_required_projection_arrays',
            'test_reset_does_not_change_dynamic_step_clock_or_input_sources'],
        'tests.unit.test_tank_mamdani_reset_confirmation.MamdaniResetConfirmationTests': [
            'test_frozen_roster_is_exactly_36_with_common_gamma',
            'test_pfc_only_physical_gate_reports_three_metric_effects_and_tradeoff'],
        'tests.unit.test_tank_mamdani_reset_comparison.MamdaniResetComparisonTests': [
            'test_candidate_factories_are_same_profile_and_it2_width_is_fixed_without_simulation',
            'test_admissibility_selection_no_fallback_and_deterministic_ties',
            'test_pairwise_adverse_ties_dominance_and_relative_gate'],
        'tests.unit.test_tank_play_reset_factorial.TankPlayResetFactorialTests': [
            'test_factorial_is_exactly_s0_on_saved_confirmation_cases',
            'test_interaction_is_per_case_absolute_and_matches_both_identities',
            'test_stationary_factory_and_no_reset_single_play_under_would_reset_guard',
            'test_interaction_median_is_aggregated_after_per_case_differencing'],
        'tests.unit.test_tank_measured_rate_robustness.MeasuredRateEstimatorTests': [
            'test_delayed_channel_has_no_early_delivery_and_first_maturity_is_tick_six',
            'test_estimator_api_accepts_only_delivered_measurement_fields',
            'test_raw_level_sensor_sign_and_driver_preserve_error',
            'test_trace_roster_is_unique_and_includes_validation_inputs',
            'test_reset_is_strict_and_one_play_update_is_called_once',
            'test_controller_factories_keep_stationary_clock_at_zero'],
    }
    for cls, methods in selected.items():
        names.extend(cls + '.' + method for method in methods)
    return names
