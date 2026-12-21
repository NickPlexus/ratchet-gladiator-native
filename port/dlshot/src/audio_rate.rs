pub fn correction(fill: f64, target: f64, adaptive: bool) -> f64 {
    let drift = ((fill - target) / target * 0.005).clamp(-0.005, 0.005);
    if adaptive && fill < target {
        (1.0 - 0.30 * (1.0 - fill / target).clamp(0.0, 1.0)).min(1.0 + drift)
    } else {
        1.0 + drift
    }
}

// Queue growth between callbacks is an estimate: external clears or overflow can hide production.
pub fn queue_arrivals(previous_end: usize, current_start: usize) -> (u64, bool) {
    (current_start.saturating_sub(previous_end) as u64, current_start < previous_end)
}

#[cfg(test)]
mod tests {
    use super::{correction, queue_arrivals};

    #[test]
    fn arrivals_detect_external_queue_shrink() {
        assert_eq!(queue_arrivals(100, 900), (800, false));
        assert_eq!(queue_arrivals(900, 100), (0, true));
        assert_eq!(queue_arrivals(100, 100), (0, false));
    }

    #[test]
    fn correction_is_bounded_and_can_be_disabled() {
        for fill in [0.0, 800.0, 1600.0, 3200.0, 6400.0] {
            let rate = correction(fill, 3200.0, true);
            assert!((0.7..=1.005).contains(&rate));
            assert!((0.995..=1.005).contains(&correction(fill, 3200.0, false)));
        }
        assert_eq!(correction(3200.0, 3200.0, true), 1.0);
    }

    #[test]
    fn adaptation_recovers_queue_at_sustained_80_percent_production() {
        let mut fill = 1600.0;
        for _ in 0..1000 {
            fill += 48.0 * (0.8 - correction(fill, 3200.0, true));
        }
        assert!(fill > 900.0 && fill < 1300.0, "{fill}");
    }
}
