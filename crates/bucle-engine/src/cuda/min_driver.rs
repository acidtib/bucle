pub(crate) const LINUX: &[(u32, &str)] = &[
    (0, "525"),
    (1, "530"),
    (2, "535"),
    (3, "545"),
    (4, "550"),
    (5, "555"),
    (6, "560"),
    (7, "565"),
    (8, "570"),
    (9, "575"),
];

pub(crate) const WINDOWS: &[(u32, &str)] = &[
    (0, "527"),
    (1, "531"),
    (2, "536"),
    (3, "546"),
    (4, "551"),
    (5, "555.85"),
    (6, "560.76"),
    (7, "566.36"),
    (8, "570.65"),
    (9, "576.02"),
];

pub(crate) fn minimum(minor: u32, windows: bool) -> Option<&'static str> {
    let table = if windows { WINDOWS } else { LINUX };
    table
        .iter()
        .find(|(known, _)| *known == minor)
        .map(|(_, driver)| *driver)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_up_the_minimum_driver_for_each_cuda_12_minor() {
        for (minor, driver) in LINUX {
            assert_eq!(minimum(*minor, false), Some(*driver));
        }
        for (minor, driver) in WINDOWS {
            assert_eq!(minimum(*minor, true), Some(*driver));
        }
    }

    #[test]
    fn matches_the_cuda_12_driver_floors() {
        assert_eq!(minimum(0, false), Some("525"));
        assert_eq!(minimum(4, false), Some("550"));
        assert_eq!(minimum(7, false), Some("565"));
        assert_eq!(minimum(8, false), Some("570"));
        assert_eq!(minimum(9, false), Some("575"));
        assert_eq!(minimum(9, true), Some("576.02"));
        assert_eq!(minimum(10, false), None);
        assert_eq!(minimum(13, true), None);
    }
}
