//! CJK device-font fallback on native desktop platforms without Fontconfig.
#[cfg(any(target_os = "macos", target_os = "windows", test))]
use super::find_device_font;
use unic_langid::LanguageIdentifier;

#[derive(Clone, Copy)]
pub(super) enum Platform {
    #[cfg(any(target_os = "macos", test))]
    MacOs,
    #[cfg(any(target_os = "windows", test))]
    Windows,
    #[cfg(any(not(any(target_os = "macos", target_os = "windows")), test))]
    Other,
}

struct CjkFamilies {
    simplified: &'static [&'static str],
    traditional: &'static [&'static str],
    common: &'static [&'static str],
    simplified_serif: &'static [&'static str],
    traditional_serif: &'static [&'static str],
}

pub(crate) fn is_traditional_chinese(locale: &LanguageIdentifier) -> bool {
    locale.language.as_str() == "zh"
        && (locale
            .script
            .is_some_and(|script| script.as_str() == "Hant")
            || (locale.script.is_none()
                && locale
                    .region
                    .is_some_and(|region| matches!(region.as_str(), "TW" | "HK" | "MO"))))
}

fn fallback_families(locale: &LanguageIdentifier, platform: Platform) -> Vec<&'static str> {
    let traditional = is_traditional_chinese(locale);
    let families = match platform {
        #[cfg(any(target_os = "macos", test))]
        Platform::MacOs => CjkFamilies {
            simplified: &[
                "PingFang SC",
                "Heiti SC",
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "Microsoft YaHei",
                "Microsoft YaHei UI",
                "SimHei",
            ],
            traditional: &[
                "PingFang TC",
                "Heiti TC",
                "PingFang HK",
                "Noto Sans CJK TC",
                "Source Han Sans TC",
                "Microsoft JhengHei",
            ],
            common: &["Noto Sans CJK", "Source Han Sans", "Arial Unicode MS"],
            simplified_serif: &["Songti SC", "SimSun"],
            traditional_serif: &["Songti TC", "MingLiU"],
        },
        #[cfg(any(target_os = "windows", test))]
        Platform::Windows => CjkFamilies {
            simplified: &[
                "Microsoft YaHei",
                "Microsoft YaHei UI",
                "SimHei",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
            ],
            traditional: &[
                "Microsoft JhengHei",
                "Microsoft JhengHei UI",
                "Noto Sans CJK TC",
                "Source Han Sans TC",
            ],
            common: &["Noto Sans CJK", "Source Han Sans", "Arial Unicode MS"],
            simplified_serif: &["SimSun", "NSimSun"],
            traditional_serif: &["MingLiU", "PMingLiU"],
        },
        #[cfg(any(not(any(target_os = "macos", target_os = "windows")), test))]
        Platform::Other => CjkFamilies {
            simplified: &[
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "WenQuanYi Zen Hei",
                "Microsoft YaHei",
                "Microsoft YaHei UI",
                "SimHei",
            ],
            traditional: &[
                "Noto Sans CJK TC",
                "Source Han Sans TC",
                "Microsoft JhengHei",
            ],
            common: &["Noto Sans CJK", "Source Han Sans", "Arial Unicode MS"],
            simplified_serif: &["SimSun", "NSimSun"],
            traditional_serif: &["MingLiU"],
        },
    };
    let (preferred, other) = if traditional {
        (families.traditional, families.simplified)
    } else {
        (families.simplified, families.traditional)
    };
    let (serif_preferred, serif_other) = if traditional {
        (families.traditional_serif, families.simplified_serif)
    } else {
        (families.simplified_serif, families.traditional_serif)
    };
    [
        preferred,
        other,
        families.common,
        serif_preferred,
        serif_other,
    ]
    .concat()
}

pub(crate) fn default_chinese_font_families(locale: &LanguageIdentifier) -> Vec<&'static str> {
    #[cfg(target_os = "macos")]
    let platform = Platform::MacOs;
    #[cfg(target_os = "windows")]
    let platform = Platform::Windows;
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let platform = Platform::Other;
    fallback_families(locale, platform)
}

#[cfg(any(target_os = "macos", target_os = "windows", test))]
pub(super) fn device_font_candidates(
    database: &fontdb::Database,
    requested: &str,
    bold: bool,
    italic: bool,
    locale: &LanguageIdentifier,
    platform: Platform,
) -> Vec<(String, fontdb::ID)> {
    select_candidates(
        database,
        requested,
        bold,
        italic,
        fallback_families(locale, platform),
    )
}

#[cfg(any(target_os = "macos", target_os = "windows", test))]
fn select_candidates<'a>(
    database: &fontdb::Database,
    requested: &str,
    bold: bool,
    italic: bool,
    families: impl IntoIterator<Item = &'a str>,
) -> Vec<(String, fontdb::ID)> {
    // Do not substitute immediately for a missing family: Flash supports comma-
    // separated family lists, and the core must be allowed to try the next name.
    let Some(primary) = find_device_font(database, requested, bold, italic) else {
        return Vec::new();
    };
    let mut result = vec![(requested.to_owned(), primary)];
    for family in families {
        if let Some(id) = find_device_font(database, family, bold, italic)
            && !result.iter().any(|(_, existing)| *existing == id)
        {
            result.push((family.to_owned(), id));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_locale_orders_fallbacks() {
        for locale in ["zh-TW", "zh-HK", "zh-MO", "zh-Hant", "zh-Hant-CN"] {
            assert_eq!(
                fallback_families(&locale.parse().expect("valid locale"), Platform::MacOs)[0],
                "PingFang TC"
            );
            assert_eq!(
                fallback_families(&locale.parse().expect("valid locale"), Platform::MacOs)[1],
                "Heiti TC"
            );
        }
        for locale in ["zh-CN", "zh-SG", "zh-Hans-TW", "en-US"] {
            assert_eq!(
                fallback_families(&locale.parse().expect("valid locale"), Platform::MacOs)[0],
                "PingFang SC"
            );
            assert_eq!(
                fallback_families(&locale.parse().expect("valid locale"), Platform::MacOs)[1],
                "Heiti SC"
            );
        }
    }

    #[test]
    fn windows_prefers_sans_serif_chinese_fonts() {
        for (locale, expected) in [
            ("zh-CN", "Microsoft YaHei"),
            ("zh-Hant", "Microsoft JhengHei"),
            ("zh-HK", "Microsoft JhengHei"),
            ("en-US", "Microsoft YaHei"),
        ] {
            let families =
                fallback_families(&locale.parse().expect("valid locale"), Platform::Windows);
            assert_eq!(families[0], expected);
            let simhei = families
                .iter()
                .position(|name| *name == "SimHei")
                .expect("SimHei");
            let simsun = families
                .iter()
                .position(|name| *name == "SimSun")
                .expect("SimSun");
            assert!(simhei < simsun);
        }
    }

    #[test]
    fn linux_prefers_installed_sans_faces_before_serif() {
        let locale = "zh-CN".parse().expect("valid locale");
        let families = fallback_families(&locale, Platform::Other);
        assert_eq!(families[0], "Noto Sans CJK SC");
        let black = families
            .iter()
            .position(|name| *name == "SimHei")
            .expect("SimHei");
        let serif = families
            .iter()
            .position(|name| *name == "SimSun")
            .expect("SimSun");
        assert!(black < serif);
        assert!(!default_chinese_font_families(&locale).is_empty());
    }

    #[test]
    fn primary_face_is_preserved_and_missing_families_are_not_substituted() {
        let mut database = fontdb::Database::new();
        database.load_font_data(
            include_bytes!(
                "../../../../tests/tests/swfs/fonts/device_font_glyph_fallback/TestFontA.ttf"
            )
            .to_vec(),
        );
        let locale = "zh-CN".parse().expect("valid locale");
        let selected = device_font_candidates(
            &database,
            "testfonta",
            false,
            false,
            &locale,
            Platform::MacOs,
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].0, "testfonta");
        assert!(
            device_font_candidates(
                &database,
                "Absent family",
                false,
                false,
                &locale,
                Platform::MacOs
            )
            .is_empty()
        );
        database.load_font_data(
            include_bytes!(
                "../../../../tests/tests/swfs/fonts/device_font_glyph_fallback/TestFontB.ttf"
            )
            .to_vec(),
        );
        let selected = select_candidates(
            &database,
            "TestFontA",
            false,
            false,
            ["Unknown", "TestFontB", "testfonta", "TestFontB"],
        );
        assert_eq!(
            selected
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["TestFontA", "TestFontB"]
        );
        assert_ne!(selected[0].1, selected[1].1);
    }

    #[test]
    fn installed_chinese_faces_follow_locale_order() {
        let mut database = fontdb::Database::new();
        database.load_font_data(
            include_bytes!(
                "../../../../tests/tests/swfs/fonts/device_font_glyph_fallback/TestFontA.ttf"
            )
            .to_vec(),
        );
        database.load_font_data(include_bytes!("../../../../tests/tests/swfs/fonts/device_font_default_glyph_fallback/TestFontB.ttf").to_vec());
        let source = database
            .faces()
            .find(|face| face.families.iter().any(|(name, _)| name == "TestFontB"))
            .expect("fixture face")
            .clone();
        for name in ["Songti SC", "PingFang TC", "Heiti SC", "PingFang SC"] {
            let mut face = source.clone();
            face.families = vec![(name.to_owned(), source.families[0].1)];
            face.post_script_name = name.to_owned();
            database.push_face_info(face);
        }
        let primary = "TestFontA";
        for (locale, first_chinese) in [("zh-CN", "PingFang SC"), ("zh-TW", "PingFang TC")] {
            let selected = device_font_candidates(
                &database,
                primary,
                true,
                true,
                &locale.parse().expect("valid locale"),
                Platform::MacOs,
            );
            assert_eq!(selected[0].0, primary);
            assert_eq!(selected[1].0, first_chinese);
            assert_eq!(selected.last().expect("fallback").0, "Songti SC");
        }
    }

    // A native desktop runner with system fonts exercises the real TTC face index
    // and the same outline loader used by the default desktop renderer.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    #[test]
    fn system_chinese_fallback_has_renderable_glyphs() {
        use ruffle_core::font::{FontFace, FontFileData};
        let mut database = fontdb::Database::new();
        database.load_system_fonts();
        let locale = "zh-CN".parse().expect("valid locale");
        #[cfg(target_os = "macos")]
        let platform = Platform::MacOs;
        #[cfg(target_os = "windows")]
        let platform = Platform::Windows;
        let candidates =
            device_font_candidates(&database, "Arial", false, false, &locale, platform);
        // Windows language-dependent fonts may be optional. The deterministic
        // tests above still cover selection when no CJK font pack is installed.
        #[cfg(target_os = "windows")]
        if candidates.len() <= 1 {
            eprintln!("No installed CJK font pack; skipping system-glyph check");
            return;
        }
        assert!(
            candidates.len() > 1,
            "Arial should have system CJK fallbacks"
        );
        let mut missing = vec!['中', '简', '體'];
        for (_, id) in candidates.into_iter().skip(1) {
            let _ = database.with_face_data(id, |bytes, index| {
                if let Ok(face) = FontFace::new(FontFileData::new(bytes.to_vec()), index) {
                    missing.retain(|&ch| {
                        !face
                            .get_glyph(ch)
                            .is_some_and(|glyph| glyph.advance().get() > 0)
                    });
                }
            });
            if missing.is_empty() {
                break;
            }
        }
        assert!(missing.is_empty(), "Missing Chinese glyphs: {missing:?}");
    }
}
