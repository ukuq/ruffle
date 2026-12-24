// fontdb queries are case-sensitive. Resolve the canonical family first, then let
// fontdb select a matching face by weight and style.
pub(super) fn find_device_font(
    database: &fontdb::Database,
    name: &str,
    is_bold: bool,
    is_italic: bool,
) -> Option<fontdb::ID> {
    let lowercase_name = name.to_lowercase();
    let canonical = database.faces().find_map(|face| {
        face.families
            .iter()
            .find(|(family, _)| family.to_lowercase() == lowercase_name)
            .map(|(family, _)| family.as_str())
    })?;
    if canonical != name {
        tracing::info!("Device font \"{name}\" matched case-insensitively to \"{canonical}\"");
    }
    database.query(&fontdb::Query {
        families: &[fontdb::Family::Name(canonical)],
        weight: if is_bold {
            fontdb::Weight::BOLD
        } else {
            fontdb::Weight::NORMAL
        },
        style: if is_italic {
            fontdb::Style::Italic
        } else {
            fontdb::Style::Normal
        },
        ..Default::default()
    })
}
