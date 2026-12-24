use crate::font::glyph::GlyphRef;
use crate::font::{Font, FontMetrics, FontType, Glyph};
use crate::html::TextSpan;
use crate::string::WStr;
use ruffle_render::transform::Transform;
use swf::Twips;

/// Parameters necessary to evaluate a font.
#[derive(Copy, Clone, Debug)]
pub struct EvalParameters {
    /// The height of each glyph, equivalent to a font size.
    pub height: Twips,

    /// Additional letter spacing to be added to or removed from each glyph
    /// after normal or kerned glyph advances are applied.
    pub letter_spacing: Twips,

    /// Whether to allow use of font-provided kerning metrics.
    ///
    /// Fonts can optionally add or remove additional spacing between specific
    /// pairs of letters, separate from the ordinary width between glyphs. This
    /// parameter allows enabling or disabling that feature.
    pub kerning: bool,

    /// The color to render the font with.
    pub color: swf::Color,
}

impl EvalParameters {
    /// Convert the formatting on a text span over to font evaluation
    /// parameters.
    pub fn from_span(span: &TextSpan) -> Self {
        let color = swf::Color::from_rgb(span.font.color.to_rgb(), 0xFF);
        Self {
            height: Twips::from_pixels(span.font.size),
            letter_spacing: Twips::from_pixels(span.font.letter_spacing),
            kerning: span.font.kerning,
            color,
        }
    }

    /// Get the height that the font would be evaluated at.
    pub fn height(&self) -> Twips {
        self.height
    }
}

pub struct GlyphResolution<'a, 'gc> {
    pub glyph: GlyphRef<'a>,
    pub font: Font<'gc>,
}

impl<'a, 'gc> GlyphResolution<'a, 'gc> {
    pub fn new(glyph: GlyphRef<'a>, font: Font<'gc>) -> Self {
        Self { glyph, font }
    }
}

/// Returns `true` for Unicode variation selectors and zero-width format controls
/// that must never contribute a visible advance width on their own (e.g., `U+FE0F`
/// in `Segoe UI Emoji` carries a 1.37em empty advance in its `hmtx` table).
#[inline]
pub fn is_zero_width_ignorable(c: char) -> bool {
    matches!(
        c,
        '\u{200B}'..='\u{200D}'
            | '\u{2060}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

#[inline]
fn is_presentation_variation_selector(c: char) -> bool {
    matches!(c, '\u{FE0E}' | '\u{FE0F}')
}

pub trait FontLike<'gc> {
    /// Resolve a glyph for a char.
    ///
    /// The resolution contains information about the glyph and the font that
    /// provided the glyph.
    fn resolve_glyph(&self, c: char) -> Option<GlyphResolution<'_, 'gc>>;

    /// Resolve a glyph for a char together with an optional presentation
    /// variation selector (e.g. `U+FE0F` for color emoji presentation).
    fn resolve_glyph_with_variation(
        &self,
        c: char,
        variation: Option<char>,
    ) -> Option<GlyphResolution<'_, 'gc>> {
        let _ = variation;
        self.resolve_glyph(c)
    }

    /// Returns whether this font contains kerning information.
    fn has_kerning_info(&self) -> bool;

    /// Given a pair of characters, applies the offset that should be applied
    /// to the advance value between these two characters.
    /// Returns 0 twips if no kerning offset exists between these two characters.
    fn get_kerning_offset(&self, left: char, right: char) -> Twips;

    fn metrics(&self) -> FontMetrics;

    fn scale(&self) -> f32;

    fn font_type(&self) -> FontType;

    /// Evaluate this font against a particular string on a glyph-by-glyph
    /// basis.
    ///
    /// This function takes the text string to evaluate against, the base
    /// transform to start from, the height of each glyph, and produces a list
    /// of transforms and glyphs which will be consumed by the `glyph_func`
    /// closure. This corresponds to the series of drawing operations necessary
    /// to render the text on a single horizontal line.
    ///
    /// It's guaranteed that this function will iterate over all characters
    /// from the text, irrespectively of whether they have a glyph or not.
    fn evaluate(
        &self,
        text: &WStr, // TODO: take an `IntoIterator<Item=char>`, to not depend on string representation?
        params: EvalParameters,
        mut glyph_func: impl FnMut(usize, &Transform, GlyphRef, Twips, Twips),
    ) {
        let mut transform: Transform = Default::default();
        transform.color_transform.set_mult_color(params.color);

        let baseline = self.metrics().ascent(params.height);

        // TODO [KJ] I'm not sure whether we should iterate over characters here or over code units.
        //   I suspect Flash Player does not support full UTF-16 when displaying and laying out text.
        let mut char_indices = text
            .char_indices()
            .map(|(pos, c)| (pos, c.unwrap_or(char::REPLACEMENT_CHARACTER)))
            .peekable();

        let kerning_enabled =
            self.has_kerning_info() && (self.font_type().is_device() || params.kerning);

        let mut x = Twips::ZERO;
        // FTE uses fractional glyph advances. Round positions, rather than each advance,
        // to avoid accumulating a one-twip error for every fractional-width glyph.
        let mut fte_x = 0.0_f64;
        while let Some((pos, c)) = char_indices.next() {
            if is_zero_width_ignorable(c) {
                glyph_func(pos, &transform, Glyph::empty(c).as_ref(), Twips::ZERO, x);
                continue;
            }

            let next_char = char_indices.peek().map(|(_, ch)| *ch);
            let variation = next_char.filter(|ch| is_presentation_variation_selector(*ch));

            if let Some(resolution) = self.resolve_glyph_with_variation(c, variation) {
                let glyph = resolution.glyph;
                let scale = params.height.get() as f32 / resolution.font.scale();
                let mut advance = glyph.advance();
                if kerning_enabled {
                    let kerning = next_char
                        .filter(|ch| !is_zero_width_ignorable(*ch))
                        .map(|ch| self.get_kerning_offset(c, ch))
                        .unwrap_or_default();
                    advance += kerning;
                }
                let twips_advance = if self.font_type() == FontType::Device {
                    let unspaced_advance =
                        round_to_pixel(Twips::new((advance.get() as f32 * scale) as i32));
                    let spaced_advance =
                        unspaced_advance + params.letter_spacing.round_to_pixel_ties_even();
                    if spaced_advance > Twips::ZERO {
                        spaced_advance
                    } else {
                        unspaced_advance
                    }
                } else if self.font_type() == FontType::EmbeddedCFF {
                    fte_x += f64::from(advance.get()) * f64::from(params.height.get())
                        / f64::from(resolution.font.scale())
                        + f64::from(params.letter_spacing.get());
                    Twips::new(fte_x.round() as i32) - x
                } else {
                    Twips::new((advance.get() as f32 * scale) as i32) + params.letter_spacing
                };

                transform.matrix.a = scale;
                transform.matrix.d = scale;
                transform.matrix.ty = if glyph.rendered_at_baseline() {
                    baseline
                } else {
                    Twips::ZERO
                };

                glyph_func(pos, &transform, glyph, twips_advance, x);

                // Step horizontally.
                transform.matrix.tx += twips_advance;
                x += twips_advance;
            } else {
                // No glyph, zero advance.  This makes it possible to use this method for purposes
                // other than rendering the font, e.g. measurement, iterating over characters.
                glyph_func(pos, &transform, Glyph::empty(c).as_ref(), Twips::ZERO, x);
            }
        }
    }

    /// Measure a particular string's width.
    fn measure(&self, text: &WStr, params: EvalParameters) -> Twips {
        let mut width = Twips::ZERO;

        self.evaluate(text, params, |_pos, _transform, _glyph, advance, x| {
            width = width.max(x + advance);
        });

        width
    }
}

fn round_to_pixel(t: Twips) -> Twips {
    Twips::from_pixels(t.to_pixels().round())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::{FontDescriptor, FontRenderer};
    use crate::string::WString;
    use gc_arena::Rootable;
    use std::cell::RefCell;

    #[derive(Debug)]
    struct MockEmojiRenderer {
        calls: RefCell<Vec<(char, Option<char>)>>,
    }

    impl FontRenderer for MockEmojiRenderer {
        fn scale(&self) -> f32 {
            2048.0
        }

        fn get_font_metrics(&self) -> FontMetrics {
            FontMetrics {
                scale: 2048.0,
                ascent: 1600,
                descent: 448,
                leading: 0,
            }
        }

        fn has_kerning_info(&self) -> bool {
            false
        }

        fn render_glyph(&self, character: char) -> Option<Glyph> {
            self.render_glyph_with_variation(character, None)
        }

        fn render_glyph_with_variation(
            &self,
            character: char,
            variation: Option<char>,
        ) -> Option<Glyph> {
            self.calls.borrow_mut().push((character, variation));
            let advance = match (character, variation) {
                ('\u{1F6E1}', Some('\u{FE0F}')) => Twips::new(2237),
                ('\u{1F6E1}', None) => Twips::new(2048),
                ('\u{F6E1}', None) => Twips::new(1024),
                ('\u{FE0F}', _) => Twips::new(2812),
                _ => Twips::new(2048),
            };
            Some(Glyph::whitespace(character, advance))
        }

        fn calculate_kerning(&self, _left: char, _right: char) -> Twips {
            Twips::ZERO
        }
    }

    #[test]
    fn variation_selector_is_zero_width_and_forwarded() {
        let arena = gc_arena::Arena::<Rootable![Font<'_>]>::new(|mc| {
            Font::from_renderer(
                mc,
                FontDescriptor::from_parts("MockEmoji", false, false),
                Box::new(MockEmojiRenderer {
                    calls: RefCell::new(Vec::new()),
                }),
            )
        });

        arena.mutate(|_mc, font| {
            let params = EvalParameters {
                height: Twips::from_pixels(20.0),
                letter_spacing: Twips::ZERO,
                kerning: false,
                color: swf::Color::WHITE,
            };

            // U+1F6E1 + U+FE0F ("🛡️"): variation selector must not add 1.37em advance.
            let shield = WString::from_utf8("\u{1F6E1}\u{FE0F}");
            let mut advances = Vec::new();
            font.evaluate(&shield, params, |_pos, _tx, glyph, adv, _x| {
                advances.push((glyph.character(), adv));
            });

            assert_eq!(advances.len(), 2);
            assert_eq!(advances[0].0, '\u{1F6E1}');
            assert_eq!(advances[0].1, Twips::from_pixels(22.0));
            assert_eq!(advances[1], ('\u{FE0F}', Twips::ZERO));

            // Plain U+1F6E1 (without VS16) and BMP U+F6E1 must not collide in the cache.
            let plain_shield = WString::from_utf8("\u{1F6E1}");
            let bmp_char = WString::from_utf8("\u{F6E1}");
            assert_eq!(
                font.measure(&plain_shield, params),
                Twips::from_pixels(20.0)
            );
            assert_eq!(font.measure(&bmp_char, params), Twips::from_pixels(10.0));
        });
    }
}
