use js_sys::JSON;
use ruffle_core::font::FontAtlases;
use ruffle_core::font::FontMetrics;
use ruffle_core::font::FontRenderer;
use ruffle_core::font::Glyph;
use ruffle_core::font::is_zero_width_ignorable;
use ruffle_core::swf::Twips;
use ruffle_render::bitmap::Bitmap;
use ruffle_render::bitmap::BitmapFormat;
use wasm_bindgen::JsCast;
use wasm_bindgen::JsValue;
use web_sys::OffscreenCanvas;
use web_sys::OffscreenCanvasRenderingContext2d;

#[derive(Debug)]
pub struct CanvasFontRenderer {
    canvas: OffscreenCanvas,
    ctx: OffscreenCanvasRenderingContext2d,
    font_str: String,
    ascent: f64,
    descent: f64,
    atlases: FontAtlases,
}

impl CanvasFontRenderer {
    /// Render fonts with size 64px. It affects the bitmap size.
    const SIZE_PX: f64 = 64.0;

    /// Divide each pixel into 20 (use twips precision). It affects metrics.
    const SCALE: f64 = 20.0;

    pub fn new(
        italic: bool,
        bold: bool,
        font_family: &str,
        atlases: &FontAtlases,
    ) -> Result<Self, JsValue> {
        if !Self::is_offscreen_canvas_supported() {
            return Err(JsValue::from_str("OffscreenCanvas unsupported"));
        }

        let canvas = OffscreenCanvas::new(1, 1)?;

        let ctx = canvas.get_context("2d")?.expect("2d context");
        let ctx = ctx
            .dyn_into::<OffscreenCanvasRenderingContext2d>()
            .map_err(|err| JsValue::from_str(&format!("Not a 2d context: {err:?}")))?;

        let font_str = Self::to_font_str(italic, bold, Self::SIZE_PX, font_family);
        tracing::debug!("Using the following font string: {font_str}");
        Self::apply_style(&ctx, &font_str);

        let measurement = ctx.measure_text("Myjg")?;
        let ascent = measurement.font_bounding_box_ascent();
        let descent = measurement.font_bounding_box_descent();

        Ok(Self {
            canvas,
            ctx,
            font_str,
            ascent,
            descent,
            atlases: atlases.clone(),
        })
    }

    // TODO Remove it when we stop supporting Firefox <105, Safari <16.4
    fn is_offscreen_canvas_supported() -> bool {
        let global = js_sys::global();
        match js_sys::Reflect::get(&global, &JsValue::from_str("OffscreenCanvas")) {
            Ok(value) => !value.is_undefined(),
            Err(_) => false,
        }
    }

    fn to_font_str(italic: bool, bold: bool, size: f64, font_family: &str) -> String {
        const EMOJI_FALLBACKS: &str =
            "\"Apple Color Emoji\", \"Segoe UI Emoji\", \"Noto Color Emoji\"";

        let italic = if italic { "italic " } else { "" };
        let bold = if bold { "bold " } else { "" };

        let font_family = if Self::is_css_generic_family(font_family) {
            format!("{font_family}, {EMOJI_FALLBACKS}")
        } else {
            // Escape font family properly, and let the browser choose a
            // default sans-serif or color emoji font if unavailable.
            let font_family = JSON::stringify(&JsValue::from_str(font_family))
                .ok()
                .and_then(|js_str| js_str.as_string())
                .unwrap_or_else(|| format!("\"{font_family}\""));
            format!("{font_family}, sans-serif, {EMOJI_FALLBACKS}")
        };
        format!("{italic}{bold}{size}px {font_family}")
    }

    fn is_css_generic_family(font_family: &str) -> bool {
        matches!(
            font_family.to_ascii_lowercase().as_str(),
            "serif"
                | "sans-serif"
                | "monospace"
                | "cursive"
                | "fantasy"
                | "system-ui"
                | "ui-serif"
                | "ui-sans-serif"
                | "ui-monospace"
                | "ui-rounded"
                | "math"
                | "emoji"
                | "fangsong"
        )
    }

    fn apply_style(ctx: &OffscreenCanvasRenderingContext2d, font_str: &str) {
        ctx.set_fill_style_str("white");
        ctx.set_font(font_str);
    }

    fn has_non_white_pixels(pixels: &[u8]) -> bool {
        pixels.as_chunks::<4>().0.iter().any(|pixel| {
            let alpha = pixel[3];
            alpha > 8 && (pixel[0] < 240 || pixel[1] < 240 || pixel[2] < 240)
        })
    }

    fn has_native_color(white_pixels: &[u8], black_pixels: &[u8]) -> bool {
        let mut visible_pixels = 0;
        let mut changed_pixels = 0;

        for (white, black) in white_pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(black_pixels.as_chunks::<4>().0.iter())
        {
            if white[3].max(black[3]) <= 8 {
                continue;
            }

            visible_pixels += 1;

            let delta = i16::from(white[0]).abs_diff(i16::from(black[0]))
                + i16::from(white[1]).abs_diff(i16::from(black[1]))
                + i16::from(white[2]).abs_diff(i16::from(black[2]));

            if delta > 96 {
                changed_pixels += 1;
            }
        }

        visible_pixels > 0 && changed_pixels * 4 < visible_pixels
    }

    fn premultiply_rgba(pixels: &mut [u8]) {
        for pixel in pixels.as_chunks_mut::<4>().0 {
            let alpha = u16::from(pixel[3]);
            if alpha == 255 {
                continue;
            }
            pixel[0] = ((u16::from(pixel[0]) * alpha + 127) / 255) as u8;
            pixel[1] = ((u16::from(pixel[1]) * alpha + 127) / 255) as u8;
            pixel[2] = ((u16::from(pixel[2]) * alpha + 127) / 255) as u8;
        }
    }

    fn sharpen_mono_glyph(pixels: &mut [u8]) {
        for pixel in pixels.as_chunks_mut::<4>().0 {
            let alpha = pixel[3];
            if alpha == 0 {
                continue;
            }

            let boost = (u16::from(alpha) * u16::from(255 - alpha)) / (255 * 2);
            pixel[0] = 255;
            pixel[1] = 255;
            pixel[2] = 255;
            pixel[3] = alpha.saturating_add(boost as u8);
        }
    }

    fn calculate_width(&self, text: &str) -> Result<f64, JsValue> {
        Ok(self.ctx.measure_text(text)?.width())
    }

    fn ensure_canvas_large_enough(&self, width: u32, height: u32) {
        let target_width = self.canvas.width().max(width);
        let target_height = self.canvas.height().max(height);
        if self.canvas.width() < target_width || self.canvas.height() < target_height {
            self.canvas.set_width(target_width);
            self.canvas.set_height(target_height);

            // After changing canvas size, we need to reapply the style.
            // Somehow, when canvas size is too small for the text, the
            // text is rendered smaller, but its reported metrics are correct.
            Self::apply_style(&self.ctx, &self.font_str);
        }
    }

    fn render_glyph_internal(
        &self,
        character: char,
        variation: Option<char>,
    ) -> Result<Glyph, JsValue> {
        if is_zero_width_ignorable(character) {
            return Ok(Glyph::empty(character));
        }

        let mut text = String::with_capacity(8);
        text.push(character);
        if let Some(variation) = variation {
            text.push(variation);
        }
        let metrics = self.ctx.measure_text(&text)?;

        let bitmap_width = metrics.actual_bounding_box_left() + metrics.actual_bounding_box_right();
        let bitmap_width = bitmap_width.ceil() as i32;
        let bitmap_height =
            metrics.actual_bounding_box_ascent() + metrics.actual_bounding_box_descent();
        let bitmap_height = bitmap_height.ceil() as i32;
        let advance = Twips::from_pixels(metrics.width());

        // Glyphs with no ink will produce empty bitmaps.
        if bitmap_width <= 0 || bitmap_height <= 0 {
            return Ok(Glyph::whitespace(character, advance));
        }

        let bitmap_tx = -metrics.actual_bounding_box_left();
        let bitmap_ty = -metrics.actual_bounding_box_ascent();

        self.ensure_canvas_large_enough(bitmap_width as u32, bitmap_height as u32);

        self.ctx.clear_rect(
            0.0,
            0.0,
            self.canvas.width() as f64,
            self.canvas.height() as f64,
        );
        self.ctx.fill_text(&text, -bitmap_tx, -bitmap_ty)?;

        let image_data = self.ctx.get_image_data(0, 0, bitmap_width, bitmap_height)?;
        let width = image_data.width();
        let height = image_data.height();
        let mut pixels = image_data.data().0;

        let has_native_color = if Self::has_non_white_pixels(&pixels) {
            self.ctx.set_fill_style_str("black");
            self.ctx.clear_rect(
                0.0,
                0.0,
                self.canvas.width() as f64,
                self.canvas.height() as f64,
            );
            let black_pixels = (|| -> Result<Vec<u8>, JsValue> {
                self.ctx.fill_text(&text, -bitmap_tx, -bitmap_ty)?;
                Ok(self
                    .ctx
                    .get_image_data(0, 0, bitmap_width, bitmap_height)?
                    .data()
                    .0)
            })();
            self.ctx.set_fill_style_str("white");
            let black_pixels = black_pixels?;

            Self::has_native_color(&pixels, &black_pixels)
        } else {
            false
        };

        if has_native_color {
            Self::premultiply_rgba(&mut pixels);
        } else {
            Self::sharpen_mono_glyph(&mut pixels);
        }

        let bitmap = Bitmap::new(width, height, BitmapFormat::Rgba, pixels);
        let bitmap_tx = Twips::from_pixels(bitmap_tx);
        let bitmap_ty = Twips::from_pixels(self.ascent + bitmap_ty);
        let atlas_glyph = self.atlases.rgba().new_glyph(bitmap, bitmap_tx, bitmap_ty);
        Ok(Glyph::from_atlas_with_native_color(
            character,
            atlas_glyph,
            advance,
            has_native_color,
        ))
    }

    fn calculate_kerning_internal(&self, left: char, right: char) -> Result<Twips, JsValue> {
        let left_width = self.calculate_width(&left.to_string())?;
        let right_width = self.calculate_width(&right.to_string())?;
        let both_width = self.calculate_width(&format!("{left}{right}"))?;

        let kern = both_width - left_width - right_width;
        Ok(Twips::from_pixels(kern))
    }
}

impl FontRenderer for CanvasFontRenderer {
    fn scale(&self) -> f32 {
        (Self::SIZE_PX * Self::SCALE) as f32
    }

    fn get_font_metrics(&self) -> FontMetrics {
        FontMetrics {
            scale: self.scale(),
            ascent: (self.ascent * Self::SCALE) as i32,
            descent: (self.descent * Self::SCALE) as i32,
            leading: 0,
        }
    }

    fn has_kerning_info(&self) -> bool {
        true
    }

    fn render_glyph(&self, character: char) -> Option<Glyph> {
        self.render_glyph_with_variation(character, None)
    }

    fn render_glyph_with_variation(
        &self,
        character: char,
        variation: Option<char>,
    ) -> Option<Glyph> {
        self.render_glyph_internal(character, variation)
            .map_err(|err| tracing::error!("Failed to render a glyph: {err:?}"))
            .ok()
    }

    fn calculate_kerning(&self, left: char, right: char) -> Twips {
        self.calculate_kerning_internal(left, right)
            .map_err(|err| tracing::error!("Failed to calculate kerning: {err:?}"))
            .unwrap_or(Twips::ZERO)
    }

    fn atlases(&self) -> Option<&FontAtlases> {
        Some(&self.atlases)
    }
}
