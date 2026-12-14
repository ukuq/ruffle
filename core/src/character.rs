use std::cell::{Cell, RefCell};

use crate::backend::audio::SoundHandle;
use crate::binary_data::BinaryData;
use crate::cache_policy::{cache_clock_ms, is_idle_expired};
use crate::display_object::{
    Avm1Button, Avm2Button, BitmapClass, EditText, Graphic, MorphShape, MovieClip, Text, Video,
};
use crate::font::Font;
use crate::tag_utils::SwfSlice;
use gc_arena::barrier::unlock;
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_render::backend::RenderBackend;
use ruffle_render::bitmap::{Bitmap as RenderBitmap, BitmapHandle, BitmapSize};
use ruffle_render::error::Error as RenderError;
use swf::DefineBitsLossless;

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum Character<'gc> {
    EditText(EditText<'gc>),
    Graphic(Graphic<'gc>),
    MovieClip(MovieClip<'gc>),
    Bitmap(Gc<'gc, BitmapCharacter<'gc>>),
    Avm1Button(Avm1Button<'gc>),
    Avm2Button(Avm2Button<'gc>),
    Font(Font<'gc>),
    MorphShape(MorphShape<'gc>),
    Text(Text<'gc>),
    Sound(#[collect(require_static)] SoundHandle),
    Video(Video<'gc>),
    BinaryData(Gc<'gc, BinaryData>),
}

#[derive(Collect, Debug)]
#[collect(no_drop)]
pub struct BitmapCharacter<'gc> {
    #[collect(require_static)]
    compressed: CompressedBitmap,
    /// A lazily constructed GPU handle, used when performing fills with this bitmap
    #[collect(require_static)]
    handle: RefCell<Option<BitmapHandle>>,
    /// Monotonic millisecond timestamp when `bitmap_handle` was last accessed.
    #[collect(require_static)]
    last_used_ms: Cell<u64>,
    /// The bitmap class set by `SymbolClass` - this is used when we instantaite
    /// a `Bitmap` displayobject.
    avm2_class: Lock<BitmapClass<'gc>>,
}

impl<'gc> BitmapCharacter<'gc> {
    pub fn new(compressed: CompressedBitmap) -> Self {
        Self {
            compressed,
            handle: RefCell::new(None),
            last_used_ms: Cell::new(0),
            avm2_class: Lock::new(BitmapClass::NoSubclass),
        }
    }

    pub fn compressed(&self) -> &CompressedBitmap {
        &self.compressed
    }

    pub fn avm2_class(&self) -> BitmapClass<'gc> {
        self.avm2_class.get()
    }

    pub fn set_avm2_class(this: Gc<'gc, Self>, bitmap_class: BitmapClass<'gc>, mc: &Mutation<'gc>) {
        unlock!(Gc::write(mc, this), Self, avm2_class).set(bitmap_class);
    }

    pub fn bitmap_handle(
        &self,
        backend: &mut dyn RenderBackend,
    ) -> Result<BitmapHandle, RenderError> {
        self.last_used_ms.set(cache_clock_ms());
        if let Some(handle) = self.handle.borrow().as_ref() {
            return Ok(handle.clone());
        }
        let decoded = self.compressed.decode()?;
        let new_handle = backend.register_bitmap(decoded)?;
        *self.handle.borrow_mut() = Some(new_handle.clone());
        Ok(new_handle)
    }

    /// Drops the cached GPU texture handle (will be re-decoded from compressed bytes on demand).
    pub fn clear_cached_handle(&self) -> bool {
        self.handle.borrow_mut().take().is_some()
    }

    pub fn has_cached_handle(&self) -> bool {
        self.handle.borrow().is_some()
    }

    /// Drops the cached GPU texture handle if it has been idle for at least `idle_ms`.
    pub fn evict_cached_handle_if_idle(&self, now_ms: u64, idle_ms: u64) -> bool {
        if self.handle.borrow().is_none() {
            return false;
        }
        if is_idle_expired(self.last_used_ms.get(), now_ms, idle_ms) {
            self.handle.borrow_mut().take().is_some()
        } else {
            false
        }
    }
}

/// Holds a bitmap from an SWF tag, plus the decoded width/height.
/// We avoid decompressing the image until it's actually needed - some pathological SWFS
/// like 'House' have thousands of highly-compressed (mostly empty) bitmaps, which can
/// take over 10GB of ram if we decompress them all during preloading.
#[derive(Clone, Debug)]
pub enum CompressedBitmap {
    Jpeg {
        data: SwfSlice,
        alpha: Option<SwfSlice>,
        // Ideally we'd fetch the jpeg tables from the movie library instead of storing
        // them here, but this wouldn't be very practical.
        jpeg_tables: Option<SwfSlice>,
        width: u32,
        height: u32,
    },
    Lossless(DefineBitsLossless<SwfSlice>),
}

impl CompressedBitmap {
    pub fn from_jpeg(
        data: SwfSlice,
        alpha: Option<SwfSlice>,
        jpeg_tables: Option<SwfSlice>,
    ) -> Result<Self, RenderError> {
        // No need to append JPEG tables here.
        let (width, height) =
            ruffle_render::utils::decode_define_bits_jpeg_dimensions(data.as_ref())?;
        Ok(CompressedBitmap::Jpeg {
            data,
            alpha,
            jpeg_tables,
            width,
            height,
        })
    }

    pub fn size(&self) -> BitmapSize {
        match self {
            CompressedBitmap::Jpeg { width, height, .. } => BitmapSize {
                width: *width,
                height: *height,
            },
            CompressedBitmap::Lossless(define_bits_lossless) => BitmapSize {
                width: define_bits_lossless.width.into(),
                height: define_bits_lossless.height.into(),
            },
        }
    }

    pub fn decode(&self) -> Result<RenderBitmap<'static>, RenderError> {
        match self {
            CompressedBitmap::Jpeg {
                data,
                alpha,
                jpeg_tables,
                width: _,
                height: _,
            } => {
                let alpha = alpha.as_ref().map(|a| a.as_ref());
                let jpeg_tables = jpeg_tables.as_ref().map(|t| t.as_ref());
                ruffle_render::utils::decode_define_bits_jpeg(data.as_ref(), alpha, jpeg_tables)
            }
            CompressedBitmap::Lossless(define_bits_lossless) => {
                ruffle_render::utils::decode_define_bits_lossless(define_bits_lossless)
            }
        }
    }
}
