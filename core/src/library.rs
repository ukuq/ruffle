use crate::avm1::{PropertyMap as Avm1PropertyMap, PropertyMap};
use crate::avm2::{Class as Avm2Class, Domain as Avm2Domain};
use crate::backend::audio::SoundHandle;
use crate::character::Character;
use crate::display_object::{Bitmap, DisplayObject, Graphic, MorphShape, Text};
use crate::font::{Font, FontDescriptor, FontLike, FontQuery, FontType};
use crate::string::AvmString;
use crate::tag_utils::{SwfMovie, SwfSlice};
use gc_arena::{Collect, Mutation};
use ruffle_render::backend::RenderBackend;
use ruffle_render::bitmap::BitmapHandle;
use ruffle_wstr::{WStr, WString};
use swf::CharacterId;

use crate::backend::ui::{FontDefinition, UiBackend};
use crate::cache_policy::{
    CachePolicy, MAX_GLYPH_SWEEP_EVICTIONS_PER_FRAME, MAX_GLYPH_SWEEP_FONTS_PER_FRAME,
    MAX_GLYPH_SWEEP_GLYPHS_PER_FRAME, MAX_SWF_CHAR_EVICTIONS_PER_FRAME,
    MAX_SWF_CHAR_SWEEP_PER_FRAME, cache_clock_ms,
};
use crate::filter_stamp_cache::FilterStampCache;
use crate::font::DefaultFont;
use fnv::{FnvHashMap, FnvHashSet};
use std::collections::HashMap;

#[derive(Clone, Collect)]
#[collect(no_drop)]
struct MovieSymbol<'gc>(SwfMovie<'gc>, CharacterId);

/// The mappings between class objects and library characters defined by
/// `SymbolClass`.
#[derive(Collect)]
#[collect(no_drop)]
pub struct Avm2ClassRegistry<'gc> {
    /// A list of AVM2 class objects and the character IDs they are expected to
    /// instantiate.
    class_map: HashMap<Avm2Class<'gc>, MovieSymbol<'gc>>,
}

impl Default for Avm2ClassRegistry<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'gc> Avm2ClassRegistry<'gc> {
    pub fn new() -> Self {
        Self {
            class_map: HashMap::new(),
        }
    }

    /// Retrieve the library symbol for a given AVM2 class object.
    ///
    /// A value of `None` indicates that this AVM2 class is not associated with
    /// a library symbol.
    pub fn class_symbol(&self, class_def: Avm2Class<'gc>) -> Option<(SwfMovie<'gc>, CharacterId)> {
        match self.class_map.get(&class_def) {
            Some(MovieSymbol(movie, symbol)) => Some((*movie, *symbol)),
            None => None,
        }
    }

    /// Associate an AVM2 class definition with a given library symbol.
    pub fn set_class_symbol(
        &mut self,
        class_def: Avm2Class<'gc>,
        movie: SwfMovie<'gc>,
        symbol: CharacterId,
    ) {
        if let Some(old) = self.class_map.get(&class_def) {
            if SwfMovie::ptr_eq(&movie, &old.0) && symbol != old.1 {
                // Flash player actually allows using the same class in multiple SymbolClass
                // entries in the same swf, with *different* symbol ids. Whichever one
                // is processed first will *win*, and the second one will be ignored.
                // We still log a warning, since we wouldn't expect this to happen outside
                // of deliberately crafted SWFs.
                tracing::warn!(
                    "Tried to overwrite class {:?} id={:?} with symbol id={:?} from same movie",
                    class_def,
                    old.1,
                    symbol,
                );
            }
            // If we're trying to overwrite the class with a symbol from a *different* SwfMovie,
            // then just ignore it. This handles the case where a Loader has a class that shadows
            // a class in the main swf (possibly with a different ApplicationDomain). This will
            // result in the original class from the parent being used, even when the child swf
            // instantiates the clip on the timeline.
            return;
        }
        self.class_map.insert(class_def, MovieSymbol(movie, symbol));
    }
}

/// Symbol library for a single given SWF.
#[derive(Collect)]
#[collect(no_drop)]
pub struct MovieLibrary<'gc> {
    swf: SwfMovie<'gc>,
    characters: HashMap<CharacterId, Character<'gc>>,
    export_characters: Avm1PropertyMap<'gc, CharacterId>,
    imported_assets: HashMap<AvmString<'gc>, CharacterId>,
    jpeg_tables: Option<SwfSlice>,
    fonts: FontMap<'gc>,
    avm2_domain: Option<Avm2Domain<'gc>>,
}

impl<'gc> MovieLibrary<'gc> {
    pub fn new(swf: SwfMovie<'gc>) -> Self {
        Self {
            swf,
            characters: HashMap::new(),
            imported_assets: HashMap::new(),
            export_characters: Avm1PropertyMap::new(),
            jpeg_tables: None,
            fonts: Default::default(),
            avm2_domain: None,
        }
    }

    /// Registers a character; returns `true` if successful, or `false` if a character with
    /// the given ID already exists.
    pub fn register_character(&mut self, id: CharacterId, character: Character<'gc>) -> bool {
        use std::collections::hash_map::Entry;
        match self.characters.entry(id) {
            Entry::Vacant(e) => {
                if let Character::Font(font) = character {
                    self.fonts.register(font);
                }
                e.insert(character);
                true
            }
            Entry::Occupied(_) => {
                tracing::error!("Character ID collision: Tried to register ID {} twice", id);
                false
            }
        }
    }

    /// Registers an export name for a given character ID.
    /// This character will then be instantiable from AVM1.
    pub fn register_export(&mut self, id: CharacterId, export_name: AvmString<'gc>) {
        let character_exists = self.contains_character(id);
        debug_assert!(character_exists);
        if !character_exists {
            tracing::error!(
                "Tried to register export '{export_name}' for a non-existent character {id}"
            );
            return;
        }

        self.export_characters.insert(export_name, id, false);
    }

    pub fn register_font_name(
        &mut self,
        character_id: u16,
        font_name: &str,
        is_bold: bool,
        is_italic: bool,
    ) {
        let Some(Character::Font(font)) = self.character_by_id(character_id) else {
            return;
        };

        let (is_bold, is_italic) = if font.is_define_font_1() {
            (is_bold, is_italic)
        } else {
            // Fonts from other tags keep their own style flags.
            (font.descriptor().bold(), font.descriptor().italic())
        };
        let descriptor = FontDescriptor::from_parts(font_name, is_bold, is_italic);
        self.fonts.register_with_descriptor(font, &descriptor);
    }

    pub fn characters(&self) -> &HashMap<CharacterId, Character<'gc>> {
        &self.characters
    }

    pub fn export_characters(&self) -> &PropertyMap<'gc, CharacterId> {
        &self.export_characters
    }

    pub fn contains_character(&self, id: CharacterId) -> bool {
        self.characters.contains_key(&id)
    }

    pub fn character_by_id(&self, id: CharacterId) -> Option<Character<'gc>> {
        self.characters.get(&id).copied()
    }

    pub fn character_by_export_name(&self, name: &WStr) -> Option<(CharacterId, Character<'gc>)> {
        if let Some(id) = self.export_characters.get(name, false)
            && let Some(character) = self.characters.get(id)
        {
            return Some((*id, *character));
        }
        None
    }

    pub fn character_id_by_import_name(&self, name: &WStr) -> Option<CharacterId> {
        self.imported_assets.get(name).copied()
    }

    pub fn register_import(&mut self, name: AvmString<'gc>, id: CharacterId) {
        self.imported_assets.insert(name, id);
    }

    /// Instantiates the library item with the given character ID into a display object.
    /// The object must then be post-instantiated before being used.
    pub fn instantiate_by_id(
        &self,
        id: CharacterId,
        mc: &Mutation<'gc>,
    ) -> Option<DisplayObject<'gc>> {
        if let Some(&character) = self.characters.get(&id) {
            self.instantiate_display_object(id, character, mc)
        } else {
            tracing::error!("Tried to instantiate a non-registered character ID {id}");
            None
        }
    }

    /// Instantiates the library item with the given export name into a display object.
    /// The object must then be post-instantiated before being used.
    pub fn instantiate_by_export_name(
        &self,
        export_name: &WStr,
        mc: &Mutation<'gc>,
    ) -> Option<DisplayObject<'gc>> {
        if let Some((id, character)) = self.character_by_export_name(export_name) {
            self.instantiate_display_object(id, character, mc)
        } else {
            tracing::error!("Tried to instantiate a non-registered character {export_name}");
            None
        }
    }

    /// Instantiates the given character into a display object.
    /// The object must then be post-instantiated before being used.
    fn instantiate_display_object(
        &self,
        id: CharacterId,
        character: Character<'gc>,
        mc: &Mutation<'gc>,
    ) -> Option<DisplayObject<'gc>> {
        match character {
            Character::Bitmap(bitmap) => {
                let avm2_class = bitmap.avm2_class();
                let bitmap = bitmap.compressed().decode().unwrap();
                let bitmap = Bitmap::new(mc, id, bitmap, self.swf);
                bitmap.set_avm2_bitmapdata_class(mc, avm2_class);
                Some(bitmap.instantiate(mc).into())
            }
            Character::EditText(edit_text) => Some(edit_text.instantiate(mc).into()),
            Character::Graphic(graphic) => Some(graphic.instantiate(mc).into()),
            Character::MorphShape(morph_shape) => Some(morph_shape.instantiate(mc).into()),
            Character::MovieClip(movie_clip) => Some(movie_clip.instantiate(mc).into()),
            Character::Avm1Button(button) => Some(button.instantiate(mc).into()),
            Character::Avm2Button(button) => Some(button.instantiate(mc).into()),
            Character::Text(text) => Some(text.instantiate(mc).into()),
            Character::Video(video) => Some(video.instantiate(mc).into()),
            _ => {
                // Cannot instantiate non-display object
                None
            }
        }
    }

    pub fn get_font(&self, id: CharacterId) -> Option<Font<'gc>> {
        if let Some(&Character::Font(font)) = self.characters.get(&id) {
            Some(font)
        } else {
            None
        }
    }

    pub fn embedded_fonts(&self) -> Vec<Font<'gc>> {
        self.fonts.all()
    }

    /// Returns the `Graphic` with the given character ID.
    /// Returns `None` if the ID does not exist or is not a `Graphic`.
    pub fn get_graphic(&self, id: CharacterId) -> Option<Graphic<'gc>> {
        if let Some(&Character::Graphic(graphic)) = self.characters.get(&id) {
            Some(graphic)
        } else {
            None
        }
    }

    /// Returns the `MorphShape` with the given character ID.
    /// Returns `None` if the ID does not exist or is not a `MorphShape`.
    pub fn get_morph_shape(&self, id: CharacterId) -> Option<MorphShape<'gc>> {
        if let Some(&Character::MorphShape(morph_shape)) = self.characters.get(&id) {
            Some(morph_shape)
        } else {
            None
        }
    }

    pub fn get_sound(&self, id: CharacterId) -> Option<SoundHandle> {
        if let Some(Character::Sound(sound)) = self.characters.get(&id) {
            Some(*sound)
        } else {
            None
        }
    }

    /// Returns the `Text` with the given character ID.
    /// Returns `None` if the ID does not exist or is not a `Text`.
    pub fn get_text(&self, id: CharacterId) -> Option<Text<'gc>> {
        if let Some(&Character::Text(text)) = self.characters.get(&id) {
            Some(text)
        } else {
            None
        }
    }

    pub fn set_jpeg_tables(&mut self, data: SwfSlice) {
        if self.jpeg_tables.is_some() {
            // SWF spec says there should only be one JPEGTables tag.
            // TODO: What is the behavior when there are multiples?
            tracing::warn!("SWF contains multiple JPEGTables tags");
            return;
        }
        // Some SWFs have a JPEGTables tag with 0 length; ignore these.
        // (Does this happen when there is only a single DefineBits tag?)
        self.jpeg_tables = if data.is_empty() { None } else { Some(data) }
    }

    pub fn jpeg_tables(&self) -> Option<SwfSlice> {
        self.jpeg_tables.clone()
    }

    pub fn set_avm2_domain(&mut self, avm2_domain: Avm2Domain<'gc>) {
        self.avm2_domain = Some(avm2_domain);
    }

    /// Get the AVM2 domain this movie runs under.
    ///
    /// Note that the presence of an AVM2 domain does *not* indicate that this
    /// movie provides AVM2 code. For example, a movie may have been loaded by
    /// AVM2 code into a particular domain, even though it turned out to be
    /// an AVM1 movie, and thus this domain is unused.
    pub fn avm2_domain(&self) -> Avm2Domain<'gc> {
        self.avm2_domain.unwrap()
    }

    pub fn try_avm2_domain(&self) -> Option<Avm2Domain<'gc>> {
        self.avm2_domain
    }

    /// Immediately releases GPU render caches (immutable bitmap fill handles, Graphic
    /// tessellations, MorphShape frame handles, and embedded SWF glyph handles) for
    /// this movie while preserving lightweight SWF metadata so any lingering off-stage
    /// references remain safe and re-upload on demand.
    pub fn evict_render_caches(&self) -> usize {
        let mut evicted = 0;
        for character in self.characters.values() {
            match character {
                Character::Bitmap(bitmap) => {
                    if bitmap.clear_cached_handle() {
                        evicted += 1;
                    }
                }
                Character::Graphic(graphic) => {
                    evicted += graphic.clear_tessellation_cache();
                }
                Character::MorphShape(morph) => {
                    evicted += morph.clear_shape_handles();
                }
                Character::Font(font) => {
                    evicted += font.evict_all_swf_glyph_handles();
                }
                _ => {}
            }
        }
        evicted
    }

    /// Scans up to `max_scan` characters starting from `*char_cursor` and evicts up to
    /// `max_evict` idle GPU render handles. Returns `(scanned, evicted, wrapped_around)`.
    fn sweep_idle_characters_bounded(
        &self,
        now_ms: u64,
        bitmap_idle_ms: Option<u64>,
        shape_idle_ms: Option<u64>,
        char_cursor: &mut usize,
        max_scan: usize,
        max_evict: usize,
    ) -> (usize, usize, bool) {
        let len = self.characters.len();
        if len == 0 || max_scan == 0 || max_evict == 0 {
            *char_cursor = 0;
            return (0, 0, true);
        }
        let start = *char_cursor % len;
        let mut scanned = 0;
        let mut evicted = 0;
        for character in self.characters.values().skip(start) {
            if scanned >= max_scan || evicted >= max_evict {
                break;
            }
            match character {
                Character::Bitmap(bitmap) => {
                    if let Some(idle_ms) = bitmap_idle_ms
                        && bitmap.evict_cached_handle_if_idle(now_ms, idle_ms)
                    {
                        evicted += 1;
                    }
                }
                Character::Graphic(graphic) => {
                    if let Some(idle_ms) = shape_idle_ms {
                        evicted += graphic.evict_tessellation_if_idle(now_ms, idle_ms);
                    }
                }
                Character::MorphShape(morph) => {
                    if let Some(idle_ms) = shape_idle_ms {
                        evicted += morph.evict_shape_handles_if_idle(now_ms, idle_ms);
                    }
                }
                _ => {}
            }
            scanned += 1;
        }
        let next = start + scanned;
        if next >= len {
            *char_cursor = 0;
            (scanned, evicted, true)
        } else {
            *char_cursor = next;
            (scanned, evicted, false)
        }
    }
}

pub struct MovieLibrarySource<'a, 'gc> {
    pub library: &'a MovieLibrary<'gc>,
}

impl ruffle_render::bitmap::BitmapSource for MovieLibrarySource<'_, '_> {
    fn bitmap_size(&self, id: u16) -> Option<ruffle_render::bitmap::BitmapSize> {
        if let Some(Character::Bitmap(bitmap)) = self.library.characters.get(&id) {
            Some(bitmap.compressed().size())
        } else {
            None
        }
    }

    fn bitmap_handle(&self, id: u16, backend: &mut dyn RenderBackend) -> Option<BitmapHandle> {
        let Some(Character::Bitmap(bitmap)) = self.library.characters.get(&id) else {
            return None;
        };

        match bitmap.bitmap_handle(backend) {
            Ok(handle) => Some(handle),
            Err(e) => {
                tracing::error!("Failed to register bitmap character {id}: {e}");
                None
            }
        }
    }
}

#[derive(Collect)]
#[collect(no_drop)]
struct MovieLibraries<'gc>(HashMap<SwfMovie<'gc>, MovieLibrary<'gc>>);

impl<'gc> MovieLibraries<'gc> {
    fn new() -> Self {
        Self(HashMap::new())
    }

    fn get(&self, key: SwfMovie<'gc>) -> Option<&MovieLibrary<'gc>> {
        self.0.get(&key)
    }

    fn get_or_insert_mut(&mut self, movie: SwfMovie<'gc>) -> &mut MovieLibrary<'gc> {
        self.0
            .entry(movie)
            .or_insert_with(|| MovieLibrary::new(movie))
    }

    fn known_movies(&self) -> impl Iterator<Item = SwfMovie<'gc>> {
        self.0.keys().copied()
    }
}

/// Symbol library for multiple movies.
#[derive(Collect)]
#[collect(no_drop)]
pub struct Library<'gc> {
    /// All the movie libraries.
    movie_libraries: MovieLibraries<'gc>,

    /// A cache of seen device fonts.
    // TODO: Descriptors shouldn't be stored in fonts. Fonts should be a list that we iterate and ask "do you match". A font can have zero or many names.
    device_fonts: FontMap<'gc>,

    /// "Global" embedded fonts, registered through AVM2 `Font.registerFont`.
    /// These should be checked before any Movie-specific library's own fonts.
    global_fonts: FontMap<'gc>,

    /// A set of which fonts we've asked from the backend already, to help with negative caching.
    /// If we've asked for a specific font, record it here and don't ask again.
    font_lookup_cache: FnvHashSet<FontQuery>,

    /// Cached font sort queries.
    font_sort_cache: FnvHashMap<FontQuery, Vec<Font<'gc>>>,

    /// The implementation names of each default font.
    default_font_names: FnvHashMap<DefaultFont, Vec<String>>,

    /// The cached list of implementations per default font.
    default_font_cache: FnvHashMap<(DefaultFont, bool, bool), Vec<Font<'gc>>>,

    /// A list of the symbols associated with specific AVM2 constructor
    /// prototypes.
    avm2_class_registry: Avm2ClassRegistry<'gc>,

    /// Cross-frame and cross-instance cache of rendered filtered display object stamps.
    #[collect(require_static)]
    filter_stamp_cache: FilterStampCache,

    /// Optional idle-expiry policy for SWF render/shape/glyph caches.
    #[collect(require_static)]
    cache_policy: CachePolicy,

    /// Round-robin cursors for bounded per-frame idle cache sweeping.
    #[collect(require_static)]
    sweep_state: LibrarySweepState,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct LibraryMemoryStats {
    pub movie_libraries: usize,
    pub movie_swf_bytes: u64,
    pub movie_characters: usize,
    pub live_bitmap_handles: usize,
    pub live_shape_handles: usize,
    pub movie_sounds: usize,
    pub avm2_class_registry: usize,
}

#[derive(Default)]
struct LibrarySweepState {
    swf_movie_cursor: usize,
    swf_char_cursor: usize,
    swf_glyph_font_cursor: usize,
    swf_glyph_slot_cursor: usize,
    font_face_font_cursor: usize,
    font_face_slot_cursor: usize,
}

impl<'gc> Library<'gc> {
    pub fn empty() -> Self {
        Self {
            movie_libraries: MovieLibraries::new(),
            device_fonts: Default::default(),
            global_fonts: Default::default(),
            font_lookup_cache: Default::default(),
            font_sort_cache: Default::default(),
            default_font_names: Default::default(),
            default_font_cache: Default::default(),
            avm2_class_registry: Default::default(),
            filter_stamp_cache: FilterStampCache::new(),
            cache_policy: CachePolicy::from_env(),
            sweep_state: LibrarySweepState::default(),
        }
    }

    pub fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.cache_policy = policy;
    }

    pub fn cache_policy(&self) -> CachePolicy {
        self.cache_policy
    }

    /// Immediately releases GPU render caches (bitmap fills, shape tessellations,
    /// morph handles, embedded glyph handles) for a movie being unloaded.
    pub fn evict_movie_render_caches(&self, movie: SwfMovie<'gc>) -> usize {
        if let Some(library) = self.movie_libraries.get(movie) {
            let evicted = library.evict_render_caches();
            if evicted > 0 {
                tracing::debug!(
                    url = movie.url(),
                    evicted,
                    "Evicted GPU render caches for unloaded SWF movie"
                );
            }
            evicted
        } else {
            0
        }
    }

    pub fn library_for_movie(&self, movie: SwfMovie<'gc>) -> Option<&MovieLibrary<'gc>> {
        self.movie_libraries.get(movie)
    }

    pub fn library_for_movie_mut(&mut self, movie: SwfMovie<'gc>) -> &mut MovieLibrary<'gc> {
        self.movie_libraries.get_or_insert_mut(movie)
    }

    pub fn known_movies(&self) -> impl Iterator<Item = SwfMovie<'gc>> {
        self.movie_libraries.known_movies()
    }

    /// Returns the default Font implementations behind the built in names (ie `_sans`)
    pub fn default_font(
        &mut self,
        name: DefaultFont,
        is_bold: bool,
        is_italic: bool,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Vec<Font<'gc>> {
        // Can't use entry api here as we want to use self for `load_device_font`.
        // Cache the value as this will be looked up a lot, and font lookup by name can be expensive if lots of fonts exist.
        if let Some(cache) = self.default_font_cache.get(&(name, is_bold, is_italic)) {
            return cache.clone();
        }

        let mut result = vec![];
        // First try to find exactly matching fonts in the configured order.
        for name in self.default_font_names.entry(name).or_default().clone() {
            let query = FontQuery::new(FontType::Device, name, is_bold, is_italic);
            if let Some(font) = self.get_or_load_exact_device_font(&query, ui, renderer, gc_context)
            {
                result.push(font);
            }
        }

        // Nothing found, try a compatible font.
        if result.is_empty() {
            for name in self.default_font_names.entry(name).or_default().clone() {
                let query = FontQuery::new(FontType::Device, name, is_bold, is_italic);
                if let Some(font) = self.device_fonts.find(&query) {
                    result.push(font);
                }
            }
        }

        // Keep the configured default faces (and the first face's metrics),
        // then append backend-provided glyph fallbacks. Do not use
        // get_or_sort_device_fonts here: that path itself appends default sans.
        if let Some(primary) = result.first() {
            let query = FontQuery::new(
                FontType::Device,
                primary.descriptor().name().to_owned(),
                is_bold,
                is_italic,
            );
            for font in self.backend_sorted_device_fonts(&query, ui, renderer, gc_context) {
                if !result
                    .iter()
                    .any(|existing| existing.descriptor() == font.descriptor())
                {
                    result.push(font);
                }
            }
        }

        self.default_font_cache
            .insert((name, is_bold, is_italic), result.clone());
        result
    }

    /// Returns the device font exactly matching the requested options.
    fn get_or_load_exact_device_font(
        &mut self,
        query: &FontQuery,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Option<Font<'gc>> {
        // If we have the exact matching font already, use that
        // TODO: We should instead ask each font if it matches a given name. Partial matches are allowed, and fonts may have any amount of names.
        if let Some(font) = self.device_fonts.get(query) {
            return Some(font);
        }

        // We don't have this font already. Did we ask for it before?
        let new_request = self.font_lookup_cache.insert(query.clone());
        if new_request {
            // First time asking for this font, see if our backend can provide anything relevant
            ui.load_device_font(query, &mut |definition| {
                self.register_device_font(gc_context, renderer, definition)
            });

            // Check again. A backend may or may not have provided some new fonts,
            // and they may or may not be relevant to the one we're asking for.
            if let Some(font) = self.device_fonts.get(query) {
                return Some(font);
            }

            let name = &query.name;
            let is_bold = query.is_bold;
            let is_italic = query.is_italic;
            tracing::warn!("Unknown device font \"{name}\" (bold: {is_bold}, italic: {is_italic})");
        }

        None
    }

    /// Returns the device font compatible with the requested options.
    pub fn get_or_load_device_font(
        &mut self,
        name: &str,
        is_bold: bool,
        is_italic: bool,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Option<Font<'gc>> {
        let query = FontQuery::new(FontType::Device, name.to_owned(), is_bold, is_italic);

        // Try to find an exactly matching font.
        if let Some(font) = self.get_or_load_exact_device_font(&query, ui, renderer, gc_context) {
            return Some(font);
        }

        // Fallback: Try to find an existing font to re-use instead of giving up.
        self.device_fonts.find(&query)
    }

    fn backend_sorted_device_fonts(
        &mut self,
        query: &FontQuery,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Vec<Font<'gc>> {
        // First, ask the backend to sort the fonts for us.
        let fonts = ui.sort_device_fonts(query, &mut |definition| {
            self.register_device_font(gc_context, renderer, definition)
        });

        fonts
            .iter()
            .filter_map(|font_query| self.device_fonts.get(font_query))
            .collect()
    }

    fn sort_device_fonts(
        &mut self,
        query: &FontQuery,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Vec<Font<'gc>> {
        let fonts = self.backend_sorted_device_fonts(query, ui, renderer, gc_context);

        if !fonts.is_empty() {
            return self.with_default_sans_fallbacks(
                fonts,
                query.is_bold,
                query.is_italic,
                ui,
                renderer,
                gc_context,
            );
        }

        // When the backend failed (or doesn't support sorting fonts), fall back
        // to loading one font only without sorting.
        let mut fonts = self
            .get_or_load_device_font(
                &query.name,
                query.is_bold,
                query.is_italic,
                ui,
                renderer,
                gc_context,
            )
            .map(|font| vec![font])
            .unwrap_or_default();

        fonts = self.with_default_sans_fallbacks(
            fonts,
            query.is_bold,
            query.is_italic,
            ui,
            renderer,
            gc_context,
        );

        fonts
    }

    fn with_default_sans_fallbacks(
        &mut self,
        mut fonts: Vec<Font<'gc>>,
        is_bold: bool,
        is_italic: bool,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Vec<Font<'gc>> {
        let fallback_fonts = self.default_font(
            DefaultFont::Sans,
            is_bold,
            is_italic,
            ui,
            renderer,
            gc_context,
        );

        for fallback_font in fallback_fonts {
            if !fonts
                .iter()
                .any(|font| font.descriptor() == fallback_font.descriptor())
            {
                fonts.push(fallback_font);
            }
        }

        fonts
    }

    pub fn get_or_sort_device_fonts(
        &mut self,
        name: &str,
        is_bold: bool,
        is_italic: bool,
        ui: &dyn UiBackend,
        renderer: &mut dyn RenderBackend,
        gc_context: &Mutation<'gc>,
    ) -> Vec<Font<'gc>> {
        // TODO We should be able to return a &Vec here, but (1) the borrow
        //   checker is too strict and doesn't allow if branching, and
        //   (2) there's no way to insert a value and get a reference to
        //   it at the same time.
        let query = FontQuery::new(FontType::Device, name.to_owned(), is_bold, is_italic);
        if let Some(fonts) = self.font_sort_cache.get(&query) {
            return fonts.clone();
        }

        let fonts = self.sort_device_fonts(&query, ui, renderer, gc_context);
        self.font_sort_cache.insert(query, fonts.clone());
        fonts
    }

    pub fn set_default_font(&mut self, font: DefaultFont, names: Vec<String>) {
        self.default_font_names.insert(font, names);
        self.default_font_cache.clear();
    }

    pub fn register_device_font(
        &mut self,
        gc_context: &Mutation<'gc>,
        renderer: &mut dyn RenderBackend,
        definition: FontDefinition<'_>,
    ) {
        match definition {
            FontDefinition::SwfTag(tag, encoding) => {
                let font =
                    Font::from_font2_tag(gc_context, renderer, tag, encoding, FontType::Device);
                let name = font.descriptor().name().to_owned();
                let is_bold = font.descriptor().bold();
                let is_italic = font.descriptor().italic();
                tracing::debug!(
                    "Loaded new device font \"{name}\" (bold: {is_bold}, italic: {is_italic}) from swf tag"
                );
                self.device_fonts.register(font);
            }
            FontDefinition::FontFile {
                name,
                is_bold,
                is_italic,
                data,
                index,
            } => {
                let descriptor = FontDescriptor::from_parts(&name, is_bold, is_italic);
                if let Ok(font) =
                    Font::from_font_file(gc_context, descriptor, data, index, FontType::Device)
                {
                    let name = font.descriptor().name().to_owned();
                    tracing::debug!(
                        "Loaded new device font \"{name}\" (bold: {is_bold}, italic: {is_italic}) from file"
                    );
                    self.device_fonts.register(font);
                } else {
                    tracing::warn!("Failed to load device font from file");
                }
            }
            FontDefinition::ExternalRenderer {
                name,
                is_bold,
                is_italic,
                font_renderer,
            } => {
                let descriptor = FontDescriptor::from_parts(&name, is_bold, is_italic);
                let font = Font::from_renderer(gc_context, descriptor, font_renderer);
                tracing::debug!(
                    "Loaded new externally rendered font \"{name}\" (bold: {is_bold}, italic: {is_italic})"
                );
                self.device_fonts.register(font);
            }
        }
        self.default_font_cache.clear();
    }

    /// Find a font by its name and parameters.
    pub fn get_embedded_font_by_name(
        &self,
        name: &str,
        font_type: FontType,
        is_bold: bool,
        is_italic: bool,
        movie: Option<SwfMovie<'gc>>,
    ) -> Option<Font<'gc>> {
        let query = FontQuery::new(font_type, name.to_owned(), is_bold, is_italic);
        if let Some(font) = self.global_fonts.find(&query) {
            return Some(font);
        }
        if let Some(movie) = movie
            && let Some(library) = self.library_for_movie(movie)
        {
            if let Some((_, font)) = library.character_by_export_name(&WString::from_utf8(name)) {
                // Exporting a font seems to override font lookup completely.
                return if let Character::Font(font) = font {
                    Some(font)
                } else {
                    None
                };
            }
            if let Some(font) = library.fonts.find(&query) {
                return Some(font);
            }
        }
        None
    }

    pub fn global_fonts(&self) -> Vec<Font<'gc>> {
        self.global_fonts.all()
    }

    pub fn register_global_font(&mut self, font: Font<'gc>) {
        self.global_fonts.register(font);
    }

    /// Get the AVM2 class registry.
    pub fn avm2_class_registry(&self) -> &Avm2ClassRegistry<'gc> {
        &self.avm2_class_registry
    }

    /// Mutate the AVM2 class registry.
    pub fn avm2_class_registry_mut(&mut self) -> &mut Avm2ClassRegistry<'gc> {
        &mut self.avm2_class_registry
    }

    pub fn filter_stamp_cache(&self) -> &FilterStampCache {
        &self.filter_stamp_cache
    }

    pub fn filter_stamp_cache_mut(&mut self) -> &mut FilterStampCache {
        &mut self.filter_stamp_cache
    }

    pub fn memory_diagnostic_stats(&self) -> LibraryMemoryStats {
        let mut stats = LibraryMemoryStats {
            movie_libraries: self.movie_libraries.0.len(),
            avm2_class_registry: self.avm2_class_registry.class_map.len(),
            ..Default::default()
        };
        for (movie, lib) in &self.movie_libraries.0 {
            stats.movie_swf_bytes = stats
                .movie_swf_bytes
                .saturating_add(movie.data().len() as u64);
            stats.movie_characters = stats.movie_characters.saturating_add(lib.characters.len());
            for character in lib.characters.values() {
                match character {
                    Character::Bitmap(bitmap) => {
                        if bitmap.has_cached_handle() {
                            stats.live_bitmap_handles = stats.live_bitmap_handles.saturating_add(1);
                        }
                    }
                    Character::Graphic(graphic) => {
                        stats.live_shape_handles = stats
                            .live_shape_handles
                            .saturating_add(graphic.tessellation_cache_len());
                    }
                    Character::MorphShape(morph) => {
                        stats.live_shape_handles = stats
                            .live_shape_handles
                            .saturating_add(morph.live_shape_handle_count());
                    }
                    Character::Sound(_) => {
                        stats.movie_sounds = stats.movie_sounds.saturating_add(1);
                    }
                    _ => {}
                }
            }
        }
        stats
    }

    /// Evicts cached font resources, idle/evicted filter stamps, and any configured
    /// bounded idle-expiry SWF / shape / glyph GPU caches.
    /// Meant to be called once per rendered frame.
    pub fn sweep_font_caches(&mut self) {
        for font in self.device_fonts.iter_all() {
            font.sweep_caches();
        }
        self.filter_stamp_cache.end_frame();

        if !self.cache_policy.any_enabled() {
            return;
        }
        let now_ms = cache_clock_ms();
        self.sweep_idle_swf_characters_bounded(now_ms);
        self.sweep_idle_glyph_caches_bounded(now_ms);
    }

    fn sweep_idle_swf_characters_bounded(&mut self, now_ms: u64) {
        let bitmap_idle_ms = self.cache_policy.swf_bitmap_idle_ms();
        let shape_idle_ms = self.cache_policy.shape_idle_ms();
        if bitmap_idle_ms.is_none() && shape_idle_ms.is_none() {
            return;
        }

        let movie_count = self.movie_libraries.0.len();
        if movie_count == 0 {
            return;
        }

        let mut remaining_scan = MAX_SWF_CHAR_SWEEP_PER_FRAME;
        let mut remaining_evict = MAX_SWF_CHAR_EVICTIONS_PER_FRAME;
        let mut movies_visited = 0;

        while remaining_scan > 0 && remaining_evict > 0 && movies_visited < movie_count {
            let idx = self.sweep_state.swf_movie_cursor % movie_count;
            let Some(lib) = self.movie_libraries.0.values().nth(idx) else {
                break;
            };
            let (scanned, evicted, wrapped) = lib.sweep_idle_characters_bounded(
                now_ms,
                bitmap_idle_ms,
                shape_idle_ms,
                &mut self.sweep_state.swf_char_cursor,
                remaining_scan,
                remaining_evict,
            );
            remaining_scan = remaining_scan.saturating_sub(scanned);
            remaining_evict = remaining_evict.saturating_sub(evicted);
            if wrapped {
                self.sweep_state.swf_movie_cursor = (idx + 1) % movie_count;
                movies_visited += 1;
            } else {
                break;
            }
        }
    }

    fn sweep_idle_glyph_caches_bounded(&mut self, now_ms: u64) {
        let swf_glyph_idle_ms = self.cache_policy.swf_glyph_idle_ms();
        let font_face_idle_ms = self.cache_policy.font_face_idle_ms();
        if swf_glyph_idle_ms.is_none() && font_face_idle_ms.is_none() {
            return;
        }

        let (swf_font_budget, swf_glyph_budget, swf_evict_budget) =
            match (swf_glyph_idle_ms.is_some(), font_face_idle_ms.is_some()) {
                (true, true) => (
                    MAX_GLYPH_SWEEP_FONTS_PER_FRAME / 2,
                    MAX_GLYPH_SWEEP_GLYPHS_PER_FRAME / 2,
                    MAX_GLYPH_SWEEP_EVICTIONS_PER_FRAME / 2,
                ),
                (true, false) => (
                    MAX_GLYPH_SWEEP_FONTS_PER_FRAME,
                    MAX_GLYPH_SWEEP_GLYPHS_PER_FRAME,
                    MAX_GLYPH_SWEEP_EVICTIONS_PER_FRAME,
                ),
                (false, _) => (0, 0, 0),
            };

        let mut used_fonts = 0usize;
        let mut used_glyphs = 0usize;
        let mut used_evictions = 0usize;

        if let Some(idle_ms) = swf_glyph_idle_ms {
            let embedded_fonts: Vec<Font<'gc>> = self
                .movie_libraries
                .0
                .values()
                .flat_map(|lib| lib.fonts.iter_all())
                .chain(self.global_fonts.iter_all())
                .collect();
            let (f, g, e) = sweep_font_list_bounded(
                &embedded_fonts,
                false,
                now_ms,
                idle_ms,
                &mut self.sweep_state.swf_glyph_font_cursor,
                &mut self.sweep_state.swf_glyph_slot_cursor,
                swf_font_budget,
                swf_glyph_budget,
                swf_evict_budget,
            );
            used_fonts += f;
            used_glyphs += g;
            used_evictions += e;
        }

        if let Some(idle_ms) = font_face_idle_ms {
            // Carry over any unused budget from the embedded-SWF glyph pass.
            let rem_fonts = MAX_GLYPH_SWEEP_FONTS_PER_FRAME.saturating_sub(used_fonts);
            let rem_glyphs = MAX_GLYPH_SWEEP_GLYPHS_PER_FRAME.saturating_sub(used_glyphs);
            let rem_evictions = MAX_GLYPH_SWEEP_EVICTIONS_PER_FRAME.saturating_sub(used_evictions);
            let device_fonts: Vec<Font<'gc>> = self.device_fonts.iter_all().collect();
            sweep_font_list_bounded(
                &device_fonts,
                true,
                now_ms,
                idle_ms,
                &mut self.sweep_state.font_face_font_cursor,
                &mut self.sweep_state.font_face_slot_cursor,
                rem_fonts,
                rem_glyphs,
                rem_evictions,
            );
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn sweep_font_list_bounded(
    fonts: &[Font<'_>],
    is_font_face: bool,
    now_ms: u64,
    idle_ms: u64,
    font_cursor: &mut usize,
    slot_cursor: &mut usize,
    max_fonts: usize,
    max_glyphs: usize,
    max_evictions: usize,
) -> (usize, usize, usize) {
    if fonts.is_empty() || max_fonts == 0 || max_glyphs == 0 || max_evictions == 0 {
        return (0, 0, 0);
    }
    let mut fonts_visited = 0usize;
    let mut glyphs_scanned = 0usize;
    let mut evicted_total = 0usize;
    let font_limit = max_fonts.min(fonts.len());

    while fonts_visited < font_limit && glyphs_scanned < max_glyphs && evicted_total < max_evictions
    {
        let idx = *font_cursor % fonts.len();
        let font = fonts[idx];
        let prev_slot = *slot_cursor;
        let (scanned, evicted) = font.evict_idle_glyphs_bounded(
            is_font_face,
            now_ms,
            idle_ms,
            slot_cursor,
            max_glyphs - glyphs_scanned,
            max_evictions - evicted_total,
        );
        glyphs_scanned += scanned;
        evicted_total += evicted;
        fonts_visited += 1;

        // Advance to next font when we completed or wrapped this font's glyph array.
        if scanned == 0 || *slot_cursor <= prev_slot {
            *slot_cursor = 0;
            *font_cursor = (idx + 1) % fonts.len();
        }
    }
    (fonts_visited, glyphs_scanned, evicted_total)
}

#[derive(Collect, Default)]
#[collect(no_drop)]
struct FontMap<'gc>(FnvHashMap<FontQuery, Font<'gc>>);

impl<'gc> FontMap<'gc> {
    pub fn register(&mut self, font: Font<'gc>) {
        self.register_with_descriptor(font, font.descriptor());
    }

    pub fn register_with_descriptor(&mut self, font: Font<'gc>, descriptor: &FontDescriptor) {
        self.0
            .entry(FontQuery::from_descriptor(font.font_type(), descriptor))
            .or_insert(font);
    }

    pub fn get(&self, font_query: &FontQuery) -> Option<Font<'gc>> {
        self.0.get(font_query).copied()
    }

    pub fn find(&self, font_query: &FontQuery) -> Option<Font<'gc>> {
        // The order here is specific, and tested in `tests/swfs/fonts/embed_matching/fallback_preferences`

        // Exact match
        if let Some(font) = self.get(font_query) {
            return Some(font);
        }

        let is_italic = font_query.is_italic;
        let is_bold = font_query.is_bold;

        let mut fallback_query = font_query.clone();
        if is_italic ^ is_bold {
            // If one is set (but not both), then try upgrading to bold italic...
            fallback_query.is_bold = true;
            fallback_query.is_italic = true;
            if let Some(font) = self.get(&fallback_query) {
                return Some(font);
            }

            // and then downgrading to regular
            fallback_query.is_bold = false;
            fallback_query.is_italic = false;
            if let Some(font) = self.get(&fallback_query) {
                return Some(font);
            }

            // and then finally whichever one we don't have set
            fallback_query.is_bold = !is_bold;
            fallback_query.is_italic = !is_italic;
            if let Some(font) = self.get(&fallback_query) {
                return Some(font);
            }
        } else {
            // We don't have an exact match and we were either looking for regular or bold-italic

            if is_italic && is_bold {
                // Do we have regular? (unless we already looked for it)
                fallback_query.is_bold = false;
                fallback_query.is_italic = false;
                if let Some(font) = self.get(&fallback_query) {
                    return Some(font);
                }
            }

            // Do we have bold?
            fallback_query.is_bold = true;
            fallback_query.is_italic = false;
            if let Some(font) = self.get(&fallback_query) {
                return Some(font);
            }

            // Do we have italic?
            fallback_query.is_bold = false;
            fallback_query.is_italic = true;
            if let Some(font) = self.get(&fallback_query) {
                return Some(font);
            }

            if !is_bold && !is_italic {
                // Do we have bold italic? (unless we already looked for it)
                fallback_query.is_bold = true;
                fallback_query.is_italic = true;
                if let Some(font) = self.get(&fallback_query) {
                    return Some(font);
                }
            }
        }

        None
    }

    pub fn all(&self) -> Vec<Font<'gc>> {
        self.0.values().copied().collect()
    }

    pub fn iter_all(&self) -> impl Iterator<Item = Font<'gc>> {
        self.0.values().copied()
    }
}
