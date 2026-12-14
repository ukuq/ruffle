use crate::custom_event::RuffleEvent;
use crate::diagnostics::ProcessMetrics;
use crate::gui::FilePicker;
use crate::player::LaunchOptions;
use crate::preferences::GlobalPreferences;
use ruffle_frontend_utils::backends::navigator::RequestInterceptor;
use ruffle_frontend_utils::content::ContentDescriptor;
use ruffle_render_wgpu::descriptors::Descriptors;
use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use unic_langid::LanguageIdentifier;
use url::Url;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoopProxy};
use winit::window::WindowId;

/// Application display name and storage directory branding for desktop frontends
/// embedding `ruffle_desktop`.
#[derive(Clone, Debug)]
pub struct AppBranding {
    /// Display name used in window titles (e.g. `"Ruffle"`).
    pub app_name: &'static str,
    /// Directory name used under local data / config / cache directories (e.g. `"ruffle"`).
    pub dir_name: &'static str,
    /// Default `RUST_LOG` filter when `RUST_LOG` is unset.
    pub default_log_filter: &'static str,
}

impl Default for AppBranding {
    fn default() -> Self {
        Self {
            app_name: "Ruffle",
            dir_name: "ruffle",
            default_log_filter: "warn,ruffle=info,avm_trace=info",
        }
    }
}

/// Result returned by [`DesktopExtension::configure_navigator`].
#[derive(Default)]
pub struct NavigatorHookResult {
    /// Optional in-process HTTP request interceptor installed on the movie's navigator.
    pub request_interceptor: Option<Rc<dyn RequestInterceptor>>,
    /// Automatically allow outgoing socket connections without prompting
    /// (e.g. for movies served through a virtual HTTP host whose game servers
    /// reside on external domains).
    pub auto_allow_sockets: bool,
}

/// Context passed to menu-bar and overlay hooks of [`DesktopExtension`].
pub struct ExtensionMenuContext<'a> {
    pub locale: &'a LanguageIdentifier,
    pub event_loop: &'a EventLoopProxy<RuffleEvent>,
    pub default_launch_options: &'a LaunchOptions,
    pub currently_opened: Option<&'a (ContentDescriptor, LaunchOptions)>,
    pub preferences: &'a GlobalPreferences,
    pub player_active: bool,
}

/// Context passed to [`DesktopExtension::handle_extension_event`].
pub struct ExtensionAppContext<'a> {
    pub event_loop: &'a ActiveEventLoop,
    pub event_loop_proxy: &'a EventLoopProxy<RuffleEvent>,
    pub preferences: &'a GlobalPreferences,
    pub descriptors: &'a Arc<Descriptors>,
    pub font_database: &'a fontdb::Database,
    pub file_picker: FilePicker,
}

/// Shared UI-thread handle to the active [`DesktopExtension`].
pub type SharedExtension = Rc<RefCell<Box<dyn DesktopExtension>>>;

/// Extension point allowing downstream desktop applications (such as dedicated
/// game clients) to reuse `ruffle_desktop` without duplicating its event loop,
/// GUI, preferences, or rendering shell.
pub trait DesktopExtension: 'static {
    /// Application branding (window title prefix, default directories, log filter).
    fn branding(&self) -> AppBranding {
        AppBranding::default()
    }

    /// Optional custom window icon; falls back to Ruffle's default icon when `None`.
    fn window_icon(&self) -> Option<winit::window::Icon> {
        None
    }

    /// Optional custom window title for an opened movie; falls back to
    /// `"{app_name} - {content_name}"` when `None`.
    fn window_title(
        &self,
        _movie_url: &Url,
        _content_name: &str,
        _custom_title: Option<&str>,
    ) -> Option<String> {
        None
    }

    /// Optional extra key=value fields appended to `--diagnostics` process metrics.
    fn extra_process_metrics(&self) -> Option<String> {
        None
    }

    /// Configure request interception and socket behavior before a movie loads.
    fn configure_navigator(
        &mut self,
        _movie_url: &Url,
        _opt: &LaunchOptions,
        _preferences: &GlobalPreferences,
    ) -> NavigatorHookResult {
        NavigatorHookResult::default()
    }

    /// Called when the current movie is closed.
    fn on_movie_closed(&mut self) {}

    /// Extra items rendered at the top of the File menu.
    fn file_menu_top_items(&mut self, _ctx: &ExtensionMenuContext<'_>, _ui: &mut egui::Ui) {}

    /// Extra items rendered at the bottom of the View menu.
    fn view_menu_items(&mut self, _ctx: &ExtensionMenuContext<'_>, _ui: &mut egui::Ui) {}

    /// Extra items rendered at the bottom of the Debug menu.
    fn debug_menu_items(&mut self, _ctx: &ExtensionMenuContext<'_>, _ui: &mut egui::Ui) {}

    /// Extra items rendered at the bottom of the Help menu (below About Ruffle).
    fn help_menu_items(&mut self, _ctx: &ExtensionMenuContext<'_>, _ui: &mut egui::Ui) {}

    /// Extra top-level menus or buttons rendered after Help on the menu bar.
    fn extra_menu_bar_items(&mut self, _ctx: &ExtensionMenuContext<'_>, _ui: &mut egui::Ui) {}

    /// Extra floating windows/popups (e.g. confirmation modals) rendered in the main egui context.
    fn show_extra_overlays(&mut self, _ctx: &ExtensionMenuContext<'_>, _egui_ctx: &egui::Context) {}

    /// Whether the non-interactive bottom-left metrics overlay should be rendered.
    fn should_show_metrics_overlay(
        &self,
        _content: Option<&(ContentDescriptor, LaunchOptions)>,
    ) -> bool {
        false
    }

    /// Builds the text displayed in the bottom-left non-interactive metrics overlay.
    fn metrics_overlay_text(
        &self,
        _fps: f64,
        _process: Option<ProcessMetrics>,
        _content: Option<&(ContentDescriptor, LaunchOptions)>,
    ) -> Option<String> {
        None
    }

    /// Handles a custom [`RuffleEvent::Extension`] event sent via `EventLoopProxy`.
    fn handle_extension_event(
        &mut self,
        _event: Box<dyn Any + Send>,
        _ctx: &mut ExtensionAppContext<'_>,
    ) {
    }

    /// Handles window events for secondary windows owned by the extension.
    /// Return `true` if `window_id` belongs to the extension.
    fn handle_secondary_window_event(
        &mut self,
        _window_id: WindowId,
        _event: &WindowEvent,
    ) -> bool {
        false
    }

    /// Called during `ApplicationHandler::about_to_wait`; may return an earlier
    /// wake deadline (e.g. to refresh a secondary window).
    fn about_to_wait(&mut self) -> Option<Instant> {
        None
    }

    /// Called right before process exit while the Tokio runtime is active so
    /// secondary windows and async resources drop cleanly.
    fn on_exit(&mut self) {}
}

/// Default no-op extension used by standard `ruffle_desktop`.
#[derive(Default)]
pub struct DefaultExtension;

impl DesktopExtension for DefaultExtension {}
