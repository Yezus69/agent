// The headless display under another name, so that games which look nice only when somebody looks do so.
#include "soft.h"

#include "servers/display/display_server_headless.h"
#include "servers/rendering/dummy/rasterizer_dummy.h"

class DisplayServerSoft : public DisplayServerHeadless {
	GDSOFTCLASS(DisplayServerSoft, DisplayServerHeadless);

public:
	String get_name() const override { return "soft"; }

	static Vector<String> drivers() { return { "dummy", "vulkan" }; }

	static DisplayServer *create(const String &p_rendering_driver, DisplayServerEnums::WindowMode p_mode, DisplayServerEnums::VSyncMode p_vsync_mode, uint32_t p_flags, const Vector2i *p_position, const Vector2i &p_resolution, int p_screen, DisplayServerEnums::Context p_context, int64_t p_parent_window, Error &r_error) {
		r_error = OK;
		RasterizerDummy::make_current();
		DisplayServerSoft *d = memnew(DisplayServerSoft);
		d->size = p_resolution;
		return d;
	}
};

static const bool known = (DisplayServer::register_create_function("soft", DisplayServerSoft::create, DisplayServerSoft::drivers), true);

bool soft_display() {
	return known && DisplayServer::get_singleton()->get_name() == "soft";
}
