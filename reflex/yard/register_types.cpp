#include "register_types.h"

#include "soft/soft.h"
#include "yard_fleet.h"
#include "yard_host.h"

#include "core/config/engine.h"
#include "core/object/class_db.h"

static YardHost *host = nullptr;
static YardFleet *fleet = nullptr;

void initialize_yard_module(ModuleInitializationLevel p_level) {
	if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
		return;
	}
	soft_begin();
	GDREGISTER_CLASS(YardHost);
	host = memnew(YardHost);
	Engine::get_singleton()->add_singleton(Engine::Singleton("YardHost", host));
	GDREGISTER_CLASS(YardFleet);
	fleet = memnew(YardFleet);
	Engine::get_singleton()->add_singleton(Engine::Singleton("YardFleet", fleet));
}

void uninitialize_yard_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SCENE && host) {
		Engine::get_singleton()->remove_singleton("YardHost");
		memdelete(host);
		host = nullptr;
		Engine::get_singleton()->remove_singleton("YardFleet");
		memdelete(fleet);
		fleet = nullptr;
	}
}
