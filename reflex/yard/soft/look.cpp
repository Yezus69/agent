#include "look.h"

#include "core/math/math_funcs.h"
#include "servers/rendering/dummy/storage/material_storage.h"
#include "servers/rendering/rendering_server.h"

#include <math.h>

using namespace RendererDummy;

float soft_linear(float a) {
	return a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f);
}

struct Both {
	const DummyMaterial *material;
	const DummyShader *shader;
	SoftLook *look;
};

static Variant parameter(void *p_who, const StringName &p_name) {
	const Both &who = *(const Both *)p_who;
	const Variant *v = who.material->params.getptr(p_name);
	if (v && who.look->finer > 1 && p_name == "brush" && (float)*v > 0) { // look_screen.gdshader: fewer and wider steps reach as far
		float steps = MAX(roundf((float)*v / who.look->finer), 1.0f);
		who.look->stroke = (float)*v / steps;
		return steps;
	}
	return v ? *v : Variant();
}

static RID picture_of(const Both &p_who, const StringName &p_name) {
	Variant v = parameter((void *)&p_who, p_name);
	if (v.get_type() == Variant::ARRAY && ((Array)v).size()) {
		v = ((Array)v)[0];
	}
	RID r = v;
	if (r.is_null()) {
		const RID *d = p_who.shader->default_textures.getptr(p_name);
		if (d) {
			r = *d;
		}
	}
	return r;
}

static const SoftTexture *picture(void *p_who, const StringName &p_name) {
	return soft_texture(picture_of(*(const Both *)p_who, p_name));
}

static void read(SoftLook *l, const Both &p_who, int p_mode) {
	l->priority = p_who.material->priority;
	l->next = p_who.material->next_pass;
	SoftSource *source = soft_source(p_who.shader->code, p_mode);
	const ShaderLanguage::ShaderNode *tree = soft_tree(source);
	if (!tree) {
		return;
	}
	auto says = [&](const char *p_word) { return tree->render_modes.has(StringName(p_word)); };
	l->cull = says("cull_front") ? SoftLook::FRONT : says("cull_disabled") ? SoftLook::NONE : SoftLook::BACK;
	l->mix = says("blend_add") ? SoftLook::ADD : says("blend_sub") ? SoftLook::SUBTRACT : says("blend_mul") ? SoftLook::TIMES : says("blend_premul_alpha") ? SoftLook::READY : SoftLook::MIX;
	l->plain = says("unshaded");
	l->see_through = says("depth_test_disabled");
	l->keeps_depth = says("depth_draw_always") || says("depth_prepass_alpha");
	l->no_fog = says("fog_disabled");
	soft_fill(l->fill, source, (void *)&p_who, parameter, picture);
	const SoftCode *code = l->fill.code;
	if (!code) {
		return;
	}
	l->kind = code->has_alpha || l->mix != SoftLook::MIX || code->reads_screen || l->see_through ? SoftLook::GLASS : code->cuts ? SoftLook::CUT : SoftLook::SOLID;
	for (const SoftSampler &s : code->samplers) {
		l->pictures.push_back(picture_of(p_who, s.name));
	}
	if (p_mode == RSE::SHADER_SKY) {
		soft_fill(l->light, source, (void *)&p_who, parameter, picture, true);
		for (uint32_t i = 0; l->light.code && i < l->light.code->samplers.size(); i++) {
			l->light_pictures.push_back(picture_of(p_who, l->light.code->samplers[i].name));
		}
	}
	for (const KeyValue<StringName, ShaderLanguage::ShaderNode::Uniform> &u : tree->uniforms) {
		if (u.value.scope == ShaderLanguage::ShaderNode::Uniform::SCOPE_INSTANCE) {
			l->own.push_back({ u.key, soft_instance_slot(source, u.key), u.value.type, soft_is_color(u.value) });
		}
	}
}

const SoftLook *soft_look(RID p_material, uint32_t p_picture, int p_mode, float p_finer) {
	MaterialStorage *all = MaterialStorage::get_singleton();
	DummyMaterial *m = p_material.is_valid() ? all->get_material(p_material) : nullptr;
	DummyShader *s = m ? all->get_shader(m->shader) : nullptr;
	if (!s) { // white, as the card draws it
		static DummyMaterial white;
		static DummyShader none;
		if (p_mode != RSE::SHADER_SPATIAL) {
			return nullptr;
		}
		none.code = "shader_type spatial;";
		m = &white;
		s = &none;
	}
	SoftLook *l = (SoftLook *)m->drawn;
	if (!l) {
		l = memnew(SoftLook());
		m->drawn = l;
		l->version = m->version - 1;
	}
	if (l->version != m->version || l->shader_version != s->version || l->finer != p_finer) {
		*l = SoftLook();
		l->version = m->version;
		l->shader_version = s->version;
		l->seen = p_picture;
		l->finer = p_finer;
		l->stroke = 1;
		read(l, { m, s, l }, p_mode);
	} else if (l->seen != p_picture) {
		l->seen = p_picture;
		auto again = [](const LocalVector<RID> &p_from, LocalVector<const SoftTexture *> &r_to) {
			for (uint32_t i = 0; i < p_from.size(); i++) {
				if (r_to[i]) {
					r_to[i] = soft_texture(p_from[i]);
				}
			}
		};
		again(l->pictures, l->fill.pictures);
		again(l->light_pictures, l->light.pictures);
	}
	return l;
}
