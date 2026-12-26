#pragma once
// The shaders of the games, run on sixteen dots at a time. A shader is taken apart once for every kind of material (what is known then falls away), and the rest becomes a list of steps
// over whole batches of dots.
#include "soft.h"

#include "core/string/string_name.h"
#include "core/templates/hash_map.h"
#include "core/templates/local_vector.h"
#include "servers/rendering/shader_language.h"

static const int SOFT_BATCH = 256;

// numbers every shader may ask for; a material's own come after them
enum SoftGiven {
	G_TIME,
	G_SCREEN, // width, height
	G_RAY = 3, // view x = (dot x * ray0 + ray1) * distance, y alike
	G_DOT = 7, // how much of the width and the height a dot is
	G_VIEW = 9, // the matrices column by column
	G_INV_VIEW = 25,
	G_PROJECTION = 41,
	G_INV_PROJECTION = 57,
	G_MODEL = 73,
	G_MODEL_NORMAL = 89,
	G_MODELVIEW = 98,
	G_MODELVIEW_NORMAL = 114,
	G_CUSTOM = 123, // of an instance of many
	G_ID = 127,
	G_LIGHT = 128, // its colour, and whether it shines from everywhere (all bits)
	G_SKY = 132, // the first sun: there or not (all bits), way, colour, energy, size
	G_OWN = 144
};

enum SoftInput { // planes filled by whoever runs the code
	IN_X, // the middle of the dot
	IN_Y,
	IN_W, // how far away
	IN_GX, // how 1 / w changes to the right and down
	IN_GY,
	IN_FRONT, // -1 when seen from the front
	IN_LIGHT, // way to the light, three planes
	IN_LIGHT_POWER = IN_LIGHT + 3,
	IN_PLACE, // corners: x y z, normal x y z, uv, uv2, colour, custom, number
	IN_NORMAL = IN_PLACE + 3,
	IN_UV = IN_NORMAL + 3,
	IN_UV2 = IN_UV + 2,
	IN_COLOR = IN_UV2 + 2,
	IN_CUSTOM = IN_COLOR + 4,
	IN_NUMBER = IN_CUSTOM + 4,
	IN_LINK, // what is carried over from the corners
	SOFT_LINKS = 32,
	IN_ACROSS = IN_LINK + SOFT_LINKS, // and how it changes to the right and down
	IN_DOWN = IN_ACROSS + SOFT_LINKS,
	IN_MANY = IN_DOWN + SOFT_LINKS
};

struct SoftOperand {
	uint32_t at; // in numbers from the start of the working memory
	uint32_t step; // all ones: one for every dot, 0: the same sixteen for all
};

struct SoftStep {
	uint16_t op, slot;
	uint32_t to;
	SoftOperand a, b, c;
	uint32_t parts; // of a look at a picture: which of its numbers are asked for, and 16 when nobody cares for them where `weight` is 0
	SoftOperand weight;
};

struct SoftRun;
struct SoftCode;
struct SoftMadeRun {
	const SoftCode *code;
	const SoftRun *run;
};
typedef void (*SoftMade)(float *p_work, long p_dots, const SoftMadeRun *p_run);

struct SoftList {
	LocalVector<SoftStep> steps;
	uint32_t same = 0; // places of sixteen numbers below this one belong to all dots
	SoftMade made = nullptr; // the same as machine code
};

struct SoftSampler {
	enum Kind { PICTURE, SCREEN, DEPTH, NOTHING } kind;
	bool nearest, repeat, light; // light: its numbers are those of a picture and become light
	StringName name;
};

enum SoftOut {
	OUT_ALBEDO,
	OUT_ALPHA = 3,
	OUT_METALLIC,
	OUT_ROUGHNESS,
	OUT_SPECULAR,
	OUT_EMISSION,
	OUT_NORMAL = OUT_EMISSION + 3,
	OUT_SHADE = OUT_NORMAL + 3,
	OUT_SHADE_LIGHT,
	OUT_THERE, // 0 where the dot is thrown away
	OUT_DIFFUSE,
	OUT_SHINE = OUT_DIFFUSE + 3,
	OUT_PLACE = OUT_SHINE + 3, // in view, or on the screen when that is asked for: x y z w
	OUT_BACK = OUT_PLACE + 4, // light that shines through
	OUT_MANY = OUT_BACK + 3
};

struct SoftCode {
	bool works;
	LocalVector<float> constants; // the first registers
	LocalVector<uint32_t> loads; // the given numbers in the next ones
	SoftList before, place, corner, dot, light;
	LocalVector<SoftOperand> links; // of the corners
	uint64_t link_slopes; // which of them need to be known with their slopes
	LocalVector<uint8_t> flat; // which are the same all over a triangle
	SoftOperand out[OUT_MANY];
	bool constant[OUT_MANY];
	float value[OUT_MANY];
	uint64_t needs; // inputs, up to IN_LINK
	uint32_t same, registers; // sixteen numbers each, then a batch each
	bool moves, on_screen; // the corners are put somewhere else; straight onto the screen
	bool own_light, cuts, has_alpha, reads_screen;
	bool own_alpha; // however thin the thing is made that wears it
	bool asks_thing; // for numbers that every thing has for itself: where it stands and so on
	bool dots_ask_thing; // and what it does with a dot depends on them, not only what it does with a corner
	LocalVector<SoftSampler> samplers;
};

struct SoftSource; // a shader that has been read
SoftSource *soft_source(const String &p_code, int p_mode);
const ShaderLanguage::ShaderNode *soft_tree(const SoftSource *p_source);

// How a material fills the numbers of a shader. Two materials share their code when the same uniforms are 0, 1 or whole numbers, and the same pictures are missing.
struct SoftFill {
	LocalVector<float> values; // from G_OWN on
	LocalVector<const SoftTexture *> pictures; // one per sampler of the code
	const SoftCode *code;
};

typedef Variant (*SoftParameter)(void *p_who, const StringName &p_name);
typedef const SoftTexture *(*SoftPicture)(void *p_who, const StringName &p_name);
void soft_fill(SoftFill &r_fill, SoftSource *p_source, void *p_who, SoftParameter p_parameter, SoftPicture p_picture, bool p_light = false); // light: of a sky, the light that falls from it
static inline bool soft_is_color(const ShaderLanguage::ShaderNode::Uniform &p_uniform) { return p_uniform.use_color || p_uniform.hint == ShaderLanguage::ShaderNode::Uniform::HINT_SOURCE_COLOR; }
void soft_spell(const Variant &p_value, ShaderLanguage::DataType p_type, bool p_light, uint32_t *r_to); // as the numbers of a shader
int soft_instance_slot(const SoftSource *p_source, const StringName &p_name); // where an instance's own number goes in values, -1: nowhere

struct SoftRun { // the working memory of one thing drawn
	float *work; // uniform registers of 16, then planes of a batch
	const SoftTexture *const *pictures;
	const SoftPlanes *screen;
	const float *depth; // 1 / distance
	const float *given;
};

uint32_t soft_plane(const SoftCode *p_code, uint32_t p_input); // where an input lives
void soft_run(const SoftList &p_list, const SoftCode *p_code, const SoftRun &p_run, int p_many);
void soft_prepare(const SoftCode *p_code, const SoftRun &p_run, const float *p_given, bool p_again = false); // the part that is the same for all dots; again: only the given numbers are others
