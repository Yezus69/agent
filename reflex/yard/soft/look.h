#pragma once
// What a material comes to when it is drawn.
#include "code.h"
#include "soft.h"

struct SoftLook {
	uint32_t version, shader_version, seen;
	float finer, stroke; // stroke: how many of the game's dots its strokes take at a step
	enum { SOLID, CUT, GLASS } kind; // GLASS is mixed with what is behind it
	enum { MIX, ADD, SUBTRACT, TIMES, READY } mix;
	enum { BACK, FRONT, NONE } cull;
	bool plain; // no light falls on it
	bool see_through; // drawn over everything
	bool keeps_depth; // glass that hides what comes behind it
	bool no_fog;
	int priority;
	RID next;
	SoftFill fill, light; // light: of a sky, what falls from it
	LocalVector<RID> pictures, light_pictures;
	struct Own { // a number that every thing has for itself
		StringName name;
		int slot;
		ShaderLanguage::DataType type;
		bool color;
	};
	LocalVector<Own> own;
};

// picture: the number of the picture being drawn; mode: what the shader is for (RSE::ShaderMode); finer: how many dots of the game's own picture lie across one of this
const SoftLook *soft_look(RID p_material, uint32_t p_picture, int p_mode = 0, float p_finer = 1);
float soft_linear(float a); // from the numbers of a picture to light
