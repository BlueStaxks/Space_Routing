#pragma once
#include "types.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

void initShaders(GLuint& planetShader, GLuint& trailShader);
void setupOpenGLBuffers(GPUResources& res);
void renderScene(NavState& s, GPUResources& res, glm::mat4& proj, glm::mat4& view, GLuint planetShader, GLuint trailShader, glm::vec3 trailAnchor);
glm::vec3 calculateCameraPos(glm::vec3 target, float dist, float pitch, float yaw);