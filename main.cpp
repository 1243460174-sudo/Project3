#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <string>

// ======================== Settings ========================
const unsigned int SCR_WIDTH  = 1280;
const unsigned int SCR_HEIGHT = 720;

// Camera
float cameraYaw   = -90.0f;
float cameraPitch = -20.0f;
float cameraDist  = 10.0f;
glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);

bool   firstMouse = true;
float  lastX = SCR_WIDTH / 2.0f;
float  lastY = SCR_HEIGHT / 2.0f;
float  fov   = 45.0f;

// Timing
float deltaTime = 0.0f;
float lastFrame = 0.0f;

// Camera mode
bool firstPerson = false;

// Shading mode: 0 = Gouraud (vertex Blinn-Phong), 1 = Blinn-Phong (fragment),
//               2 = Multi-light with light maps
int shadingMode = 0;
const char* modeNames[] = {
    "Gouraud Shading (Blinn-Phong in Vertex Shader)",
    "Blinn-Phong Shading (Half-Vector in Fragment Shader)",
    "Multi-Light with Light Maps"
};

// Light animation
bool lightAnimate = true;

// ======================== Light Data Structures ========================
#define NR_POINT_LIGHTS 4
#define NR_SPOT_LIGHTS  4

struct DirLightData {
    glm::vec3 direction;
    glm::vec3 ambient;
    glm::vec3 diffuse;
    glm::vec3 specular;
};

struct PointLightData {
    glm::vec3 position;
    glm::vec3 ambient;
    glm::vec3 diffuse;
    glm::vec3 specular;
    float constant;
    float linear;
    float quadratic;
};

struct SpotLightData {
    glm::vec3 position;
    glm::vec3 direction;
    float cutOff;
    float outerCutOff;
    glm::vec3 ambient;
    glm::vec3 diffuse;
    glm::vec3 specular;
    float constant;
    float linear;
    float quadratic;
};

// ======================== Function Declarations ========================
void framebuffer_size_callback(GLFWwindow* window, int width, int height);
void mouse_callback(GLFWwindow* window, double xposIn, double yposIn);
void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);
void processInput(GLFWwindow* window);

unsigned int compileShader(unsigned int type, const char* source);
unsigned int createShaderProgram(const char* vertexSrc, const char* fragmentSrc);

// Mesh generation
void generateSphere(std::vector<float>& vertices, float radius, unsigned int sectors, unsigned int stacks);
void generateCylinder(std::vector<float>& vertices, float radius, float height, unsigned int sectors);

// VAO creation
unsigned int createMeshVAO(const std::vector<float>& vertices);
unsigned int createCubeVAO();

// Texture generation
unsigned int createDiffuseTexture(const glm::vec3& c1, const glm::vec3& c2, int res, int checks);
unsigned int createSpecularTexture(int res, int checks);

// Uniform setters
void setLightUniforms(unsigned int program, const DirLightData& dir,
                      const PointLightData* points, int nPoints,
                      const SpotLightData* spots, int nSpots,
                      const glm::vec3& viewPos);

// Rendering
void renderMesh(unsigned int VAO, int vertexCount, const glm::mat4& model,
                unsigned int diffuseTex, unsigned int specularTex,
                unsigned int shaderProgram, bool useMaps);

// ======================== Shader Sources ========================

// ---- 1) Gouraud Shader: Blinn-Phong computed per-vertex ----
const char* gouraudVertexSrc = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

out vec2 TexCoord;
out vec3 LightingColor;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform vec3 lightPos;
uniform vec3 viewPos;
uniform vec3 lightColor;

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    vec3 N = normalize(mat3(transpose(inverse(model))) * aNormal);
    vec3 L = normalize(lightPos - vec3(worldPos));
    vec3 V = normalize(viewPos - vec3(worldPos));
    // Blinn-Phong: half-vector computation in VERTEX shader (Gouraud shading)
    vec3 H = normalize(L + V);

    // Ambient
    float ambientStrength = 0.25;
    vec3 ambient = ambientStrength * lightColor;

    // Diffuse
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * lightColor;

    // Specular (Blinn-Phong half-vector)
    float specularStrength = 0.5;
    float spec = pow(max(dot(N, H), 0.0), 32.0);
    vec3 specular = specularStrength * spec * lightColor;

    LightingColor = ambient + diffuse + specular;
    TexCoord = aTexCoord;
    gl_Position = projection * view * worldPos;
}
)";

const char* gouraudFragmentSrc = R"(
#version 330 core
out vec4 FragColor;
in vec2 TexCoord;
in vec3 LightingColor;
uniform sampler2D texture1;

void main()
{
    vec3 texColor = texture(texture1, TexCoord).rgb;
    FragColor = vec4(texColor * LightingColor, 1.0);
}
)";

// ---- 2) Blinn-Phong Fragment Shader: half-vector per-fragment ----
const char* blinnPhongVertexSrc = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

out vec3 FragPos;
out vec3 Normal;
out vec2 TexCoord;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    FragPos = vec3(model * vec4(aPos, 1.0));
    Normal = mat3(transpose(inverse(model))) * aNormal;
    TexCoord = aTexCoord;
    gl_Position = projection * view * vec4(FragPos, 1.0);
}
)";

const char* blinnPhongFragmentSrc = R"(
#version 330 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

uniform sampler2D texture1;
uniform vec3 lightPos;
uniform vec3 viewPos;
uniform vec3 lightColor;

void main()
{
    vec3 texColor = texture(texture1, TexCoord).rgb;

    // Ambient
    float ambientStrength = 0.25;
    vec3 ambient = ambientStrength * lightColor;

    // Diffuse
    vec3 N = normalize(Normal);
    vec3 L = normalize(lightPos - FragPos);
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * lightColor;

    // Specular: Blinn-Phong half-vector computed per-FRAGMENT
    vec3 V = normalize(viewPos - FragPos);
    vec3 H = normalize(L + V);
    float specularStrength = 0.5;
    float spec = pow(max(dot(N, H), 0.0), 32.0);
    vec3 specular = specularStrength * spec * lightColor;

    vec3 result = (ambient + diffuse + specular) * texColor;
    FragColor = vec4(result, 1.0);
}
)";

// ---- 3) Multi-Light Shader: directional + point + spot with light maps ----
const char* multiLightVertexSrc = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

out vec3 FragPos;
out vec3 Normal;
out vec2 TexCoord;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    FragPos = vec3(model * vec4(aPos, 1.0));
    Normal = mat3(transpose(inverse(model))) * aNormal;
    TexCoord = aTexCoord;
    gl_Position = projection * view * vec4(FragPos, 1.0);
}
)";

const char* multiLightFragmentSrc = R"(
#version 330 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

#define NR_POINT_LIGHTS 4
#define NR_SPOT_LIGHTS  4

struct DirLight {
    vec3 direction;
    vec3 ambient;
    vec3 diffuse;
    vec3 specular;
};

struct PointLight {
    vec3 position;
    vec3 ambient;
    vec3 diffuse;
    vec3 specular;
    float constant;
    float linear;
    float quadratic;
};

struct SpotLight {
    vec3 position;
    vec3 direction;
    float cutOff;
    float outerCutOff;
    vec3 ambient;
    vec3 diffuse;
    vec3 specular;
    float constant;
    float linear;
    float quadratic;
};

uniform DirLight   dirLight;
uniform PointLight pointLights[NR_POINT_LIGHTS];
uniform SpotLight  spotLights[NR_SPOT_LIGHTS];
uniform vec3       viewPos;
uniform sampler2D  diffuseMap;
uniform sampler2D  specularMap;
uniform float      shininess;

vec3 CalcDirLight(DirLight light, vec3 normal, vec3 viewDir, vec3 diffColor, vec3 specColor);
vec3 CalcPointLight(PointLight light, vec3 normal, vec3 fragPos, vec3 viewDir, vec3 diffColor, vec3 specColor);
vec3 CalcSpotLight(SpotLight light, vec3 normal, vec3 fragPos, vec3 viewDir, vec3 diffColor, vec3 specColor);

void main()
{
    vec3 diffColor = texture(diffuseMap, TexCoord).rgb;
    vec3 specColor = texture(specularMap, TexCoord).rgb;
    vec3 N = normalize(Normal);
    vec3 V = normalize(viewPos - FragPos);

    vec3 result = CalcDirLight(dirLight, N, V, diffColor, specColor);

    for (int i = 0; i < NR_POINT_LIGHTS; i++)
        result += CalcPointLight(pointLights[i], N, FragPos, V, diffColor, specColor);

    for (int i = 0; i < NR_SPOT_LIGHTS; i++)
        result += CalcSpotLight(spotLights[i], N, FragPos, V, diffColor, specColor);

    FragColor = vec4(result, 1.0);
}

vec3 CalcDirLight(DirLight light, vec3 normal, vec3 viewDir, vec3 diffColor, vec3 specColor)
{
    vec3 lightDir = normalize(-light.direction);
    float diff = max(dot(normal, lightDir), 0.0);
    // Blinn-Phong half-vector for directional light
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), shininess);

    vec3 ambient  = light.ambient  * diffColor;
    vec3 diffuse  = light.diffuse  * diff * diffColor;
    vec3 specular = light.specular * spec * specColor;
    return (ambient + diffuse + specular);
}

vec3 CalcPointLight(PointLight light, vec3 normal, vec3 fragPos, vec3 viewDir, vec3 diffColor, vec3 specColor)
{
    vec3 lightDir = normalize(light.position - fragPos);
    float diff = max(dot(normal, lightDir), 0.0);
    // Blinn-Phong half-vector for point light
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), shininess);

    float distance = length(light.position - fragPos);
    float attenuation = 1.0 / (light.constant + light.linear * distance + light.quadratic * distance * distance);

    vec3 ambient  = light.ambient  * diffColor;
    vec3 diffuse  = light.diffuse  * diff * diffColor;
    vec3 specular = light.specular * spec * specColor;
    return (ambient + diffuse + specular) * attenuation;
}

vec3 CalcSpotLight(SpotLight light, vec3 normal, vec3 fragPos, vec3 viewDir, vec3 diffColor, vec3 specColor)
{
    vec3 lightDir = normalize(light.position - fragPos);

    // Spotlight intensity (soft edge)
    float theta = dot(lightDir, normalize(-light.direction));
    float epsilon = light.cutOff - light.outerCutOff;
    float intensity = clamp((theta - light.outerCutOff) / epsilon, 0.0, 1.0);

    float diff = max(dot(normal, lightDir), 0.0);
    // Blinn-Phong half-vector for spot light
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), shininess);

    float distance = length(light.position - fragPos);
    float attenuation = 1.0 / (light.constant + light.linear * distance + light.quadratic * distance * distance);

    vec3 ambient  = light.ambient  * diffColor;
    vec3 diffuse  = light.diffuse  * diff * diffColor;
    vec3 specular = light.specular * spec * specColor;
    return (ambient + diffuse + specular) * attenuation * intensity;
}
)";

// ---- 4) Simple flat-color shader for light markers (no lighting) ----
const char* colorVertexSrc = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main()
{
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
)";

const char* colorFragmentSrc = R"(
#version 330 core
out vec4 FragColor;
uniform vec3 color;
void main()
{
    FragColor = vec4(color, 1.0);
}
)";

// ======================== Main ========================
int main()
{
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(SCR_WIDTH, SCR_HEIGHT,
        "Lighting Demo - [Tab] Shading Mode  [Space] Animate  [C] Camera", NULL, NULL);
    if (!window)
    {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    // Create shader programs
    unsigned int gouraudProgram    = createShaderProgram(gouraudVertexSrc,     gouraudFragmentSrc);
    unsigned int blinnPhongProgram = createShaderProgram(blinnPhongVertexSrc,   blinnPhongFragmentSrc);
    unsigned int multiLightProgram = createShaderProgram(multiLightVertexSrc,   multiLightFragmentSrc);
    unsigned int colorProgram      = createShaderProgram(colorVertexSrc,        colorFragmentSrc);

    // ======================== Mesh Generation ========================
    // Sphere (main model)
    std::vector<float> sphereData;
    generateSphere(sphereData, 1.5f, 48, 32);
    unsigned int sphereVAO = createMeshVAO(sphereData);
    int sphereVertexCount = (int)sphereData.size() / 8;

    // Cylinder (pedestal and pillars)
    std::vector<float> cylinderData;
    generateCylinder(cylinderData, 0.4f, 2.0f, 32);
    unsigned int cylinderVAO = createMeshVAO(cylinderData);
    int cylinderVertexCount = (int)cylinderData.size() / 8;

    // Small sphere (decoration on pillars, light markers)
    std::vector<float> smallSphereData;
    generateSphere(smallSphereData, 0.5f, 24, 16);
    unsigned int smallSphereVAO = createMeshVAO(smallSphereData);
    int smallSphereVertexCount = (int)smallSphereData.size() / 8;

    // Cube (ground plane)
    unsigned int cubeVAO = createCubeVAO();

    // ======================== Texture Generation ========================
    // Diffuse maps — brighter, more contrast for better visibility
    unsigned int texSphereDiff    = createDiffuseTexture({0.95f, 0.60f, 0.20f}, {0.80f, 0.30f, 0.10f}, 256, 12);
    unsigned int texCylDiff       = createDiffuseTexture({0.50f, 0.55f, 0.60f}, {0.35f, 0.38f, 0.42f}, 128, 8);
    unsigned int texSmallDiff     = createDiffuseTexture({0.85f, 0.40f, 0.40f}, {0.65f, 0.20f, 0.20f}, 64, 6);
    unsigned int texGroundDiff    = createDiffuseTexture({0.25f, 0.26f, 0.29f}, {0.48f, 0.50f, 0.53f}, 256, 20);
    unsigned int texPedestalDiff  = createDiffuseTexture({0.60f, 0.55f, 0.48f}, {0.45f, 0.40f, 0.35f}, 64, 4);

    // Specular maps
    unsigned int texSphereSpec    = createSpecularTexture(256, 12);
    unsigned int texCylSpec       = createSpecularTexture(128, 8);
    unsigned int texSmallSpec     = createSpecularTexture(64, 6);
    unsigned int texGroundSpec    = createSpecularTexture(256, 20);
    unsigned int texPedestalSpec  = createSpecularTexture(64, 4);

    // ======================== Controls Info ========================
    std::cout << "\n========== Lighting Demo Controls ==========" << std::endl;
    std::cout << "Mouse           Orbit camera" << std::endl;
    std::cout << "Scroll          Zoom in/out" << std::endl;
    std::cout << "C               Toggle first/third person" << std::endl;
    std::cout << "Tab             Cycle shading mode (Gouraud / Blinn-Phong / Multi-Light)" << std::endl;
    std::cout << "Space           Toggle light animation" << std::endl;
    std::cout << "=============================================\n" << std::endl;

    // ======================== Light Data Setup ========================
    DirLightData dirLight;
    dirLight.direction = glm::vec3(-0.5f, -1.0f, -0.3f);
    dirLight.ambient   = glm::vec3(0.15f, 0.15f, 0.15f);
    dirLight.diffuse   = glm::vec3(0.70f, 0.70f, 0.70f);
    dirLight.specular  = glm::vec3(0.50f, 0.50f, 0.50f);

    // Point lights with different colors
    glm::vec3 pointColors[NR_POINT_LIGHTS] = {
        glm::vec3(1.0f, 0.15f, 0.15f),   // Red
        glm::vec3(0.15f, 0.40f, 1.0f),   // Blue
        glm::vec3(0.15f, 1.0f, 0.25f),   // Green
        glm::vec3(1.0f, 0.85f, 0.10f)    // Yellow
    };

    PointLightData pointLights[NR_POINT_LIGHTS];
    float pointRadius[NR_POINT_LIGHTS]  = { 3.5f, 4.5f, 3.0f, 5.0f };
    float pointHeight[NR_POINT_LIGHTS]  = { 2.5f, 3.5f, 2.0f, 4.0f };
    float pointSpeed[NR_POINT_LIGHTS]   = { 0.5f, 0.35f, 0.7f, 0.25f };
    float pointPhase[NR_POINT_LIGHTS]   = { 0.0f, 1.57f, 3.14f, 4.71f };

    for (int i = 0; i < NR_POINT_LIGHTS; i++)
    {
        pointLights[i].ambient   = pointColors[i] * 0.05f;
        pointLights[i].diffuse   = pointColors[i] * 0.8f;
        pointLights[i].specular  = pointColors[i] * 1.0f;
        pointLights[i].constant  = 1.0f;
        pointLights[i].linear    = 0.09f;
        pointLights[i].quadratic = 0.032f;
    }

    // Spot lights (stage lights) — at 4 corners, rotating their direction
    glm::vec3 spotPositions[NR_SPOT_LIGHTS] = {
        glm::vec3(-6.0f, 7.0f, -6.0f),
        glm::vec3( 6.0f, 7.0f, -6.0f),
        glm::vec3(-6.0f, 7.0f,  6.0f),
        glm::vec3( 6.0f, 7.0f,  6.0f)
    };

    SpotLightData spotLights[NR_SPOT_LIGHTS];
    float spotTargetRadius[NR_SPOT_LIGHTS] = { 2.0f, 3.0f, 2.5f, 3.5f };
    float spotSpeed[NR_SPOT_LIGHTS]        = { 0.4f, 0.3f, 0.5f, 0.35f };
    float spotPhase[NR_SPOT_LIGHTS]        = { 0.0f, 1.57f, 3.14f, 4.71f };
    glm::vec3 spotColors[NR_SPOT_LIGHTS] = {
        glm::vec3(1.0f, 0.85f, 0.70f),   // Warm white
        glm::vec3(0.70f, 0.85f, 1.0f),   // Cool blue
        glm::vec3(1.0f, 0.90f, 0.50f),   // Warm yellow
        glm::vec3(0.90f, 0.70f, 1.0f)    // Purple
    };

    for (int i = 0; i < NR_SPOT_LIGHTS; i++)
    {
        spotLights[i].position     = spotPositions[i];
        spotLights[i].cutOff       = glm::cos(glm::radians(18.0f));
        spotLights[i].outerCutOff  = glm::cos(glm::radians(25.0f));
        spotLights[i].ambient      = glm::vec3(0.0f, 0.0f, 0.0f);
        spotLights[i].diffuse      = spotColors[i] * 0.9f;
        spotLights[i].specular     = spotColors[i] * 0.7f;
        spotLights[i].constant     = 1.0f;
        spotLights[i].linear       = 0.045f;
        spotLights[i].quadratic    = 0.0075f;
    }

    // Single light position for mode 0 & 1 comparison
    glm::vec3 singleLightPos   = glm::vec3(3.0f, 6.0f, 4.0f);
    glm::vec3 singleLightColor = glm::vec3(1.0f, 0.98f, 0.95f);

    // Scene center for orbit camera
    glm::vec3 sceneCenter = glm::vec3(0.0f, 1.5f, 0.0f);

    // ======================== Render Loop ========================
    while (!glfwWindowShouldClose(window))
    {
        float currentFrame = static_cast<float>(glfwGetTime());
        deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;

        processInput(window);

        // ---- Update light animation ----
        if (lightAnimate)
        {
            float t = currentFrame;
            // Rotate point lights around scene center
            for (int i = 0; i < NR_POINT_LIGHTS; i++)
            {
                float angle = pointSpeed[i] * t + pointPhase[i];
                pointLights[i].position = glm::vec3(
                    pointRadius[i] * cos(angle),
                    pointHeight[i],
                    pointRadius[i] * sin(angle)
                );
            }

            // Rotate spotlight directions (stage light effect)
            for (int i = 0; i < NR_SPOT_LIGHTS; i++)
            {
                float angle = spotSpeed[i] * t + spotPhase[i];
                glm::vec3 target(
                    spotTargetRadius[i] * cos(angle),
                    0.5f,
                    spotTargetRadius[i] * sin(angle)
                );
                spotLights[i].direction = glm::normalize(target - spotLights[i].position);
            }
        }
        else
        {
            // Static positions
            for (int i = 0; i < NR_POINT_LIGHTS; i++)
            {
                float angle = pointPhase[i];
                pointLights[i].position = glm::vec3(
                    pointRadius[i] * cos(angle),
                    pointHeight[i],
                    pointRadius[i] * sin(angle)
                );
            }
            for (int i = 0; i < NR_SPOT_LIGHTS; i++)
            {
                float angle = spotPhase[i];
                glm::vec3 target(
                    spotTargetRadius[i] * cos(angle),
                    0.5f,
                    spotTargetRadius[i] * sin(angle)
                );
                spotLights[i].direction = glm::normalize(target - spotLights[i].position);
            }
        }

        // ---- Camera ----
        glm::vec3 camPos;
        glm::mat4 view;

        if (firstPerson)
        {
            camPos = glm::vec3(0.0f, 4.5f, 0.0f);
            glm::vec3 front;
            front.x = cos(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
            front.y = sin(glm::radians(cameraPitch));
            front.z = sin(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
            glm::vec3 cameraFront = glm::normalize(front);
            view = glm::lookAt(camPos, camPos + cameraFront, cameraUp);
        }
        else
        {
            glm::vec3 front;
            front.x = cos(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
            front.y = sin(glm::radians(cameraPitch));
            front.z = sin(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
            glm::vec3 cameraFront = glm::normalize(front);
            camPos = sceneCenter - cameraFront * cameraDist;
            view = glm::lookAt(camPos, sceneCenter, cameraUp);
        }

        glm::mat4 projection = glm::perspective(glm::radians(fov),
            (float)SCR_WIDTH / (float)SCR_HEIGHT, 0.1f, 100.0f);

        // ---- Clear ----
        glClearColor(0.08f, 0.08f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // ---- Render common elements (ground) first, with face culling disabled ----
        // Ground is a flat slab; disable culling so top face is always visible
        glDisable(GL_CULL_FACE);

        // ============================================================
        //  MODE 0: Gouraud Shading (Blinn-Phong in Vertex Shader)
        // ============================================================
        if (shadingMode == 0)
        {
            glUseProgram(gouraudProgram);
            glUniformMatrix4fv(glGetUniformLocation(gouraudProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(gouraudProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
            glUniform3fv(glGetUniformLocation(gouraudProgram, "viewPos"), 1, glm::value_ptr(camPos));
            glUniform3fv(glGetUniformLocation(gouraudProgram, "lightPos"), 1, glm::value_ptr(singleLightPos));
            glUniform3fv(glGetUniformLocation(gouraudProgram, "lightColor"), 1, glm::value_ptr(singleLightColor));
            glUniform1i(glGetUniformLocation(gouraudProgram, "texture1"), 0);

            // Ground (culling disabled)
            renderMesh(cubeVAO, 36,
                glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.05f, 0.0f)), glm::vec3(20.0f, 0.1f, 20.0f)),
                texGroundDiff, 0, gouraudProgram, false);

            // Enable culling for closed meshes
            glEnable(GL_CULL_FACE);

            // Pedestal
            renderMesh(cylinderVAO, cylinderVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.5f, 0.0f)),
                texPedestalDiff, 0, gouraudProgram, false);

            // Main sphere
            renderMesh(sphereVAO, sphereVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 2.0f, 0.0f)),
                texSphereDiff, 0, gouraudProgram, false);

            // Light indicator (small glowing cube at light position)
            glUseProgram(colorProgram);
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
            glUniform3fv(glGetUniformLocation(colorProgram, "color"), 1, glm::value_ptr(glm::vec3(1.0f, 1.0f, 1.0f)));
            for (float dx = -0.5f; dx <= 0.5f; dx += 1.0f)
            {
                for (float dy = -0.5f; dy <= 0.5f; dy += 1.0f)
                {
                    for (float dz = -0.5f; dz <= 0.5f; dz += 1.0f)
                    {
                        glm::mat4 marker = glm::translate(glm::mat4(1.0f), singleLightPos + glm::vec3(dx, dy, dz) * 0.12f);
                        marker = glm::scale(marker, glm::vec3(0.08f, 0.08f, 0.08f));
                        glUniformMatrix4fv(glGetUniformLocation(colorProgram, "model"), 1, GL_FALSE, glm::value_ptr(marker));
                        glBindVertexArray(cubeVAO);
                        glDrawArrays(GL_TRIANGLES, 0, 36);
                    }
                }
            }
        }
        // ============================================================
        //  MODE 1: Blinn-Phong in Fragment Shader (half-vector)
        // ============================================================
        else if (shadingMode == 1)
        {
            glUseProgram(blinnPhongProgram);
            glUniformMatrix4fv(glGetUniformLocation(blinnPhongProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(blinnPhongProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
            glUniform3fv(glGetUniformLocation(blinnPhongProgram, "viewPos"), 1, glm::value_ptr(camPos));
            glUniform3fv(glGetUniformLocation(blinnPhongProgram, "lightPos"), 1, glm::value_ptr(singleLightPos));
            glUniform3fv(glGetUniformLocation(blinnPhongProgram, "lightColor"), 1, glm::value_ptr(singleLightColor));
            glUniform1i(glGetUniformLocation(blinnPhongProgram, "texture1"), 0);

            // Ground (culling disabled)
            renderMesh(cubeVAO, 36,
                glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.05f, 0.0f)), glm::vec3(20.0f, 0.1f, 20.0f)),
                texGroundDiff, 0, blinnPhongProgram, false);

            // Enable culling for closed meshes
            glEnable(GL_CULL_FACE);

            // Pedestal
            renderMesh(cylinderVAO, cylinderVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.5f, 0.0f)),
                texPedestalDiff, 0, blinnPhongProgram, false);

            // Main sphere
            renderMesh(sphereVAO, sphereVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 2.0f, 0.0f)),
                texSphereDiff, 0, blinnPhongProgram, false);

            // Light indicator
            glUseProgram(colorProgram);
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
            glUniform3fv(glGetUniformLocation(colorProgram, "color"), 1, glm::value_ptr(glm::vec3(1.0f, 1.0f, 1.0f)));
            for (float dx = -0.5f; dx <= 0.5f; dx += 1.0f)
            {
                for (float dy = -0.5f; dy <= 0.5f; dy += 1.0f)
                {
                    for (float dz = -0.5f; dz <= 0.5f; dz += 1.0f)
                    {
                        glm::mat4 marker = glm::translate(glm::mat4(1.0f), singleLightPos + glm::vec3(dx, dy, dz) * 0.12f);
                        marker = glm::scale(marker, glm::vec3(0.08f, 0.08f, 0.08f));
                        glUniformMatrix4fv(glGetUniformLocation(colorProgram, "model"), 1, GL_FALSE, glm::value_ptr(marker));
                        glBindVertexArray(cubeVAO);
                        glDrawArrays(GL_TRIANGLES, 0, 36);
                    }
                }
            }
        }
        // ============================================================
        //  MODE 2: Multi-Light with Diffuse + Specular Maps
        // ============================================================
        else
        {
            glUseProgram(multiLightProgram);
            glUniformMatrix4fv(glGetUniformLocation(multiLightProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(multiLightProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
            glUniform3fv(glGetUniformLocation(multiLightProgram, "viewPos"), 1, glm::value_ptr(camPos));
            glUniform1f(glGetUniformLocation(multiLightProgram, "shininess"), 32.0f);
            glUniform1i(glGetUniformLocation(multiLightProgram, "diffuseMap"), 0);
            glUniform1i(glGetUniformLocation(multiLightProgram, "specularMap"), 1);

            setLightUniforms(multiLightProgram, dirLight, pointLights, NR_POINT_LIGHTS,
                             spotLights, NR_SPOT_LIGHTS, camPos);

            // ---- Ground (culling disabled) ----
            renderMesh(cubeVAO, 36,
                glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.05f, 0.0f)),
                           glm::vec3(20.0f, 0.1f, 20.0f)),
                texGroundDiff, texGroundSpec, multiLightProgram, true);

            // Enable culling for closed meshes
            glEnable(GL_CULL_FACE);

            // ---- Pedestal ----
            renderMesh(cylinderVAO, cylinderVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.5f, 0.0f)),
                texPedestalDiff, texPedestalSpec, multiLightProgram, true);

            // ---- Main sphere ----
            renderMesh(sphereVAO, sphereVertexCount,
                glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 2.0f, 0.0f)),
                texSphereDiff, texSphereSpec, multiLightProgram, true);

            // ---- Pillars (cylinders at 4 corners) ----
            glm::vec3 pillarPositions[] = {
                {-5.0f, 1.0f, -5.0f}, {5.0f, 1.0f, -5.0f},
                {-5.0f, 1.0f,  5.0f}, {5.0f, 1.0f,  5.0f}
            };
            for (const auto& pp : pillarPositions)
            {
                renderMesh(cylinderVAO, cylinderVertexCount,
                    glm::translate(glm::mat4(1.0f), pp),
                    texCylDiff, texCylSpec, multiLightProgram, true);
            }

            // ---- Decorative small spheres on pillars ----
            glm::vec3 smallPositions[] = {
                {-5.0f, 2.5f, -5.0f}, {5.0f, 2.5f, -5.0f},
                {-5.0f, 2.5f,  5.0f}, {5.0f, 2.5f,  5.0f}
            };
            for (const auto& sp : smallPositions)
            {
                renderMesh(smallSphereVAO, smallSphereVertexCount,
                    glm::translate(glm::mat4(1.0f), sp),
                    texSmallDiff, texSmallSpec, multiLightProgram, true);
            }

            // ---- Point light markers (glowing spheres using dedicated color shader) ----
            glUseProgram(colorProgram);
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(glGetUniformLocation(colorProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));

            // Disable depth writes for glow effect (markers always visible on top)
            glDepthMask(GL_FALSE);
            for (int i = 0; i < NR_POINT_LIGHTS; i++)
            {
                // Glow aura (larger semi-transparent sphere)
                glUniform3fv(glGetUniformLocation(colorProgram, "color"), 1, glm::value_ptr(pointColors[i] * 0.3f));
                glm::mat4 glowSphere = glm::translate(glm::mat4(1.0f), pointLights[i].position);
                glowSphere = glm::scale(glowSphere, glm::vec3(0.6f, 0.6f, 0.6f));
                glUniformMatrix4fv(glGetUniformLocation(colorProgram, "model"), 1, GL_FALSE, glm::value_ptr(glowSphere));
                glBindVertexArray(smallSphereVAO);
                glDrawArrays(GL_TRIANGLES, 0, smallSphereVertexCount);
            }
            glDepthMask(GL_TRUE);

            // Core markers (bright, solid)
            for (int i = 0; i < NR_POINT_LIGHTS; i++)
            {
                glUniform3fv(glGetUniformLocation(colorProgram, "color"), 1, glm::value_ptr(pointColors[i]));
                glm::mat4 marker = glm::translate(glm::mat4(1.0f), pointLights[i].position);
                marker = glm::scale(marker, glm::vec3(0.25f, 0.25f, 0.25f));
                glUniformMatrix4fv(glGetUniformLocation(colorProgram, "model"), 1, GL_FALSE, glm::value_ptr(marker));
                glBindVertexArray(smallSphereVAO);
                glDrawArrays(GL_TRIANGLES, 0, smallSphereVertexCount);
            }
        }

        // ---- Swap buffers ----
        glfwSwapBuffers(window);
        glfwPollEvents();

        // ---- Update window title ----
        static float titleTimer = 0.0f;
        titleTimer += deltaTime;
        if (titleTimer > 0.2f)
        {
            titleTimer = 0.0f;
            char title[256];
            snprintf(title, sizeof(title), "Lighting Demo | %s | [Tab] Switch | [Space] %s",
                     modeNames[shadingMode],
                     lightAnimate ? "Animated" : "Static");
            glfwSetWindowTitle(window, title);
        }
    }

    // Cleanup
    glDeleteVertexArrays(1, &sphereVAO);
    glDeleteVertexArrays(1, &cylinderVAO);
    glDeleteVertexArrays(1, &smallSphereVAO);
    glDeleteVertexArrays(1, &cubeVAO);
    glDeleteProgram(gouraudProgram);
    glDeleteProgram(blinnPhongProgram);
    glDeleteProgram(multiLightProgram);
    glDeleteProgram(colorProgram);

    glfwTerminate();
    return 0;
}

// ======================== Shader Compilation ========================
unsigned int compileShader(unsigned int type, const char* source)
{
    unsigned int shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    int success;
    char infoLog[512];
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        glGetShaderInfoLog(shader, 512, NULL, infoLog);
        std::cout << "ERROR::SHADER::COMPILATION_FAILED\n" << infoLog << std::endl;
    }
    return shader;
}

unsigned int createShaderProgram(const char* vertexSrc, const char* fragmentSrc)
{
    unsigned int vertex   = compileShader(GL_VERTEX_SHADER, vertexSrc);
    unsigned int fragment = compileShader(GL_FRAGMENT_SHADER, fragmentSrc);
    unsigned int program  = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    int success;
    char infoLog[512];
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success)
    {
        glGetProgramInfoLog(program, 512, NULL, infoLog);
        std::cout << "ERROR::PROGRAM::LINK_FAILED\n" << infoLog << std::endl;
    }
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    return program;
}

// ======================== Mesh Generation ========================
// Sphere built from latitude/longitude quads (two triangles per quad)
// Each quad produces exactly 6 vertices (3 per triangle) so glDrawArrays stays aligned.
// Vertex format: position(3) + normal(3) + texcoord(2) = 8 floats
void generateSphere(std::vector<float>& vertices, float radius,
                    unsigned int sectors, unsigned int stacks)
{
    vertices.clear();
    float sectorStep = 2.0f * glm::pi<float>() / sectors;
    float stackStep  = glm::pi<float>() / stacks;

    for (unsigned int i = 0; i < stacks; ++i)
    {
        float theta1 = i * stackStep;
        float theta2 = (i + 1) * stackStep;

        float r1 = radius * sin(theta1);
        float r2 = radius * sin(theta2);
        float y1 = radius * cos(theta1);
        float y2 = radius * cos(theta2);

        float v1 = (float)i / stacks;
        float v2 = (float)(i + 1) / stacks;

        for (unsigned int j = 0; j < sectors; ++j)
        {
            float phi1 = j * sectorStep;
            float phi2 = (j + 1) * sectorStep;

            float u1 = (float)j / sectors;
            float u2 = (float)(j + 1) / sectors;

            auto addV = [&](float x, float y, float z, float nx, float ny, float nz, float u, float v)
            {
                vertices.push_back(x);  vertices.push_back(y);  vertices.push_back(z);
                vertices.push_back(nx); vertices.push_back(ny); vertices.push_back(nz);
                vertices.push_back(u);  vertices.push_back(v);
            };

            // Compute all 4 vertices for this quad
            // A: upper-left  (theta1, phi1)
            float x11 = r1 * sin(phi1);  float z11 = r1 * cos(phi1);
            glm::vec3 n11 = glm::normalize(glm::vec3(x11, y1, z11));

            // B: lower-left  (theta2, phi1)
            float x21 = r2 * sin(phi1);  float z21 = r2 * cos(phi1);
            glm::vec3 n21 = glm::normalize(glm::vec3(x21, y2, z21));

            // C: upper-right (theta1, phi2)
            float x12 = r1 * sin(phi2);  float z12 = r1 * cos(phi2);
            glm::vec3 n12 = glm::normalize(glm::vec3(x12, y1, z12));

            // D: lower-right (theta2, phi2)
            float x22 = r2 * sin(phi2);  float z22 = r2 * cos(phi2);
            glm::vec3 n22 = glm::normalize(glm::vec3(x22, y2, z22));

            // Triangle 1: A -> B -> C
            addV(x11, y1, z11, n11.x, n11.y, n11.z, u1, v1);
            addV(x21, y2, z21, n21.x, n21.y, n21.z, u1, v2);
            addV(x12, y1, z12, n12.x, n12.y, n12.z, u2, v1);

            // Triangle 2: B -> D -> C (exactly 6 vertices per quad)
            addV(x21, y2, z21, n21.x, n21.y, n21.z, u1, v2);
            addV(x22, y2, z22, n22.x, n22.y, n22.z, u2, v2);
            addV(x12, y1, z12, n12.x, n12.y, n12.z, u2, v1);
        }
    }
}

void generateCylinder(std::vector<float>& vertices, float radius,
                      float height, unsigned int sectors)
{
    vertices.clear();
    float halfH = height * 0.5f;
    float sectorStep = 2.0f * glm::pi<float>() / sectors;

    auto addV = [&](float x, float y, float z, float nx, float ny, float nz, float u, float v)
    {
        vertices.push_back(x);  vertices.push_back(y);  vertices.push_back(z);
        vertices.push_back(nx); vertices.push_back(ny); vertices.push_back(nz);
        vertices.push_back(u);  vertices.push_back(v);
    };

    // ---- Side (two triangles per segment) ----
    for (unsigned int i = 0; i < sectors; ++i)
    {
        float a1 = i * sectorStep;
        float a2 = (i + 1) * sectorStep;
        float c1 = cos(a1), s1 = sin(a1);
        float c2 = cos(a2), s2 = sin(a2);
        float u1 = (float)i / sectors;
        float u2 = (float)(i + 1) / sectors;

        addV(c1 * radius, -halfH, s1 * radius, c1, 0.0f, s1, u1, 0.0f);
        addV(c1 * radius,  halfH, s1 * radius, c1, 0.0f, s1, u1, 1.0f);
        addV(c2 * radius, -halfH, s2 * radius, c2, 0.0f, s2, u2, 0.0f);

        addV(c2 * radius, -halfH, s2 * radius, c2, 0.0f, s2, u2, 0.0f);
        addV(c1 * radius,  halfH, s1 * radius, c1, 0.0f, s1, u1, 1.0f);
        addV(c2 * radius,  halfH, s2 * radius, c2, 0.0f, s2, u2, 1.0f);
    }

    // ---- Top cap (normal = +Y) ----
    for (unsigned int i = 0; i < sectors; ++i)
    {
        float a1 = i * sectorStep;
        float a2 = (i + 1) * sectorStep;
        float c1 = cos(a1), s1 = sin(a1);
        float c2 = cos(a2), s2 = sin(a2);
        float u1 = (float)i / sectors;
        float u2 = (float)(i + 1) / sectors;

        addV(0.0f,         halfH, 0.0f,         0.0f, 1.0f, 0.0f, (u1 + u2) * 0.5f, 1.0f);
        addV(c1 * radius,  halfH, s1 * radius,  0.0f, 1.0f, 0.0f, u1, 1.0f);
        addV(c2 * radius,  halfH, s2 * radius,  0.0f, 1.0f, 0.0f, u2, 1.0f);
    }

    // ---- Bottom cap (normal = -Y) ----
    for (unsigned int i = 0; i < sectors; ++i)
    {
        float a1 = i * sectorStep;
        float a2 = (i + 1) * sectorStep;
        float c1 = cos(a1), s1 = sin(a1);
        float c2 = cos(a2), s2 = sin(a2);
        float u1 = (float)i / sectors;
        float u2 = (float)(i + 1) / sectors;

        addV(0.0f,          -halfH, 0.0f,          0.0f, -1.0f, 0.0f, (u1 + u2) * 0.5f, 0.0f);
        addV(c2 * radius,   -halfH, s2 * radius,   0.0f, -1.0f, 0.0f, u2, 0.0f);
        addV(c1 * radius,   -halfH, s1 * radius,   0.0f, -1.0f, 0.0f, u1, 0.0f);
    }
}

// ======================== VAO Creation ========================
unsigned int createMeshVAO(const std::vector<float>& vertices)
{
    unsigned int VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);

    // Position (3 floats)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    // Normal (3 floats)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    // TexCoord (2 floats)
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);

    return VAO;
}

unsigned int createCubeVAO()
{
    float vertices[] = {
        // positions          // normals           // texcoords
        -0.5f,-0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  0.0f, 0.0f,
         0.5f,-0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  1.0f, 0.0f,
         0.5f, 0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  1.0f, 1.0f,
         0.5f, 0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  1.0f, 1.0f,
        -0.5f, 0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  0.0f, 1.0f,
        -0.5f,-0.5f,-0.5f,  0.0f, 0.0f,-1.0f,  0.0f, 0.0f,

        -0.5f,-0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f,
         0.5f,-0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  1.0f, 0.0f,
         0.5f, 0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  1.0f, 1.0f,
         0.5f, 0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  1.0f, 1.0f,
        -0.5f, 0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  0.0f, 1.0f,
        -0.5f,-0.5f, 0.5f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f,

        -0.5f, 0.5f, 0.5f, -1.0f, 0.0f, 0.0f,  1.0f, 0.0f,
        -0.5f, 0.5f,-0.5f, -1.0f, 0.0f, 0.0f,  0.0f, 0.0f,
        -0.5f,-0.5f,-0.5f, -1.0f, 0.0f, 0.0f,  0.0f, 1.0f,
        -0.5f,-0.5f,-0.5f, -1.0f, 0.0f, 0.0f,  0.0f, 1.0f,
        -0.5f,-0.5f, 0.5f, -1.0f, 0.0f, 0.0f,  1.0f, 1.0f,
        -0.5f, 0.5f, 0.5f, -1.0f, 0.0f, 0.0f,  1.0f, 0.0f,

         0.5f, 0.5f, 0.5f,  1.0f, 0.0f, 0.0f,  0.0f, 0.0f,
         0.5f, 0.5f,-0.5f,  1.0f, 0.0f, 0.0f,  1.0f, 0.0f,
         0.5f,-0.5f,-0.5f,  1.0f, 0.0f, 0.0f,  1.0f, 1.0f,
         0.5f,-0.5f,-0.5f,  1.0f, 0.0f, 0.0f,  1.0f, 1.0f,
         0.5f,-0.5f, 0.5f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f,
         0.5f, 0.5f, 0.5f,  1.0f, 0.0f, 0.0f,  0.0f, 0.0f,

        -0.5f,-0.5f,-0.5f,  0.0f,-1.0f, 0.0f,  0.0f, 1.0f,
         0.5f,-0.5f,-0.5f,  0.0f,-1.0f, 0.0f,  1.0f, 1.0f,
         0.5f,-0.5f, 0.5f,  0.0f,-1.0f, 0.0f,  1.0f, 0.0f,
         0.5f,-0.5f, 0.5f,  0.0f,-1.0f, 0.0f,  1.0f, 0.0f,
        -0.5f,-0.5f, 0.5f,  0.0f,-1.0f, 0.0f,  0.0f, 0.0f,
        -0.5f,-0.5f,-0.5f,  0.0f,-1.0f, 0.0f,  0.0f, 1.0f,

        -0.5f, 0.5f,-0.5f,  0.0f, 1.0f, 0.0f,  0.0f, 1.0f,
         0.5f, 0.5f,-0.5f,  0.0f, 1.0f, 0.0f,  1.0f, 1.0f,
         0.5f, 0.5f, 0.5f,  0.0f, 1.0f, 0.0f,  1.0f, 0.0f,
         0.5f, 0.5f, 0.5f,  0.0f, 1.0f, 0.0f,  1.0f, 0.0f,
        -0.5f, 0.5f, 0.5f,  0.0f, 1.0f, 0.0f,  0.0f, 0.0f,
        -0.5f, 0.5f,-0.5f,  0.0f, 1.0f, 0.0f,  0.0f, 1.0f
    };
    unsigned int VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);
    return VAO;
}

// ======================== Texture Generation ========================
unsigned int createDiffuseTexture(const glm::vec3& c1, const glm::vec3& c2,
                                  int res, int checks)
{
    std::vector<unsigned char> data(res * res * 3);
    for (int y = 0; y < res; y++)
        for (int x = 0; x < res; x++)
        {
            bool bx = (x / (res / checks)) % 2 == 0;
            bool by = (y / (res / checks)) % 2 == 0;
            const glm::vec3& c = (bx == by) ? c1 : c2;
            int idx = (y * res + x) * 3;
            data[idx]     = (unsigned char)(glm::clamp(c.x, 0.0f, 1.0f) * 255.0f);
            data[idx + 1] = (unsigned char)(glm::clamp(c.y, 0.0f, 1.0f) * 255.0f);
            data[idx + 2] = (unsigned char)(glm::clamp(c.z, 0.0f, 1.0f) * 255.0f);
        }

    unsigned int tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, res, res, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glGenerateMipmap(GL_TEXTURE_2D);
    return tex;
}

unsigned int createSpecularTexture(int res, int checks)
{
    // White = shiny, dark gray = matte
    return createDiffuseTexture({1.0f, 1.0f, 1.0f}, {0.05f, 0.05f, 0.05f}, res, checks);
}

// ======================== Light Uniform Helpers ========================
void setLightUniforms(unsigned int program, const DirLightData& dir,
                      const PointLightData* points, int nPoints,
                      const SpotLightData* spots, int nSpots,
                      const glm::vec3& viewPos)
{
    auto loc = [&](const char* name) { return glGetUniformLocation(program, name); };

    // Directional light
    glUniform3fv(loc("dirLight.direction"), 1, glm::value_ptr(dir.direction));
    glUniform3fv(loc("dirLight.ambient"),   1, glm::value_ptr(dir.ambient));
    glUniform3fv(loc("dirLight.diffuse"),   1, glm::value_ptr(dir.diffuse));
    glUniform3fv(loc("dirLight.specular"),  1, glm::value_ptr(dir.specular));

    // Point lights
    for (int i = 0; i < nPoints; i++)
    {
        std::string base = "pointLights[" + std::to_string(i) + "].";
        glUniform3fv(loc((base + "position").c_str()),  1, glm::value_ptr(points[i].position));
        glUniform3fv(loc((base + "ambient").c_str()),    1, glm::value_ptr(points[i].ambient));
        glUniform3fv(loc((base + "diffuse").c_str()),    1, glm::value_ptr(points[i].diffuse));
        glUniform3fv(loc((base + "specular").c_str()),   1, glm::value_ptr(points[i].specular));
        glUniform1f( loc((base + "constant").c_str()),    points[i].constant);
        glUniform1f( loc((base + "linear").c_str()),      points[i].linear);
        glUniform1f( loc((base + "quadratic").c_str()),   points[i].quadratic);
    }

    // Spot lights
    for (int i = 0; i < nSpots; i++)
    {
        std::string base = "spotLights[" + std::to_string(i) + "].";
        glUniform3fv(loc((base + "position").c_str()),    1, glm::value_ptr(spots[i].position));
        glUniform3fv(loc((base + "direction").c_str()),   1, glm::value_ptr(spots[i].direction));
        glUniform1f( loc((base + "cutOff").c_str()),        spots[i].cutOff);
        glUniform1f( loc((base + "outerCutOff").c_str()),   spots[i].outerCutOff);
        glUniform3fv(loc((base + "ambient").c_str()),      1, glm::value_ptr(spots[i].ambient));
        glUniform3fv(loc((base + "diffuse").c_str()),      1, glm::value_ptr(spots[i].diffuse));
        glUniform3fv(loc((base + "specular").c_str()),     1, glm::value_ptr(spots[i].specular));
        glUniform1f( loc((base + "constant").c_str()),      spots[i].constant);
        glUniform1f( loc((base + "linear").c_str()),        spots[i].linear);
        glUniform1f( loc((base + "quadratic").c_str()),     spots[i].quadratic);
    }
}

// ======================== Rendering ========================
void renderMesh(unsigned int VAO, int vertexCount, const glm::mat4& model,
                unsigned int diffuseTex, unsigned int specularTex,
                unsigned int shaderProgram, bool useMaps)
{
    glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "model"), 1, GL_FALSE, glm::value_ptr(model));

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, diffuseTex);

    if (useMaps)
    {
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, specularTex);
    }

    glBindVertexArray(VAO);
    glDrawArrays(GL_TRIANGLES, 0, vertexCount);
}

// ======================== Input ========================
void processInput(GLFWwindow* window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    // Tab - cycle shading mode
    static bool tabPressed = false;
    if (glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS && !tabPressed)
    {
        tabPressed = true;
        shadingMode = (shadingMode + 1) % 3;
        std::cout << "Shading mode: " << modeNames[shadingMode] << std::endl;
    }
    if (glfwGetKey(window, GLFW_KEY_TAB) == GLFW_RELEASE)
        tabPressed = false;

    // Space - toggle light animation
    static bool spacePressed = false;
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS && !spacePressed)
    {
        spacePressed = true;
        lightAnimate = !lightAnimate;
        std::cout << "Light animation: " << (lightAnimate ? "ON" : "OFF") << std::endl;
    }
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_RELEASE)
        spacePressed = false;

    // C - toggle camera mode
    static bool cPressed = false;
    if (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS && !cPressed)
    {
        cPressed = true;
        firstPerson = !firstPerson;
        firstMouse = true;
        std::cout << (firstPerson ? "First" : "Third") << " person view" << std::endl;
    }
    if (glfwGetKey(window, GLFW_KEY_C) == GLFW_RELEASE)
        cPressed = false;
}

// ======================== Callbacks ========================
void framebuffer_size_callback(GLFWwindow* window, int width, int height)
{
    glViewport(0, 0, width, height);
}

void mouse_callback(GLFWwindow* window, double xposIn, double yposIn)
{
    float xpos = static_cast<float>(xposIn);
    float ypos = static_cast<float>(yposIn);

    if (firstMouse)
    {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;
    lastX = xpos;
    lastY = ypos;

    float sensitivity = 0.15f;
    xoffset *= sensitivity;
    yoffset *= sensitivity;

    cameraYaw   += xoffset;
    cameraPitch += yoffset;

    if (cameraPitch > 89.0f)  cameraPitch = 89.0f;
    if (cameraPitch < -89.0f) cameraPitch = -89.0f;
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset)
{
    if (firstPerson)
    {
        fov -= (float)yoffset;
        if (fov < 1.0f)  fov = 1.0f;
        if (fov > 60.0f) fov = 60.0f;
    }
    else
    {
        cameraDist -= (float)yoffset;
        if (cameraDist < 2.0f)  cameraDist = 2.0f;
        if (cameraDist > 30.0f) cameraDist = 30.0f;
    }
}
