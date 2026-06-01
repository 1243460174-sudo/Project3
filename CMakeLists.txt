cmake_minimum_required(VERSION 3.16)
project(Project3)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# 1. Source files
# ============================================================
set(SOURCES
    src/glad.c
    main.cpp
)

# ============================================================
# 2. Include directories (always available locally)
# ============================================================
set(LOCAL_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/includes")
set(GLAD_INCLUDE_DIR  "${CMAKE_SOURCE_DIR}/includes")

include_directories(
    ${LOCAL_INCLUDE_DIR}
    ${GLAD_INCLUDE_DIR}
)

# ============================================================
# 3. GLFW: try system package first, fall back to local .lib
# ============================================================
find_package(glfw3 QUIET)

if(glfw3_FOUND)
    message(STATUS "Using system GLFW (${glfw3_LOCATION})")
    set(GLFW_TARGET glfw)
else()
    message(STATUS "System GLFW not found, using local lib/glfw3.lib")
    # On Windows, GLFW ships as a static library requiring opengl32
    if(WIN32)
        set(GLFW_LOCAL "${CMAKE_SOURCE_DIR}/lib/glfw3.lib")
        if(EXISTS "${GLFW_LOCAL}")
            add_library(glfw_local STATIC IMPORTED)
            set_target_properties(glfw_local PROPERTIES
                IMPORTED_LOCATION "${GLFW_LOCAL}"
            )
            set(GLFW_TARGET glfw_local)
            list(APPEND EXTRA_LIBS opengl32)
        else()
            message(FATAL_ERROR "glfw3.lib not found at ${GLFW_LOCAL}. "
                "Install GLFW or place glfw3.lib in the lib/ folder.")
        endif()
    else()
        message(FATAL_ERROR "GLFW not found. Install it via:\n"
            "  Linux:   sudo apt install libglfw3-dev\n"
            "  macOS:   brew install glfw")
    endif()
endif()

# ============================================================
# 4. OpenGL: system library
# ============================================================
find_package(OpenGL REQUIRED)

# ============================================================
# 5. Build executable
# ============================================================
add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME}
    ${GLFW_TARGET}
    ${OPENGL_LIBRARIES}
    ${EXTRA_LIBS}
)

# ============================================================
# 6. Copy DLLs next to the executable (Windows only)
# ============================================================
if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/dlls")
    file(GLOB DLL_FILES "${CMAKE_SOURCE_DIR}/dlls/*.dll")
    foreach(DLL ${DLL_FILES})
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${DLL}" "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
            COMMENT "Copying ${DLL}"
        )
    endforeach()
endif()

# ============================================================
# 7. Print summary
# ============================================================
message(STATUS "============================================")
message(STATUS " Project  : ${PROJECT_NAME}")
message(STATUS " Platform : ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS " Compiler : ${CMAKE_CXX_COMPILER_ID}")
message(STATUS " GLFW     : ${GLFW_TARGET}")
message(STATUS " OpenGL   : ${OPENGL_LIBRARIES}")
message(STATUS "============================================")
