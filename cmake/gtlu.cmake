# gtlu (gtopt-lu, MIT OR Apache-2.0): the basis factorisation behind the
# simplex option simplex_factor_backend = "gtlu" (HIGHS_GTLU_FACTOR=ON).
#
# gtlu is C++26 while HiGHS keeps its own standard: gtlu's sources and
# the adapter highs/simplex/HSimplexNlaGtlu.cpp, the only file that
# includes gtlu, form the object library highs_gtlu, compiled with
# C++26 and linked into libhighs.  No gtlu type appears in a HiGHS
# header (HSimplexNlaGtlu.h is plain C++11), so nothing else changes
# standard and libhighs gains no new link dependency.
#
#   GTLU_SOURCE_DIR  a gtopt-lu source tree (a checkout or worktree), or
#   GTLU_GIT_TAG     a tag / commit of GTLU_GIT_REPOSITORY to fetch

set(GTLU_SOURCE_DIR "" CACHE PATH
  "gtopt-lu source tree for HIGHS_GTLU_FACTOR (empty: fetch GTLU_GIT_TAG)")
set(GTLU_GIT_REPOSITORY "https://github.com/gtopt-community/gtopt-lu.git"
  CACHE STRING "gtopt-lu repository fetched when GTLU_SOURCE_DIR is empty")
set(GTLU_GIT_TAG "" CACHE STRING "gtopt-lu tag or commit to fetch")

if(NOT GTLU_SOURCE_DIR)
  if(NOT GTLU_GIT_TAG)
    message(FATAL_ERROR
      "HIGHS_GTLU_FACTOR=ON needs GTLU_SOURCE_DIR (a gtopt-lu tree) or "
      "GTLU_GIT_TAG (a pinned tag / commit of ${GTLU_GIT_REPOSITORY})")
  endif()
  include(FetchContent)
  # SOURCE_SUBDIR that does not exist: populate only, do not add gtlu's
  # own CMake project (its targets, tests and install rules)
  FetchContent_Declare(gtlu
    GIT_REPOSITORY ${GTLU_GIT_REPOSITORY}
    GIT_TAG ${GTLU_GIT_TAG}
    SOURCE_SUBDIR highs-no-cmake)
  FetchContent_MakeAvailable(gtlu)
  set(GTLU_SOURCE_DIR_USED ${gtlu_SOURCE_DIR})
else()
  set(GTLU_SOURCE_DIR_USED ${GTLU_SOURCE_DIR})
endif()

if(NOT EXISTS "${GTLU_SOURCE_DIR_USED}/include/gtlu/basis_lu.hpp")
  message(FATAL_ERROR
    "HIGHS_GTLU_FACTOR: ${GTLU_SOURCE_DIR_USED} has no "
    "include/gtlu/basis_lu.hpp (gtlu::BasisLu)")
endif()
if(HIGHSINT64)
  message(FATAL_ERROR "HIGHS_GTLU_FACTOR needs a 32-bit HighsInt (HIGHSINT64=OFF)")
endif()

file(GLOB GTLU_LIBRARY_SOURCES CONFIGURE_DEPENDS
  "${GTLU_SOURCE_DIR_USED}/src/*.cpp")
add_library(highs_gtlu OBJECT
  ${GTLU_LIBRARY_SOURCES}
  ${PROJECT_SOURCE_DIR}/highs/simplex/HSimplexNlaGtlu.cpp)
set_target_properties(highs_gtlu PROPERTIES
  CXX_STANDARD 26
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(highs_gtlu PRIVATE
  "${GTLU_SOURCE_DIR_USED}/include" ${include_dirs})
target_compile_definitions(highs_gtlu PRIVATE
  GTLU_VERSION="highs-embedded")
find_package(Threads REQUIRED)

target_sources(highs PRIVATE $<TARGET_OBJECTS:highs_gtlu>)
target_compile_definitions(highs PRIVATE HIGHS_GTLU_FACTOR)
target_link_libraries(highs PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
message(STATUS "HiGHS simplex: gtlu basis factorisation from ${GTLU_SOURCE_DIR_USED}")
