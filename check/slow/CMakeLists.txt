# Slow tier of the gtopt fork (opt-in: -DHIGHS_SLOW_TESTS=ON).
# Run with:  ctest -L slow --output-on-failure
# Data, references and what each test guards: README.md in this directory.
cmake_minimum_required(VERSION 3.19)  # string(JSON)

add_executable(pcp_week_slow_test pcp_week_slow_test.cpp)
if (FAST_BUILD)
  target_link_libraries(pcp_week_slow_test highs)
else()
  target_link_libraries(pcp_week_slow_test libhighs)
endif()
target_include_directories(pcp_week_slow_test PRIVATE
  ${PROJECT_SOURCE_DIR}/highs ${HIGHS_BINARY_DIR})

# Pinned copy of solver_tests/pcp_week/manifest.json of gtopt-cases (release
# solver-tests-pcp-week-1): URLs, SHA-256 and reference objectives.
set(manifest_file ${CMAKE_CURRENT_SOURCE_DIR}/pcp_week_manifest.json)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${manifest_file})
if(NOT EXISTS ${manifest_file})
  message(FATAL_ERROR "HIGHS_SLOW_TESTS: missing ${manifest_file}")
endif()
file(READ ${manifest_file} manifest)
string(JSON pcp_week_tag GET "${manifest}" release tag)
string(JSON pcp_week_base_url GET "${manifest}" release download_url)

# <prefix>_FILE: "name:sha256:decompressed sha256" of the problem's asset,
# <prefix>_MPS: the decompressed file name, <prefix>_OBJ: the reference
# objective, <prefix>_TOL: its relative tolerance
function(pcp_week_problem id prefix)
  string(JSON n LENGTH "${manifest}" problems)
  math(EXPR last "${n} - 1")
  foreach(i RANGE ${last})
    string(JSON pid GET "${manifest}" problems ${i} id)
    if(pid STREQUAL id)
      string(JSON asset GET "${manifest}" problems ${i} asset)
      string(JSON obj GET "${manifest}" problems ${i} reference objective)
      string(JSON tol GET "${manifest}" problems ${i} reference rel_tol)
      string(JSON m LENGTH "${manifest}" assets)
      math(EXPR mlast "${m} - 1")
      foreach(j RANGE ${mlast})
        string(JSON aname GET "${manifest}" assets ${j} name)
        if(aname STREQUAL asset)
          string(JSON sha GET "${manifest}" assets ${j} sha256)
          string(JSON psha GET "${manifest}" assets ${j} decompressed sha256)
          string(JSON pname GET "${manifest}" assets ${j} decompressed name)
          set(${prefix}_FILE "${aname}:${sha}:${psha}" PARENT_SCOPE)
          set(${prefix}_MPS "${pname}" PARENT_SCOPE)
          set(${prefix}_OBJ "${obj}" PARENT_SCOPE)
          set(${prefix}_TOL "${tol}" PARENT_SCOPE)
          return()
        endif()
      endforeach()
      message(FATAL_ERROR "${manifest_file}: no asset ${asset} for ${id}")
    endif()
  endforeach()
  message(FATAL_ERROR "${manifest_file}: no problem ${id}")
endfunction()

pcp_week_problem(pcp_week_relaxation RELAX)
pcp_week_problem(pcp_week_verify_r1 R1)

# The manifest's tolerance (1e-5) admits solvers without crossover; HiGHS
# ends at a basic solution, so these tests check it tighter.
set(PCP_WEEK_REL_TOL "1e-7" CACHE STRING
    "relative objective tolerance of the slow pcp_week LP tests")

set(run_slow ${CMAKE_COMMAND} -DDRIVER=$<TARGET_FILE:pcp_week_slow_test>
    -DTAG=${pcp_week_tag} -DBASE_URL=${pcp_week_base_url})
set(run_slow_script -P ${CMAKE_CURRENT_SOURCE_DIR}/RunSlowTest.cmake)

# The LP relaxation of the week MIP
add_test(NAME slow_pcp_week_relaxation
  COMMAND ${run_slow} -DFILES=${RELAX_FILE}
    "-DARGS=--model,{${RELAX_MPS}},--mode,lp,--expect-obj,${RELAX_OBJ},--rel-tol,${PCP_WEEK_REL_TOL}"
    ${run_slow_script})

# The round-1 fixed-integer verify LP of gtopt's MIP start
add_test(NAME slow_pcp_week_verify_r1
  COMMAND ${run_slow} -DFILES=${R1_FILE}
    "-DARGS=--model,{${R1_MPS}},--mode,lp,--expect-obj,${R1_OBJ},--rel-tol,${PCP_WEEK_REL_TOL}"
    ${run_slow_script})

set_tests_properties(
  slow_pcp_week_relaxation slow_pcp_week_verify_r1
  PROPERTIES
    LABELS "slow;pcp_week"
    SKIP_REGULAR_EXPRESSION "HIGHS_SLOW_TEST_SKIP"
    # 4 solver threads and several GB each, and they share the data cache
    RUN_SERIAL TRUE
    PROCESSORS 4
    TIMEOUT 14400)
