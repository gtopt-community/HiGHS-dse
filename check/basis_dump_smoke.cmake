# Smoke test of the basis dump (exp/basis-dump): solve afiro by simplex with
# HIGHS_LU_DUMP_DIR set, and check what was written there.
# Arguments: HIGHS_EXE, MODEL, DUMP_DIR
file(REMOVE_RECURSE "${DUMP_DIR}")
file(MAKE_DIRECTORY "${DUMP_DIR}")
set(ENV{HIGHS_LU_DUMP_DIR} "${DUMP_DIR}")
execute_process(
  COMMAND "${HIGHS_EXE}" --presolve=off --solver=simplex "${MODEL}"
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "highs failed (${rc}):\n${out}\n${err}")
endif()
if(NOT out MATCHES "Model status        : Optimal")
  message(FATAL_ERROR "afiro not solved:\n${out}")
endif()
if(NOT EXISTS "${DUMP_DIR}/events.txt")
  message(FATAL_ERROR "no events.txt in ${DUMP_DIR}")
endif()
file(READ "${DUMP_DIR}/events.txt" events)
# afiro has 27 rows and 32 columns
set(m 27)
string(REPEAT " [0-9]+" ${m} basis)
foreach(line
    "S 0 A 0 ${m} 32\n"     # the simplex solve and its LP matrix
    "I 0 ${m}${basis}\n"    # the basis at the first INVERT
    "R 0 0${basis}\n"       # the same basis in pivot order, full rank
    "U [0-9]+ [0-9]+\n")    # a basis change
  if(NOT events MATCHES "(^|\n)${line}")
    message(FATAL_ERROR "events.txt has no line '${line}':\n${events}")
  endif()
endforeach()
if(NOT EXISTS "${DUMP_DIR}/A_0.mtx")
  message(FATAL_ERROR "no A_0.mtx in ${DUMP_DIR}")
endif()
file(STRINGS "${DUMP_DIR}/A_0.mtx" mtx LIMIT_COUNT 2)
list(GET mtx 0 header)
list(GET mtx 1 size)
if(NOT header MATCHES "^%%MatrixMarket matrix coordinate real general$" OR
   NOT size MATCHES "^${m} 32 [1-9][0-9]*$")
  message(FATAL_ERROR "A_0.mtx starts with '${header}' / '${size}'")
endif()
message(STATUS "basis dump of afiro checked")
